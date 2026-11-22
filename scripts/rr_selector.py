#!/usr/bin/env python3
"""
Learned respiration PEAK SELECTOR (Era 29) — the RR counterpart of the HR peak selector (scripts/hr_peaks.py).

Why a selector and not a regressor: adult labels here sit in a narrow 15-24 br/min band. A model that predicts a
number learns "always ~18", scores well on MAE and is useless (it cannot follow a patient whose breathing changes).
A selector only CHOOSES among rhythms the camera actually found, so it can never invent a value.

Per 30 s window, every channel (regions x {vertical, horizontal, shading} x {position, velocity spectrum}) offers
its top-3 spectral peaks. Each candidate is described by:
  rate, its share of its channel's power, the channel's sharpness (SQI), how many OTHER channels have a peak within
  1.5 br/min (cross-channel support), left/right-shoulder agreement at that rate, whether the wall (background) has
  the same rhythm (artifact), whether the candidate is ~2x / ~0.5x of a stronger peak (harmonic), channel identity.
A numpy-only logistic model scores candidates; the window answer is the top-scoring candidate; the session answer
is the median of windows whose top score clears an abstention threshold (so it says "not sure" instead of guessing).

Evaluation is grouped by PERSON (no one is ever scored by a model that saw them): MAE, within 1/2/3, coverage,
and the before->after test (does it see breathing rise after exercise, as the physician did).

    ./venv/Scripts/python.exe scripts/rr_selector.py --data mcd
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core import rr_motion as M     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WIN, STEP = 30.0, 4.0
BAND = (0.10, 0.75)
REGIONS = ("l_shoulder", "r_shoulder", "chest", "face")
KINDS = ("y", "x", "i")
EMPHS = (0.0, 2.0)
TOL = 1.5


def channel_spectra(z, t_end):
    t = z["t"]; names = list(z["names"])
    out = {}
    for kind, A in (("y", z["Y"]), ("x", z["X"]), ("i", z["I"])):
        bg = [A[names.index(b)] for b in ("bg_left", "bg_right") if b in names]
        ref = np.mean(bg, axis=0) if bg else None
        for reg in REGIONS + ("bg_left", "bg_right"):
            if reg not in names:
                continue
            y = A[names.index(reg)]
            if ref is not None and reg in REGIONS:
                y = y - ref
            for e in EMPHS:
                f, p = M.window_spectrum(t, y, t_end, WIN, *BAND, emph=e, grid_hz=8.0)
                if p is not None:
                    out[(reg, kind, e)] = (f, p, M.spectral_sqi(p))
    return out


def top_peaks(f, p, k=3):
    idx, _ = sp.find_peaks(p)
    if len(idx) == 0:
        idx = np.array([int(np.argmax(p))])
    idx = idx[np.argsort(p[idx])[::-1][:k]]
    return [(float(f[i] * 60.0), float(p[i])) for i in idx]


def window_candidates(spec):
    peaks = {ch: top_peaks(f, p) for ch, (f, p, q) in spec.items()}
    body = {ch: v for ch, v in peaks.items() if ch[0] in REGIONS}
    walls = [r for ch, v in peaks.items() if ch[0].startswith("bg") for r, _ in v[:1]]
    rows = []
    for ch, pk in body.items():
        q = spec[ch][2]
        strongest = pk[0][1]
        for rank, (rate, pw) in enumerate(pk):
            support = sum(1 for o, v in body.items() if o != ch and any(abs(r - rate) <= TOL for r, _ in v))
            lr = 0
            if ch[0] in ("l_shoulder", "r_shoulder"):
                other = ("r_shoulder" if ch[0] == "l_shoulder" else "l_shoulder", ch[1], ch[2])
                lr = int(other in body and any(abs(r - rate) <= TOL for r, _ in body[other]))
            harm2 = int(any(abs(r - 2 * rate) <= TOL and w > pw for r, w in pk))      # a stronger peak at 2x
            harm05 = int(any(abs(r - rate / 2) <= TOL and w > pw for r, w in pk))     # a stronger peak at 0.5x
            wall = int(any(abs(w - rate) <= TOL for w in walls))
            rows.append(dict(rate=rate, share=pw, rel=pw / (strongest + 1e-12), rank=rank, sqi=q, support=support,
                             lr=lr, harm2=harm2, harm05=harm05, wall=wall,
                             **{f"reg_{r}": int(ch[0] == r) for r in REGIONS},
                             **{f"kind_{k}": int(ch[1] == k) for k in KINDS}, vel=int(ch[2] > 0)))
    return rows


FEATS = None


def featurize(df):
    X = df[[c for c in df.columns if c not in ("rate", "ok", "win", "rec", "person", "truth", "step")]].to_numpy(float)
    rate = df.rate.to_numpy()
    # physiology-free rate shape terms (so the model can learn e.g. "very slow peaks are usually drift"), not a prior
    # toward the label mean: monotone + edge indicators only
    X = np.column_stack([X, rate / 30.0, (rate < 8).astype(float), (rate > 35).astype(float)])
    return X


def fit_logreg(X, y, l2=1.0, iters=400, lr=0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1]); b = 0.0
    pos = y.mean()
    wt = np.where(y == 1, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))     # balance classes
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = (p - y) * wt
        w -= lr * (Z.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return dict(mu=mu, sd=sd, w=w, b=b)


def score(m, X):
    return 1 / (1 + np.exp(-(((X - m["mu"]) / m["sd"]) @ m["w"] + m["b"])))


def build_mcd():
    db = pd.read_csv(ROOT / "dataset" / "rr_video" / "mcd" / "db.csv")
    db = db[db.camera == "FullHDwebcam"]
    rows = []
    cache = ROOT / "dataset" / "cache" / "mcd_motion"
    for r in db.itertuples():
        f = cache / (Path(r.video).stem + ".npz")
        if not f.exists():
            continue
        z = dict(np.load(f, allow_pickle=False))
        t = z["t"]
        e = float(z["t_anchor"]) + WIN
        w = 0
        while e <= t[-1]:
            for c in window_candidates(channel_spectra(z, e)):
                rows.append(dict(rec=Path(r.video).stem, person=int(r.patient_id), step=r.step,
                                 truth=float(r.respiratory), win=w, **c))
            e += STEP; w += 1
    df = pd.DataFrame(rows)
    df["ok"] = (np.abs(df.rate - df.truth) <= TOL).astype(int)
    return df


def evaluate(df, folds=5, thr=0.5):
    persons = np.array(sorted(df.person.unique()))
    rng = np.random.default_rng(0); rng.shuffle(persons)
    fold_of = {p: i % folds for i, p in enumerate(persons)}
    df = df.copy(); df["fold"] = df.person.map(fold_of)
    X = featurize(df); y = df.ok.to_numpy()
    df["score"] = 0.0
    for k in range(folds):
        tr, te = df.fold != k, df.fold == k
        m = fit_logreg(X[tr.to_numpy()], y[tr.to_numpy()])
        df.loc[te, "score"] = score(m, X[te.to_numpy()])
    best = df.loc[df.groupby(["rec", "win"]).score.idxmax()]
    out = []
    for rec, g in best.groupby("rec"):
        keep = g[g.score >= thr]
        out.append(dict(rec=rec, person=g.person.iloc[0], step=g.step.iloc[0], truth=g.truth.iloc[0],
                        est=float(np.median(keep.rate)) if len(keep) else None,
                        est_all=float(np.median(g.rate)), frac_conf=len(keep) / len(g)))
    return pd.DataFrame(out), df


def report(res, title):
    tru = res.truth.to_numpy(); base = np.abs(np.median(tru) - tru)
    print(f"\n=== {title}: {len(res)} recordings, {res.person.nunique()} people ===")
    print(f"{'method':22s} {'cover':>6s} {'MAE':>6s} {'<=1':>5s} {'<=2':>5s} {'<=3':>5s} {'corr':>6s}")
    print(f"{'baseline (always median)':22s} {'100%':>6s} {base.mean():6.2f} {100*np.mean(base<=1):4.0f}% {100*np.mean(base<=2):4.0f}% {100*np.mean(base<=3):4.0f}%")
    for col in ("est", "est_all"):
        m = res[col].notna()
        e = np.abs(res[col][m] - res.truth[m])
        c = np.corrcoef(res[col][m], res.truth[m])[0, 1] if m.sum() > 2 else float("nan")
        print(f"{'selector ' + col:22s} {100*m.mean():5.0f}% {e.mean():6.2f} {100*np.mean(e<=1):4.0f}% {100*np.mean(e<=2):4.0f}% {100*np.mean(e<=3):4.0f}% {c:+6.2f}")
    p = res.pivot_table(index="person", columns="step", values=["est_all", "truth"])
    if "after" in p["est_all"] and "before" in p["est_all"]:
        dc = (p["est_all"]["after"] - p["est_all"]["before"]).dropna()
        dt = (p["truth"]["after"] - p["truth"]["before"]).loc[dc.index]
        print(f"before->after: camera {dc.mean():+.2f} vs physician {dt.mean():+.2f}; same direction "
              f"{100*np.mean(np.sign(dc) == np.sign(dt)):.0f}% (n={len(dc)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="mcd")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    cache = ROOT / "dataset" / "cache" / "rr_selector_mcd_candidates.parquet"
    df = build_mcd()
    print(f"{len(df)} candidates, {df.rec.nunique()} recordings, {df.person.nunique()} people; "
          f"windows with ANY correct candidate: {100*df.groupby(['rec','win']).ok.max().mean():.0f}%")
    res, _ = evaluate(df, thr=a.thr)
    report(res, "MCD adults, grouped 5-fold by person")
    res.to_csv(ROOT / "dataset" / "cache" / "rr_selector_mcd.csv", index=False)


if __name__ == "__main__":
    main()
