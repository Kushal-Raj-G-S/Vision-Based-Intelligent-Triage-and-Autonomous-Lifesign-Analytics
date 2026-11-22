#!/usr/bin/env python3
"""
ADULT real-truth evaluation of the motion respiration engine on MCD-rPPG front-webcam video
(scripts/fetch_mcd_rppg.py): head-and-shoulders adults at a webcam, ~3 min per recording, respiratory rate counted
by a physician (whole breaths per minute), one recording before and one after exercise per person.

Each video goes through core.rr_motion.LiveMotionRR exactly as the live app would drive it (face box -> anchored
regions -> 30 s windows every 1 s -> confidence gate -> session median), using the video's own per-frame timestamps.

    ./venv/Scripts/python.exe scripts/rr_mcd_eval.py [--limit N]

Reports, against the physician count:
  * MAE / within 1, 2, 3 br/min / coverage, vs. the always-guess-the-median baseline
  * before->after: does the camera see breathing go UP after exercise (the physician saw +2.35 on average)?
Variants run side by side on the same frames: velocity spectrum (emph 2, the paediatric finding) and position (emph 0).
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core import rr_motion as M     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "dataset" / "rr_video" / "mcd"
CASCADE = cv2.CascadeClassifier(str(ROOT / "haarcascade_frontalface_default.xml"))   # same file core/camera.py uses
VARIANTS = {"vel": dict(emph=2.0), "pos": dict(emph=0.0)}


def timestamps(meta_path, n):
    try:
        ts = pd.read_csv(meta_path, sep=r"\s+", header=None, names=["i", "d", "t"])
        t = pd.to_datetime(ts.d + " " + ts.t)
        s = (t - t.iloc[0]).dt.total_seconds().to_numpy()
        if len(s) >= n:
            return s[:n]
    except Exception:
        pass
    return None


def detect(gray):
    f = CASCADE.detectMultiScale(gray, 1.15, 5, minSize=(60, 60))
    if len(f) == 0:
        return None
    return max(f, key=lambda r: r[2] * r[3])


def whole_clip(eng):
    """One estimate over the engine's whole current anchor span (fused body channels, same spectrum settings)."""
    if eng.tr is None or len(eng.tr.t) < 300:
        return None
    ser = eng.tr.series("y")
    t_end = eng.tr.t[-1]
    span = t_end - eng.tr.t[0]
    bg = [ser[k][1] for k in ("bg_left", "bg_right") if k in ser]
    ref = np.mean(bg, axis=0) if bg else None
    cands = {}
    for k in eng.BODY:
        if k in ser:
            t, y, _ = ser[k]
            yy = y - ref if ref is not None else y
            f, p = M.window_spectrum(t, yy, t_end, span, *eng.band, emph=eng.emph, grid_hz=eng.grid_hz)
            if p is not None:
                cands[k] = (f, p, M.spectral_sqi(p))
    return M.fuse(cands)[0] if cands else None


CACHE = ROOT / "dataset" / "cache" / "mcd_motion"


def replay(eng, emph):
    """Re-score the engine's own tracked series every UPDATE_S with a different spectrum setting — identical windows,
    confidence and gate as live, without tracking twice. Returns (session value, n confident)."""
    keep_e, keep_d = eng.emph, eng.details
    eng.emph = emph
    hist = []
    t = np.asarray(eng.tr.t)
    for te in np.arange(eng.t_anchor + eng.MIN_S, t[-1] + 1e-6, eng.UPDATE_S):
        rr, c = eng._estimate(float(te))
        if rr > 0 and c >= 30:
            hist.append(rr)
    eng.emph, eng.details = keep_e, keep_d
    if not hist:
        return None, 0
    h = np.asarray(hist); q1, q3 = np.percentile(h, [25, 75])
    k = h[(h >= q1 - 1.5 * (q3 - q1)) & (h <= q3 + 1.5 * (q3 - q1))]
    return float(np.median(k if len(k) else h)), len(hist)


def run(video, meta):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    eng = M.LiveMotionRR(age_years=30, **VARIANTS["vel"])        # the live behaviour, exactly
    box, i, anchors, last_tr = None, 0, 0, None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % 10 == 0:
            r = detect(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            if r is not None:
                box = (int(r[0]), int(r[1]), int(r[2]), int(r[3]), fr.shape[1], fr.shape[0])
        eng.feed(fr, i / fps, box)
        if eng.tr is not last_tr:
            anchors += 1; last_tr = eng.tr
        i += 1
    cap.release()
    out = dict(vel_session=eng.summary(), vel_n=len(eng.history), vel_whole=whole_clip(eng),
               vel_wall_veto=eng.details.get("wall_veto") if eng.details else None)
    if eng.tr is not None:
        out["pos_session"], out["pos_n"] = replay(eng, VARIANTS["pos"]["emph"])
        keep = eng.emph; eng.emph = VARIANTS["pos"]["emph"]; out["pos_whole"] = whole_clip(eng); eng.emph = keep
        CACHE.mkdir(parents=True, exist_ok=True)
        names = sorted(eng.tr.reg)
        sy, sx, si = eng.tr.series("y"), eng.tr.series("x"), eng.tr.series("i")
        np.savez_compressed(CACHE / (Path(video).stem + ".npz"), t=np.asarray(eng.tr.t), names=np.array(names),
                            Y=np.stack([sy[k][1] for k in names]), X=np.stack([sx[k][1] for k in names]),
                            I=np.stack([si[k][1] for k in names]), t_anchor=eng.t_anchor,
                            rects=np.array([eng.tr.reg[k].rect for k in names]))
    out["anchors"] = anchors
    out["frames"] = i
    real = timestamps(meta, i)
    out["fps_header"] = round(fps, 2)
    out["fps_real"] = round((len(real) - 1) / real[-1], 2) if real is not None and real[-1] > 0 else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "dataset" / "cache" / "rr_mcd_eval.csv"))
    ap.add_argument("--follow", action="store_true",
                    help="keep processing the downloaded subset (subset.json) as files arrive, until all are done "
                         "or none arrives for 20 min")
    a = ap.parse_args()
    db = pd.read_csv(D / "db.csv")
    front = db[(db.camera == "FullHDwebcam")]
    if a.follow:
        import json
        subj = set(json.loads((D / "subset.json").read_text())["subjects"])
        front = front[front.patient_id.isin(subj)]
    rows, t0, done, idle_since = [], time.time(), set(), time.time()
    while True:
        ready = front[[(D / v).exists() and v not in done for v in front.video]]
        if a.limit:
            ready = ready.head(max(0, a.limit - len(done)))
        for r in ready.itertuples():
            done.add(r.video)
            try:
                res = run(D / r.video, D / r.meta)
            except Exception as exc:
                print(r.video, "FAILED", type(exc).__name__, exc, flush=True); continue
            rows.append(dict(id=int(r.patient_id), step=r.step, truth=float(r.respiratory), age=float(r.age), **res))
            print(f"[{len(done)}/{len(front)}] {r.video}: truth {r.respiratory} vel {res['vel_session']} (n={res['vel_n']}) "
                  f"whole {res['vel_whole']} | pos {res['pos_session']} ({time.time()-t0:.0f}s)", flush=True)
        if len(ready):
            idle_since = time.time()
        if not a.follow or len(done) >= len(front) or (a.limit and len(done) >= a.limit) or time.time() - idle_since > 1200:
            break
        time.sleep(20)
    if not rows:
        return 1
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    df = pd.DataFrame(rows)
    tru = df.truth.to_numpy()
    base = np.abs(np.median(tru) - tru)
    print(f"\n{len(df)} recordings, {df.id.nunique()} adults; physician count median {np.median(tru):.0f} "
          f"(range {tru.min():.0f}-{tru.max():.0f})")
    print(f"{'method':14s} {'cover':>6s} {'MAE':>6s} {'<=1':>5s} {'<=2':>5s} {'<=3':>5s} {'corr':>6s}")
    print(f"{'baseline':14s} {'100%':>6s} {base.mean():6.2f} {100*np.mean(base<=1):4.0f}% {100*np.mean(base<=2):4.0f}% {100*np.mean(base<=3):4.0f}%")
    for col in ("vel_session", "vel_whole", "pos_session", "pos_whole"):
        v = df[col].astype(float)
        m = v.notna()
        if m.sum() < 3:
            print(f"{col:14s} coverage {m.mean():.0%}"); continue
        e = np.abs(v[m] - df.truth[m])
        print(f"{col:14s} {100*m.mean():5.0f}% {e.mean():6.2f} {100*np.mean(e<=1):4.0f}% {100*np.mean(e<=2):4.0f}% "
              f"{100*np.mean(e<=3):4.0f}% {np.corrcoef(v[m], df.truth[m])[0,1]:+6.2f}")
    # before -> after: does the camera see the rise the physician saw?
    for col in ("vel_session", "vel_whole", "pos_session"):
        p = df.pivot_table(index="id", columns="step", values=[col, "truth"])
        if ("after" not in p[col]) or ("before" not in p[col]):
            continue
        dc = (p[col]["after"] - p[col]["before"]).dropna()
        dt = (p["truth"]["after"] - p["truth"]["before"]).loc[dc.index]
        if len(dc) >= 5:
            print(f"before->after {col:12s}: n={len(dc)} camera rise {dc.mean():+.2f} (physician {dt.mean():+.2f}); "
                  f"same direction {100*np.mean(np.sign(dc) == np.sign(dt)):.0f}%; corr of changes {np.corrcoef(dc, dt)[0,1]:+.2f}")
    print("written", a.out)


if __name__ == "__main__":
    main()
