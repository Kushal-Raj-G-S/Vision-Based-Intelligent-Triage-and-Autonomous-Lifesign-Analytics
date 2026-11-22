#!/usr/bin/env python3
"""
Real-truth evaluation of the motion respiration engine (core/rr_motion.py) on the open paediatric chest-video dataset
(scripts/fetch_peds_rr_videos.py; 332 children under 5, rate set by a two-reviewer video expert panel).

These videos show a bare chest/abdomen with no face, so the engine runs in GRID mode: the frame is tiled, every tile
is tracked by sub-pixel phase correlation in both axes, and spectral quality decides which tiles carry breathing.
Truth is one counted rate per ~60 s video, so each video is scored once, over its whole length.

    ./venv/Scripts/python.exe scripts/rr_peds_eval.py [--limit N] [--grid 4]

Reports MAE / median / within-2,3,5 against the panel, a constant-guess baseline, and agreement with the WHO
fast-breathing (pneumonia danger-sign) cut-offs by age: >=60 (<2 months), >=50 (2-11 months), >=40 (12-59 months).
Per-channel numbers are written to CSV so a channel selector can later be trained and tested by child.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core import rr_motion as M      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
VID = ROOT / "dataset" / "rr_video" / "peds_bd"
BAND = (0.25, 1.40)                  # 15-84 br/min: children under five
WORK_W = 480                         # downscale width for tracking speed


def who_fast(rr, age_m):
    thr = 60 if age_m < 2 else (50 if age_m < 12 else 40)
    return rr >= thr


def track_video(path, grid):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, fr = cap.read()
    if not ok:
        return None
    s = WORK_W / fr.shape[1]
    W, H = WORK_W, int(round(fr.shape[0] * s))
    border = (int(0.08 * W), int(0.08 * H), int(0.92 * W), int(0.92 * H))
    rects = M.grid_regions(border, grid, grid)
    tr = M.MotionTracker((0, 0, W, H), W, H, rects=rects, scale_px=H)
    i = 0
    while ok:
        g = cv2.cvtColor(cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        tr.update(g, i / fps)
        i += 1
        ok, fr = cap.read()
    cap.release()
    return tr


CACHE = ROOT / "dataset" / "cache" / "peds_motion"


def cached_motion(path, grid):
    """(t, names, Y[tiles, T], X[tiles, T]) — tracked once, then replayed (tracking is ~all the cost)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    c = CACHE / f"{path.stem}_g{grid}.npz"
    if c.exists():
        z = np.load(c, allow_pickle=False)
        if "I" in z.files:
            return z["t"], list(z["names"]), z["Y"], z["X"], z["I"]
    tr = track_video(path, grid)
    if tr is None:
        return None
    sy, sx, si = tr.series("y"), tr.series("x"), tr.series("i")
    names = sorted(sy)
    t = sy[names[0]][0]
    Y = np.stack([sy[k][1] for k in names]); X = np.stack([sx[k][1] for k in names])
    I = np.stack([si[k][1] for k in names])
    np.savez_compressed(c, t=t, names=np.array(names), Y=Y, X=X, I=I)
    return t, names, Y, X, I


EMPH, GRID = 0.0, 4.0


def channels(t, names, Y, X, I=None, cmr=True, use=("y", "x", "i")):
    """Per-tile spectra. cmr=True subtracts the per-frame MEDIAN motion of all tiles first (common-mode rejection):
    a caregiver's breathing or a hand-held camera moves the whole picture together; the child's own breathing
    deforms the chest RELATIVE to the rest of the frame, which is what survives the subtraction."""
    out = {}
    for axis, A in (("y", Y), ("x", X), ("i", I)):
        if A is None or axis not in use:
            continue
        if axis == "i":                       # brightness: remove each tile's own level, then global exposure drift
            A = A - A.mean(axis=1, keepdims=True)
        if cmr:
            A = A - np.median(A, axis=0, keepdims=True)
        for k, y in zip(names, A):
            f, p = M.window_spectrum(t, y, t[-1], win_s=t[-1] - t[0] + 1e-3, lo=BAND[0], hi=BAND[1],
                                     emph=EMPH, grid_hz=GRID)
            if p is not None:
                out[f"{k}{axis}"] = (f, p, M.spectral_sqi(p))
    return out


def estimates(ch):
    if not ch:
        return {}
    ranked = sorted(ch.items(), key=lambda kv: -kv[1][2])
    best = ranked[0][1]
    top5 = dict(ranked[:5])
    rr_top5 = [M.rr_from_spectrum(f, p) for f, p, _ in top5.values()]
    return dict(best_sqi=M.rr_from_spectrum(best[0], best[1]),
                fuse_all=M.fuse(ch)[0],
                fuse_top5=M.fuse(top5)[0],
                median_top5=float(np.median(rr_top5)),
                best_sqi_value=best[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="skip the first N videos (the ones settings were tuned on)")
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--no-cmr", action="store_true", help="disable common-mode rejection (raw tile motion)")
    ap.add_argument("--use", default="yxi", help="channel kinds: y (vertical), x (horizontal), i (shading)")
    ap.add_argument("--out", default=str(ROOT / "dataset" / "cache" / "rr_peds_eval.csv"))
    ap.add_argument("--emph", type=float, default=0.0, help="spectral pre-emphasis exponent (2 = velocity)")
    ap.add_argument("--grid-hz", type=float, default=4.0)
    a = ap.parse_args()
    global EMPH, GRID
    EMPH, GRID = a.emph, a.grid_hz
    import pandas as pd
    truth = pd.read_stata(VID / "Data Respiratory Rate Counting from Video Recording.dta")
    if a.skip:
        truth = truth.iloc[a.skip:]
    if a.limit:
        truth = truth.head(a.limit)
    rows, chan_rows, t0 = [], [], time.time()
    for n, r in enumerate(truth.itertuples(), 1):
        path = VID / f"{r.filename}.mp4"
        if not path.exists():
            continue
        try:
            mot = cached_motion(path, a.grid)
            ch = channels(*mot, cmr=not a.no_cmr, use=tuple(a.use)) if mot else {}
            est = estimates(ch)
        except Exception as exc:
            print(r.filename, "FAILED", type(exc).__name__, exc, flush=True); continue
        if not est:
            continue
        rows.append(dict(file=r.filename, age_m=int(r.age), truth=float(r.respiratory_rate), **est))
        for k, (f, p, q) in ch.items():
            chan_rows.append(dict(file=r.filename, channel=k, rr=M.rr_from_spectrum(f, p), sqi=round(q, 4),
                                  truth=float(r.respiratory_rate)))
        if n % 10 == 0:
            print(f"[{n}/{len(truth)}] {time.time() - t0:.0f}s", flush=True)

    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(a.out.replace(".csv", "_channels.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(chan_rows[0])); w.writeheader(); w.writerows(chan_rows)

    tru = np.array([x["truth"] for x in rows]); age = np.array([x["age_m"] for x in rows])
    print(f"\n{len(rows)} videos; truth median {np.median(tru):.1f} (10-90%: {np.percentile(tru,10):.0f}-{np.percentile(tru,90):.0f}) br/min")
    base = np.abs(np.median(tru) - tru)
    print(f"{'method':14s} {'MAE':>6s} {'med':>6s} {'<=2':>5s} {'<=3':>5s} {'<=5':>5s} {'corr':>6s}  WHO fast-breathing agree / sens / spec")
    print(f"{'baseline':14s} {base.mean():6.2f} {np.median(base):6.2f} {100*np.mean(base<=2):4.0f}% {100*np.mean(base<=3):4.0f}% {100*np.mean(base<=5):4.0f}%")
    truth_fast = np.array([who_fast(t, g) for t, g in zip(tru, age)])
    for mth in ("best_sqi", "fuse_all", "fuse_top5", "median_top5"):
        est = np.array([x[mth] for x in rows]); e = np.abs(est - tru)
        pf = np.array([who_fast(v, g) for v, g in zip(est, age)])
        sens = np.mean(pf[truth_fast]) if truth_fast.any() else float("nan")
        spec = np.mean(~pf[~truth_fast]) if (~truth_fast).any() else float("nan")
        print(f"{mth:14s} {e.mean():6.2f} {np.median(e):6.2f} {100*np.mean(e<=2):4.0f}% {100*np.mean(e<=3):4.0f}% "
              f"{100*np.mean(e<=5):4.0f}% {np.corrcoef(est, tru)[0,1]:+6.2f}  {100*np.mean(pf==truth_fast):3.0f}% / "
              f"{100*sens:3.0f}% / {100*spec:3.0f}%")
    print(f"(fast breathing by the panel: {truth_fast.sum()} of {len(rows)} children)")
    print("written", a.out)


if __name__ == "__main__":
    main()
