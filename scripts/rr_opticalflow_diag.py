#!/usr/bin/env python3
"""
Two more independent respiration signals, both from published methods, neither tried yet:

  lk    : sparse Lucas-Kanade point tracking on a grid of good-features-to-track points inside the chest ROI,
          40x40 window (the window size a 2023 paper on this exact task — chest-point LK tracking for breathing —
          reports needing for reliable tracking; arXiv 2311.08426). Signal = median vertical DISPLACEMENT of all
          successfully-tracked points each frame, not frame-difference ENERGY (rr_chestmotion_diag.py) — this
          captures the true oscillation amplitude and phase, not just "how much changed".
  flow  : dense Farneback optical flow over the chest ROI, VERTICAL component only, spatially averaged — the
          CalibrationPhys (arXiv 2310.15043) justification: respiration motion at a webcam's distance is
          overwhelmingly vertical (chest rise/fall), so keeping only that component should reject more noise
          than a 2D motion-energy measure.

    ./venv/Scripts/python.exe scripts/rr_opticalflow_diag.py [--phys-people 0] [--out dataset/cache/rr_opticalflow_diag.csv]

`--phys-people 0` (default) runs the fast UBFC-rPPG sessions only — see rr_chestmotion_diag.py's docstring for
why the 1024x1024 UBFC-Phys videos are too slow to decode to test every new idea on; raise it once a method here
looks worth the wait.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import hr_data as H                                            # noqa: E402
import hr_replay as R                                           # noqa: E402
from rr_channel_diag import contact_ppg, silver_windows, pair   # noqa: E402
from rr_headmotion_diag import windows as rr_windows            # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LK_PARAMS = dict(winSize=(41, 41), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))


def chest_box(cache_path):
    c = R.load(cache_path)
    valid = c["valid"] & np.isfinite(c["box"][:, 0])
    box = c["box"][valid]
    x1, y1, x2, y2 = np.median(box, axis=0)
    w, h = x2 - x1, y2 - y1
    return (int(round(x1 - 0.25 * w)), int(round(y2 + 0.15 * h)), int(round(x2 + 0.25 * w)), int(round(y2 + 1.6 * h)))


def two_signals(video_path, cache_path):
    """(t, lk_signal, flow_signal) — one sample per decoded frame (after the first)."""
    cx1, cy1, cx2, cy2 = chest_box(cache_path)
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    if not ok:
        return np.array([]), np.array([]), np.array([])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fh, fw = frame.shape[:2]
    rx1, rx2, ry1, ry2 = max(0, cx1), min(fw, cx2), max(0, cy1), min(fh, cy2)
    if rx2 - rx1 < 20 or ry2 - ry1 < 20:
        return np.array([]), np.array([]), np.array([])
    gray0 = cv2.cvtColor(frame[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY)
    pts0 = cv2.goodFeaturesToTrack(gray0, maxCorners=60, qualityLevel=0.01, minDistance=8)
    t, lk_sig, flow_sig, i = [], [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        gray1 = cv2.cvtColor(frame[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY)
        if pts0 is not None and len(pts0) >= 4:
            pts1, st, _ = cv2.calcOpticalFlowPyrLK(gray0, gray1, pts0, None, **LK_PARAMS)
            good_new, good_old = pts1[st.ravel() == 1], pts0[st.ravel() == 1]
            lk_sig.append(float(np.median(good_new[:, 0, 1] - good_old[:, 0, 1])) if len(good_new) else 0.0)
            if len(good_new) < 15:                     # too many points lost: refresh the tracked set
                pts0 = cv2.goodFeaturesToTrack(gray1, maxCorners=60, qualityLevel=0.01, minDistance=8)
            else:
                pts0 = good_new.reshape(-1, 1, 2)
        else:
            lk_sig.append(0.0)
            pts0 = cv2.goodFeaturesToTrack(gray1, maxCorners=60, qualityLevel=0.01, minDistance=8)
        flow = cv2.calcOpticalFlowFarneback(gray0, gray1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flow_sig.append(float(np.mean(flow[..., 1])))          # vertical component only, spatial mean
        gray0 = gray1
        t.append(i / fps)
    cap.release()
    return np.array(t), np.array(lk_sig), np.array(flow_sig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys-people", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "dataset" / "cache" / "rr_opticalflow_diag.csv"))
    a = ap.parse_args()
    sess = [s for s in H.discover() if s["gt_kind"] == "d2"]
    phys = [s for s in H.discover() if s["gt_kind"] == "phys"]
    people = sorted({s["subject"] for s in phys}, key=H._num)[: a.phys_people]
    sess += [s for s in phys if s["subject"] in people]

    rows, t0 = [], time.time()
    for n, s in enumerate(sess, 1):
        cache = ROOT / "dataset" / "cache" / "roi_mp" / f"{s['id']}.npz"
        if not cache.is_file():
            continue
        try:
            ppg, fs = contact_ppg(s)
            ref_w = silver_windows(ppg, fs)
            t, lk, flow = two_signals(s["video"], cache)
            if len(t) == 0:
                print(f"[{n}/{len(sess)}] {s['id']:16s} no usable chest box", flush=True)
                continue
            lk_w, flow_w = rr_windows(t, lk), rr_windows(t, flow)
        except Exception as exc:
            print(f"[{n}/{len(sess)}] {s['id']:16s} FAILED: {type(exc).__name__}: {exc}", flush=True)
            continue
        for label, w_ in (("lk", lk_w), ("flow", flow_w)):
            refs, cams = pair(ref_w, w_, 1)
            for r_, c_ in zip(refs, cams):
                rows.append(dict(id=s["id"], dataset=s["dataset"], condition=s["condition"], method=label, ref_rr=r_, cam_rr=c_))
        print(f"[{n}/{len(sess)}] {s['id']:16s} ref_w={len(ref_w)} lk_w={len(lk_w)} flow_w={len(flow_w)} ({time.time()-t0:.0f}s)", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "dataset", "condition", "method", "ref_rr", "cam_rr"])
        w.writeheader(); w.writerows(rows)

    print("\n--- optical-flow methods vs silver reference, window level ---")
    for label in ("lk", "flow"):
        sel = [r for r in rows if r["method"] == label]
        if len(sel) < 10:
            print(f"{label:6s}: only {len(sel)} rows"); continue
        ref = np.array([r["ref_rr"] for r in sel]); cam = np.array([r["cam_rr"] for r in sel]); e = np.abs(cam - ref)
        base = np.abs(np.median(ref) - ref)
        print(f"{label:6s} n={len(sel):6d}  MAE {e.mean():5.2f}  med {np.median(e):5.2f}  within2 {100*np.mean(e<=2):4.0f}%  "
              f"corr {np.corrcoef(cam, ref)[0, 1]:+.2f}  | baseline MAE {base.mean():.2f}")
    print("\nwritten", a.out)


if __name__ == "__main__":
    main()
