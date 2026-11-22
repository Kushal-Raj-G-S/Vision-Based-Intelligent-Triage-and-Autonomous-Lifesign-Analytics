#!/usr/bin/env python3
"""
A third, independent respiration signal: actual chest/shoulder motion ENERGY (frame-to-frame pixel difference in
a region below the tracked face, not the coarse face-box CENTRE scripts/rr_headmotion_diag.py used). Breathing
moves fabric/skin at the chest and shoulders; this should be a much larger, finer-grained signal than a 1-2 px
head wobble, if it is visible in this footage at all.

    ./venv/Scripts/python.exe scripts/rr_chestmotion_diag.py [--phys-people 25] [--out dataset/cache/rr_chestmotion_diag.csv]

Needs the real video (re-decoded, since motion ENERGY needs actual pixels, not the cached colour means) + the
roi_mp cache (for where to put the chest box, taken from the session's own median tracked face box). Same silver
reference / windowing as the other rr_*_diag.py scripts, for a fair three-way comparison.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import signal as sp

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import hr_data as H                                            # noqa: E402
import hr_replay as R                                           # noqa: E402
from rr_channel_diag import contact_ppg, silver_windows, pair   # noqa: E402
from rr_headmotion_diag import windows as rr_windows            # noqa: E402 - reuses the SAME Welch/band logic

ROOT = Path(__file__).resolve().parent.parent


def chest_motion_series(video_path, cache_path):
    """(t_seconds, motion_energy) — mean |frame difference| inside a chest/shoulder box placed below the
    session's own median tracked face box, one sample per decoded frame."""
    c = R.load(cache_path)
    valid = c["valid"] & np.isfinite(c["box"][:, 0])
    box = c["box"][valid]
    fps = c["meta"]["fps"]
    x1, y1, x2, y2 = np.median(box, axis=0)
    w, h = x2 - x1, y2 - y1
    cx1, cx2 = int(round(x1 - 0.25 * w)), int(round(x2 + 0.25 * w))      # a bit wider than the face (shoulders)
    cy1 = int(round(y2 + 0.15 * h))                                     # start just below the chin
    cy2 = int(round(y2 + 1.6 * h))                                      # down to roughly chest height

    cap = cv2.VideoCapture(str(video_path))
    prev, t_list, m_list, i = None, [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fh, fw = frame.shape[:2]
        rx1, rx2 = max(0, cx1), min(fw, cx2)
        ry1, ry2 = max(0, cy1), min(fh, cy2)
        if rx2 <= rx1 or ry2 <= ry1:
            cap.release()
            return np.array([]), np.array([]), (cx1, cy1, cx2, cy2, fw, fh)     # no usable chest region at all
        roi = cv2.cvtColor(frame[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            t_list.append(i / fps)
            m_list.append(float(np.mean(np.abs(roi - prev))))
        prev = roi
        i += 1
    cap.release()
    return np.array(t_list), np.array(m_list), (cx1, cy1, cx2, cy2, fw, fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys-people", type=int, default=25)
    ap.add_argument("--out", default=str(ROOT / "dataset" / "cache" / "rr_chestmotion_diag.csv"))
    a = ap.parse_args()
    sess = [s for s in H.discover() if s["gt_kind"] == "d2"]
    phys = [s for s in H.discover() if s["gt_kind"] == "phys"]
    people = sorted({s["subject"] for s in phys}, key=H._num)[: a.phys_people]
    sess += [s for s in phys if s["subject"] in people]

    rows, t0, no_room = [], time.time(), 0
    for n, s in enumerate(sess, 1):
        cache = ROOT / "dataset" / "cache" / "roi_mp" / f"{s['id']}.npz"
        if not cache.is_file():
            continue
        try:
            ppg, fs = contact_ppg(s)
            ref_w = silver_windows(ppg, fs)
            t, y, box_info = chest_motion_series(s["video"], cache)
            if len(t) == 0:
                no_room += 1
                print(f"[{n}/{len(sess)}] {s['id']:16s} NO ROOM for a chest box {box_info} ({time.time()-t0:.0f}s)", flush=True)
                continue
            # chest motion is a POWER/energy signal, not a signed position — rectify is wrong (it's already >=0),
            # but its mean level drifts with overall activity, so detrend handles that the same way head-motion does.
            cam_w = rr_windows(t, y)
        except Exception as exc:
            print(f"[{n}/{len(sess)}] {s['id']:16s} FAILED: {type(exc).__name__}: {exc}", flush=True)
            continue
        refs, cams = pair(ref_w, cam_w, 1)
        for r_, c_ in zip(refs, cams):
            rows.append(dict(id=s["id"], dataset=s["dataset"], condition=s["condition"], ref_rr=r_, cam_rr=c_))
        print(f"[{n}/{len(sess)}] {s['id']:16s} ref_w={len(ref_w)} chest_w={len(cam_w)} paired={len(refs)} ({time.time()-t0:.0f}s)", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "dataset", "condition", "ref_rr", "cam_rr"])
        w.writeheader(); w.writerows(rows)

    print(f"\n{no_room} sessions had no usable chest region at all (face too close to a frame edge).")
    print("--- chest-motion vs silver reference, window level ---")
    for name, sel in (("ALL", rows), ("rPPG", [r for r in rows if r["dataset"] != "ubfc_phys"]),
                      ("Phys", [r for r in rows if r["dataset"] == "ubfc_phys"]),
                      *[(f"Phys/{c}", [r for r in rows if r["dataset"] == "ubfc_phys" and r["condition"] == c])
                        for c in ("rest", "speech", "arithmetic")]):
        if len(sel) < 10:
            print(f"{name:10s}: only {len(sel)} rows"); continue
        ref = np.array([r["ref_rr"] for r in sel]); cam = np.array([r["cam_rr"] for r in sel]); e = np.abs(cam - ref)
        base = np.abs(np.median(ref) - ref)
        print(f"{name:10s} n={len(sel):6d}  MAE {e.mean():5.2f}  med {np.median(e):5.2f}  within2 {100*np.mean(e<=2):4.0f}%  "
              f"corr {np.corrcoef(cam, ref)[0, 1]:+.2f}  | baseline MAE {base.mean():.2f}")
    print("\nwritten", a.out)


if __name__ == "__main__":
    main()
