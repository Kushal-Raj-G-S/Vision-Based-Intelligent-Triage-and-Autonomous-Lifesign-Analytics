#!/usr/bin/env python3
"""
A genuinely different respiration signal: small vertical head motion (breathing moves the torso, which moves the
head/neck a little), tracked from the already-cached face box position — NOT rPPG amplitude/baseline modulation
at all. Tests whether this carries real information where RIAV/RIIV (scripts/rr_channel_diag.py) did not.

    ./venv/Scripts/python.exe scripts/rr_headmotion_diag.py [--phys-people 25] [--out dataset/cache/rr_headmotion_diag.csv]

Needs dataset/cache/roi_mp/ (the landmark cache; same sessions scripts/rr_channel_diag.py already uses). Cheap:
pure numpy on an already-cached ~1500-sample-per-session series, no video re-reading, no DSP-engine replay.

Same silver (contact-pulse-derived) reference and windowing as rr_channel_diag.py, for a direct, fair comparison.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal as sp
from scipy.signal import resample_poly

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import hr_data as H                                    # noqa: E402
import hr_replay as R                                  # noqa: E402
from rr_channel_diag import contact_ppg, silver_windows, pair  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BAND = (0.10, 0.60)       # 6-36 br/min: deliberately NOT reusing the RIV pipeline's HR-adaptive band — this is a
                          # structurally different signal (motion, not pulse modulation), so no reason its useful
                          # band should track heart rate the way a cardiac-derived RIV channel's does.
WIN_S, STEP_S = 60.0, 3.0


def head_series(cache_path):
    """(t_seconds, y_center_px) for every valid frame, at the session's native fps."""
    c = R.load(cache_path)
    valid = c["valid"] & np.isfinite(c["box"][:, 0])
    box = c["box"][valid]
    fps = c["meta"]["fps"]
    t = np.where(valid)[0] / fps
    y = (box[:, 1] + box[:, 3]) / 2.0
    # Normalise by the box's own height, so head-bob size is reported relative to face size (removes a
    # person-specific/distance-specific scale factor rather than mixing raw pixels across sessions).
    h = np.maximum(box[:, 3] - box[:, 1], 1.0)
    return t, y / h


def windows(t, y, win_s=WIN_S, step_s=STEP_S, fs_grid=4.0):
    """[(t_end, rr, conc), ...] — same sliding-window shape as rr_channel_diag.silver_windows, for a fair pairing."""
    out = []
    if len(t) < 10 or t[-1] < win_s:
        return out
    e = win_s
    while e <= t[-1] + 1e-6:
        m = (t > e - win_s) & (t <= e)
        if m.sum() < win_s * 2:                       # need at least ~2 samples/s worth of coverage
            e += step_s; continue
        tw, yw = t[m], y[m]
        grid = np.arange(tw[0], tw[-1], 1.0 / fs_grid)
        if len(grid) < 16:
            e += step_s; continue
        yg = np.interp(grid, tw, yw)
        yg = sp.detrend(yg, type="linear")
        try:
            sos = sp.butter(3, BAND, btype="band", fs=fs_grid, output="sos")
            yg = sp.sosfiltfilt(sos, yg)
        except Exception:
            e += step_s; continue
        f, p = sp.welch(yg, fs=fs_grid, window="hann", nperseg=len(yg), nfft=4096)
        m2 = (f >= BAND[0]) & (f <= BAND[1])
        if not m2.any():
            e += step_s; continue
        fb, pb = f[m2], p[m2]
        k = int(np.argmax(pb))
        rr = float(fb[k] * 60.0)
        conc = float(pb[k] / (pb.sum() + 1e-12) * 100.0)      # this peak's share of in-band power, as a 0-100ish "confidence"
        out.append((e, rr, conc))
        e += step_s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys-people", type=int, default=25)
    ap.add_argument("--out", default=str(ROOT / "dataset" / "cache" / "rr_headmotion_diag.csv"))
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
            t, y = head_series(cache)
            cam_w = windows(t, y)
        except Exception as exc:
            print(f"[{n}/{len(sess)}] {s['id']:16s} FAILED: {type(exc).__name__}: {exc}", flush=True)
            continue
        refs, cams = pair(ref_w, cam_w, 1)
        for r_, c_ in zip(refs, cams):
            rows.append(dict(id=s["id"], dataset=s["dataset"], condition=s["condition"], ref_rr=r_, cam_rr=c_))
        print(f"[{n}/{len(sess)}] {s['id']:16s} ref_w={len(ref_w)} head_w={len(cam_w)} paired={len(refs)} ({time.time()-t0:.0f}s)", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "dataset", "condition", "ref_rr", "cam_rr"])
        w.writeheader(); w.writerows(rows)

    print("\n--- head-motion vs silver reference, window level ---")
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
