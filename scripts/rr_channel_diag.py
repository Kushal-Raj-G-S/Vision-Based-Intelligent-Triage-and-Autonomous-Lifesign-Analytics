#!/usr/bin/env python3
"""
Channel-by-channel RR diagnostic (follow-on to scripts/rr_silver_check.py): is it the FUSION that fails, or is
every individual channel uninformative?

rr_silver_check.py compared only the session-level FUSED camera answer against the silver (contact-pulse)
reference, one point per session (n=106). This script compares RIAV alone, RIIV alone, and the fused answer,
at WINDOW level (one point every ~3 s, matching validate_rr_bidmc.py's own evaluation stride) against the SAME
silver reference, giving far more statistical power per session and directly separating "the fusion drags a
good channel down" from "neither channel carries real information from a camera/video ROI at all".

    ./venv/Scripts/python.exe scripts/rr_channel_diag.py [--phys-people 25] [--out dataset/cache/rr_channel_diag.csv]

Camera side: the production replay (core/rppg.py via scripts/hr_replay.py), unmodified — `_riv_candidate` is
monkeypatched only to RECORD its own return values as they are already computed inside `_estimate_rr`'s normal
fusion call, so this measures the exact numbers the live system already produces internally, not a re-derivation.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import hr_data as H                                    # noqa: E402
import hr_replay as R                                  # noqa: E402
from validate_rr_bidmc import _production_estimator    # noqa: E402
from core.rppg import AdvancedRPPG                     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RR_GATE = 30.0
PAIR_TOL_S = 3.0          # a camera window pairs with the nearest silver window within this many seconds


def _variant_rgb(c, name):
    """Lazily import hr_roi_variants (only needed for non-"prod" variants, which need dataset/cache/roi_mp)."""
    from hr_roi_variants import variant_rgb
    return variant_rgb(c, name)


def contact_ppg(s):
    if s["gt_kind"] == "d2":
        rows = [np.array(l.split(), float) for l in open(s["gt_path"]).read().strip().splitlines()]
        ppg, t = rows[0], rows[2]
        fs = 1.0 / float(np.median(np.diff(t)))
        return ppg, fs
    vals = np.array([float(x) for x in open(s["gt_path"], encoding="utf-8", errors="ignore").read().split()])
    return resample_poly(vals, 15, 32), 30.0


def silver_windows(ppg, fs, win_s=60.0, step_s=3.0):
    """[(t_end, rr, conf), ...] for every window — the per-window series `reference_rr()` only ever aggregated."""
    est = _production_estimator(fs)
    L = len(ppg) / fs
    out, e = [], 30.0
    while e <= L + 1e-6:
        buf = ppg[max(0, int((e - win_s) * fs)):int(e * fs)]
        rr, conf = est(buf)
        out.append((e, rr, conf))
        e += step_s
    return out


def camera_windows(cache_path, fps_hint=None, variant="prod"):
    """[(t, rr_riav, conc_riav, rr_riiv, conc_riiv, rr_fused, conf_fused), ...] - one row per PRODUCTION RR
    recompute (throttled to _RR_UPDATE_HZ, same as a live session), from the real per-frame replay.

    `variant="prod"` uses the cache's own pooled colour unchanged (the deployed Haar/outline-included value).
    Any other value (e.g. "clean") is resolved via scripts/hr_roi_variants.variant_rgb against a landmark cache
    (dataset/cache/roi_mp) — same variants Era 21 used for heart rate, reused here unchanged for respiration.
    """
    c = R.load(cache_path)
    fps = c["meta"]["fps"]
    if variant == "prod":
        rgb_all, valid_all = c["rgb"], c["valid"]
    else:
        valid_all = c["valid"] & np.isfinite(c["parts_clean"][:, 0, 0])    # landmark cache: only frames it actually tracked
        rgb_all = _variant_rgb({**c, "valid": valid_all}, variant)
    eng = AdvancedRPPG(fps=int(round(fps)), window_size=max(300, int(fps * 10)), algorithm="CHROM")
    captured = []
    orig = eng._riv_candidate

    def spy(grid, t, series, dedrift=False, lo=None, hi=None):
        rr, conc = orig(grid, t, series, dedrift=dedrift, lo=lo, hi=hi)
        captured.append((dedrift, rr, conc))
        return rr, conc
    eng._riv_candidate = spy

    rgb, valid, motion = rgb_all, valid_all, c["motion"]
    rows, frame_i = [], 0
    for i in range(len(valid)):
        if not valid[i]:
            continue
        r_, g_, b_ = (float(x) for x in rgb[i])
        eng.add_frame((r_, g_, b_), motion_delta=float(motion[i]))
        before = len(captured)
        eng.process_ppg_signal()
        frame_i += 1
        if len(captured) > before:                           # this frame was a fresh RR recompute
            riav = riiv = (None, None)
            for dedrift, rr, conc in captured[before:]:
                (riiv if dedrift else riav).__class__        # no-op, keeps intent obvious
                if dedrift:
                    riiv = (rr, conc)
                else:
                    riav = (rr, conc)
            fused_rr, fused_conf = eng._rr_cached
            t_now = frame_i / fps
            rows.append((t_now, riav[0] or 0.0, riav[1] or 0.0, riiv[0] or 0.0, riiv[1] or 0.0, fused_rr, fused_conf))
    return rows


def pair(ref_w, cam_w, key_idx):
    """Nearest-time pairing within PAIR_TOL_S. `key_idx` selects which camera rr column (2, 4 or 5)."""
    if not ref_w or not cam_w:
        return [], []
    ref_t = np.array([w[0] for w in ref_w])
    out_ref, out_cam = [], []
    for row in cam_w:
        t_cam, rr_cam = row[0], row[key_idx]
        if rr_cam <= 0:
            continue
        j = int(np.argmin(np.abs(ref_t - t_cam)))
        if abs(ref_t[j] - t_cam) <= PAIR_TOL_S and ref_w[j][1] is not None and ref_w[j][2] >= RR_GATE:
            out_ref.append(ref_w[j][1])
            out_cam.append(rr_cam)
    return out_ref, out_cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys-people", type=int, default=25)
    ap.add_argument("--out", default=str(ROOT / "dataset" / "cache" / "rr_channel_diag.csv"))
    ap.add_argument("--roi-dir", default="roi", help="dataset/cache/<roi-dir> - 'roi' (Haar, prod) or 'roi_mp' (landmark)")
    ap.add_argument("--variant", default="prod", help="prod|clean|forehead|cheeks|talk_forehead - see scripts/hr_roi_variants.py")
    a = ap.parse_args()
    sess = [s for s in H.discover() if s["gt_kind"] == "d2"]
    phys = [s for s in H.discover() if s["gt_kind"] == "phys"]
    people = sorted({s["subject"] for s in phys}, key=H._num)[: a.phys_people]
    sess += [s for s in phys if s["subject"] in people]

    rows = []
    t0 = time.time()
    for n, s in enumerate(sess, 1):
        cache = ROOT / "dataset" / "cache" / a.roi_dir / f"{s['id']}.npz"
        if not cache.is_file():
            continue
        try:
            ppg, fs = contact_ppg(s)
            ref_w = silver_windows(ppg, fs)
            cam_w = camera_windows(cache, variant=a.variant)
        except Exception as exc:
            print(f"[{n}/{len(sess)}] {s['id']:16s} FAILED: {type(exc).__name__}: {exc}", flush=True)
            continue
        for label, col in (("riav", 1), ("riiv", 3), ("fused", 5)):
            refs, cams = pair(ref_w, cam_w, col)
            for r_, c_ in zip(refs, cams):
                rows.append(dict(id=s["id"], dataset=s["dataset"], condition=s["condition"], channel=label, ref_rr=r_, cam_rr=c_))
        print(f"[{n}/{len(sess)}] {s['id']:16s} ref_windows={len(ref_w)} cam_windows={len(cam_w)} ({time.time() - t0:.0f}s)", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "dataset", "condition", "channel", "ref_rr", "cam_rr"])
        w.writeheader(); w.writerows(rows)

    print("\n--- per-channel, window level, all sessions pooled ---")
    for label in ("riav", "riiv", "fused"):
        sel = [r for r in rows if r["channel"] == label]
        if len(sel) < 10:
            print(f"{label:6s}: only {len(sel)} paired windows — too few"); continue
        ref = np.array([r["ref_rr"] for r in sel]); cam = np.array([r["cam_rr"] for r in sel]); e = np.abs(cam - ref)
        base = np.abs(np.median(ref) - ref)
        print(f"{label:6s}: n={len(sel):5d}  MAE {e.mean():5.2f}  median {np.median(e):5.2f}  within2 {100*np.mean(e<=2):4.0f}%  "
              f"corr {np.corrcoef(cam, ref)[0, 1]:+.2f}   | baseline(always {np.median(ref):.1f}) MAE {base.mean():.2f}")
    print("\nwritten", a.out)


if __name__ == "__main__":
    main()
