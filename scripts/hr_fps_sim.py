#!/usr/bin/env python3
"""
How much does a SLOW webcam cost the heart-rate pipeline? (live laptop webcams deliver ~10-15 real fps in room light)

Each cached session (dataset/cache/roi, 125 sessions) is re-filmed by a simulated camera at F fps: one camera frame
every 1/F s whose colour is the MEAN of the source frames inside its exposure window (auto-exposure in dim light keeps
the shutter open ~the whole frame interval). Those frames then go through the app's LIVE path exactly:
core.live_resampler.UniformResampler (30 Hz grid, by timestamp) -> AdvancedRPPG(fps=30) -> HREnsembleSession.

    ./venv/Scripts/python.exe scripts/hr_fps_sim.py --fps native 15 10 --workers 4

CAVEAT: the deployed ensemble models were trained on ALL 125 of these sessions, so the ABSOLUTE ensemble MAE here is
in-sample (optimistic). What this measures fairly is the CHANGE from native fps to 15/10 fps, same models, same data.
"""
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.full_speed import keep_full_speed  # noqa: E402
keep_full_speed()

CACHE = Path(__file__).resolve().parent.parent / "dataset" / "cache" / "roi"
OUT = Path(__file__).resolve().parent.parent / "dataset" / "cache" / "fps_sim"

_M = None


def _models():
    global _M
    if _M is None:
        from core import hr_ensemble as E
        _M = E.load_models()
    return _M


def camera_frames(c, F, expo_frac=1.0):
    """Yield (t, rgb, motion) for a simulated F-fps camera over a cached session. F=None -> the source frames as-is."""
    fs = float(c["meta"]["fps"])
    rgb, valid, motion = np.asarray(c["rgb"], float), np.asarray(c["valid"], bool), np.asarray(c["motion"], float)
    n = len(valid)
    if F is None:
        for i in range(n):
            if valid[i]:
                yield i / fs, tuple(rgb[i]), float(motion[i])
        return
    T = n / fs
    for k in range(1, int(T * F)):
        t1 = k / F
        t0 = t1 - expo_frac / F
        a, b = int(np.ceil(t0 * fs)), int(np.floor(t1 * fs))
        idx = np.arange(max(a, 0), min(b, n - 1) + 1)
        idx = idx[valid[idx]] if len(idx) else idx
        if not len(idx):
            continue
        yield t1, tuple(rgb[idx].mean(0)), float(motion[idx].max())


def run_one(args):
    sid, F, expo_frac, use_ens = args
    from core.live_resampler import UniformResampler
    from core.rppg import AdvancedRPPG
    import hr_replay as R
    c = R.load(CACHE / f"{sid}.npz")
    eng = AdvancedRPPG(fps=30, window_size=300, algorithm="CHROM")
    eng.capture_spectra = use_ens                      # the ensemble reads the main engine's spectra (as in the app)
    ses = None
    if use_ens:
        from core import hr_ensemble as E
        ses = E.HREnsembleSession(_models(), 30, 300, threaded=False)
    rs = UniformResampler(fs=30.0)
    n_cam = 0
    for t, rgb, mot in camera_frames(c, F, expo_frac):
        n_cam += 1
        for g, m in rs.push(t, rgb, mot):
            eng.add_frame(g, motion_delta=m)
            res = eng.process_ppg_signal()
            if ses is not None:
                ses.feed(g, m, res)
    summ = eng.get_final_summary() or {}
    classical = float(summ.get("final_bpm") or np.nan)
    ens = np.nan
    if ses is not None:
        ses.finalize()
        e = ses.estimate()
        ens = float(e["bpm"]) if e["bpm"] is not None else np.nan
    return sid, F, classical, ens, n_cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", nargs="+", default=["native", "15", "10"])
    ap.add_argument("--expo", type=float, default=1.0, help="exposure as a fraction of the frame interval")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-ensemble", action="store_true")
    a = ap.parse_args()
    import hr_data as D
    sessions = {s["id"]: s for s in D.discover()}
    ids = sorted(p.stem for p in CACHE.glob("*.npz") if p.stem in sessions)
    if a.limit:
        ids = ids[:a.limit]
    truth = {}
    for sid in ids:
        info = D.reference_info(sessions[sid])
        truth[sid] = (info["robust"], sessions[sid]["dataset"], sessions[sid]["condition"])
    Fs = [None if f == "native" else float(f) for f in a.fps]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"sessions_expo{a.expo:g}.csv"
    rows = []
    if path.exists():                                    # resume: keep finished rows, run only what is missing
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                F = None if r["camera_fps"] == "native" else float(r["camera_fps"])
                rows.append((r["session"], F, float(r["classical"]), float(r["ensemble"]), int(r["camera_frames"])))
    done = {(r[0], r[1]) for r in rows}
    # session-major order: each session's conditions finish together, so a partial run is already a paired comparison
    jobs = [(sid, F, a.expo, not a.no_ensemble) for sid in ids for F in Fs if (sid, F) not in done]
    new = not path.exists()
    t0 = time.time()
    with open(path, "a", newline="") as f, Pool(a.workers) as pool:
        w = csv.writer(f)
        if new:
            w.writerow(["session", "dataset", "condition", "camera_fps", "truth", "classical", "ensemble", "camera_frames"])
        for k, r in enumerate(pool.imap(run_one, jobs, chunksize=1), 1):
            sid, F, cl, en, n = r
            rows.append(r)
            w.writerow([sid, truth[sid][1], truth[sid][2], "native" if F is None else F, truth[sid][0], cl, en, n])
            f.flush()
            if k % 10 == 0:
                print(f"  {k}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)
    have = {(r[0], r[1]) for r in rows}
    full = {sid for sid in ids if all((sid, F) in have for F in Fs)}
    rows = [r for r in rows if r[0] in full and r[1] in Fs]
    print(f"\nexposure = {a.expo:g} x frame interval, {len(full)} paired sessions (ensemble absolute MAE is IN-SAMPLE)\n")
    print(f"{'camera fps':>10s} | {'classical MAE':>13s} {'>20 miss':>8s} | {'ensemble MAE':>12s} {'>20 miss':>8s} | {'Phys MAE ens':>12s} {'rPPG MAE ens':>12s}")
    for F in Fs:
        sel = [r for r in rows if r[1] == F]
        tr = np.array([truth[r[0]][0] for r in sel])
        cl = np.array([r[2] for r in sel]); en = np.array([r[3] for r in sel])
        ph = np.array([truth[r[0]][1] == "ubfc_phys" for r in sel], dtype=bool)
        ec, ee = np.abs(cl - tr), np.abs(en - tr)
        print(f"{'native' if F is None else f'{F:g}':>10s} | {np.nanmean(ec):13.2f} {int(np.nansum(ec > 20)):8d} | "
              f"{np.nanmean(ee):12.2f} {int(np.nansum(ee > 20)):8d} | {np.nanmean(ee[ph]):12.2f} {np.nanmean(ee[~ph]):12.2f}")


if __name__ == "__main__":
    main()
