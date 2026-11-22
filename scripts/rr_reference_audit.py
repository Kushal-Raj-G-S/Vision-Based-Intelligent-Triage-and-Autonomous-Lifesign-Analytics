#!/usr/bin/env python3
"""
Audit the yardstick before trusting any camera RR result measured against it.

Era 28 judged six camera methods against ONE reference: the production RIV-fusion estimator (pulse AMPLITUDE +
BASELINE modulation) run on the contact pulse sensor shipped with UBFC-rPPG / UBFC-Phys. That estimator was
validated on BIDMC/CapnoBase hospital sensors, never on these consumer sensors — and the UBFC-rPPG finger
pleth is visibly normalised and clipped flat at its troughs, exactly the kind of device processing that destroys
amplitude/baseline modulation. If the reference is wrong, every camera method looks like noise against it.

Independent check: RIFV / respiratory sinus arrhythmia from the SAME contact signal — breath-to-breath rise and
fall of the beat-to-beat interval. Different physical mechanism (beat TIMING, not amplitude), immune to the
device's gain/clipping, and strong in young, healthy, awake, spontaneously-breathing people (these subjects) —
the opposite of BIDMC's ventilated ICU patients, where RIFV measured near-noise and was dropped from the fusion.

    ./venv/Scripts/python.exe scripts/rr_reference_audit.py [--phys-people 25]

Writes dataset/cache/rr_reference_audit.csv: per window, the silver (RIV fusion) RR + confidence and the RIFV RR +
its spectral peak share, so later scripts can build a reference from windows where the two independent
mechanisms AGREE (two different physical routes landing on the same number is hard to do by chance).
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
from scipy import signal as sp
from scipy.interpolate import CubicSpline

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import hr_data as H                                           # noqa: E402
from rr_channel_diag import contact_ppg, silver_windows       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BAND = (0.10, 0.50)          # 6-30 br/min, the production RR search range
WIN_S, STEP_S, GRID_HZ = 60.0, 3.0, 4.0


def beats(ppg, fs):
    """Beat (systolic peak) times in seconds from a contact pulse waveform, via a HR-tuned band-pass."""
    x = sp.detrend(np.asarray(ppg, float))
    sos = sp.butter(3, (0.7, 3.5), btype="band", fs=fs, output="sos")
    y = sp.sosfiltfilt(sos, x)
    f, p = sp.welch(y, fs=fs, nperseg=min(len(y), int(fs * 20)))
    m = (f >= 0.7) & (f <= 3.5)
    hr_hz = f[m][np.argmax(p[m])]
    pk, _ = sp.find_peaks(y, distance=max(1, int(fs * 0.6 / hr_hz)), prominence=0.3 * np.std(y))
    # parabolic sub-sample refinement: beat timing precision is the whole game for RSA
    t = []
    for k in pk:
        if 0 < k < len(y) - 1:
            a, b, c = y[k - 1], y[k], y[k + 1]
            d = (a - c) / (2 * (a - 2 * b + c) + 1e-12)
            t.append((k + float(np.clip(d, -0.5, 0.5))) / fs)
    return np.array(t)


def rifv_rr(bt, t_end, win_s=WIN_S):
    """(rr, peak_share) from beat-interval modulation inside one window, or (None, 0)."""
    b = bt[(bt > t_end - win_s) & (bt <= t_end)]
    if len(b) < 20:
        return None, 0.0
    ibi = np.diff(b)
    tm = b[1:]
    med = np.median(ibi)
    ok = np.abs(ibi - med) < 0.3 * med                          # drop missed/double beats
    if ok.sum() < 15:
        return None, 0.0
    tm, ibi = tm[ok], ibi[ok]
    grid = np.arange(tm[0], tm[-1], 1.0 / GRID_HZ)
    if len(grid) < 64:
        return None, 0.0
    s = CubicSpline(tm, ibi)(grid)
    s = sp.detrend(s)
    s = sp.sosfiltfilt(sp.butter(2, BAND, btype="band", fs=GRID_HZ, output="sos"), s)
    f, p = sp.periodogram(s * np.hanning(len(s)), fs=GRID_HZ, nfft=4096)
    m = (f >= BAND[0]) & (f <= BAND[1])
    k = int(np.argmax(p[m]))
    return float(f[m][k] * 60.0), float(p[m][k] / (p[m].sum() + 1e-12))


def sessions(phys_people):
    allx = H.discover()
    sess = [s for s in allx if s["gt_kind"] == "d2"]
    phys = [s for s in allx if s["gt_kind"] == "phys"]
    people = sorted({s["subject"] for s in phys}, key=H._num)[:phys_people]
    return sess + [s for s in phys if s["subject"] in people]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phys-people", type=int, default=25)
    ap.add_argument("--out", default=str(ROOT / "dataset" / "cache" / "rr_reference_audit.csv"))
    a = ap.parse_args()
    rows = []
    for s in sessions(a.phys_people):
        try:
            ppg, fs = contact_ppg(s)
            sil = silver_windows(ppg, fs)
            bt = beats(ppg, fs)
        except Exception as exc:
            print(s["id"], "FAILED", type(exc).__name__, exc, flush=True)
            continue
        for t_end, rr_s, conf_s in sil:
            if t_end < WIN_S:
                continue
            rr_f, share_f = rifv_rr(bt, t_end)
            rows.append(dict(id=s["id"], dataset=s["dataset"], condition=s["condition"], t=t_end,
                             silver=rr_s or 0.0, silver_conf=conf_s or 0.0,
                             rifv=rr_f or 0.0, rifv_share=share_f, hr=60.0 / np.median(np.diff(bt))))
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    print(f"{len(rows)} windows, {len({r['id'] for r in rows})} sessions")
    for name, sel in (("ALL", rows),
                      ("UBFC-rPPG (finger, clipped)", [r for r in rows if r["dataset"] != "ubfc_phys"]),
                      ("UBFC-Phys (wrist E4)", [r for r in rows if r["dataset"] == "ubfc_phys"]),
                      *[(f"Phys/{c}", [r for r in rows if r["dataset"] == "ubfc_phys" and r["condition"] == c])
                        for c in ("rest", "speech", "arithmetic")]):
        both = [r for r in sel if r["silver"] > 0 and r["silver_conf"] >= 30 and r["rifv"] > 0]
        if len(both) < 10:
            print(f"{name:28s} only {len(both)} windows"); continue
        x = np.array([r["silver"] for r in both]); y = np.array([r["rifv"] for r in both]); e = np.abs(x - y)
        print(f"{name:28s} n={len(both):5d}  silver-vs-RIFV: agree<=2 {100*np.mean(e<=2):4.0f}%  "
              f"MAE {e.mean():5.2f}  corr {np.corrcoef(x, y)[0,1]:+.2f}")
    print("\nwritten", a.out)


if __name__ == "__main__":
    main()
