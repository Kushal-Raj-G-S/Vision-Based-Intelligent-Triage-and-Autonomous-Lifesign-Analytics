#!/usr/bin/env python3
"""
Respiration lab evaluation against REAL truth (Era 29).

Scores, window by window, against known breathing:
  * each motion channel of core/rr_motion.py (face / l_shoulder / r_shoulder / chest), sub-pixel phase correlation
  * cam_rifv: respiratory sinus arrhythmia from the CAMERA pulse (beat-interval rise/fall with each breath)
  * fusions of the above (SQI-weighted spectra)
  * prod: what the app SHIPS today (AdvancedRPPG RR through the live 30 Hz resampler, shown only at conf >= 30),
    run through the app's own Camera class so ROI extraction is identical to the live path

Truth sources:
  --live            every session recorded with tools/rr_recorder.py under dataset/rr_live/ (paced = known rate,
                    natural = 60 / median gap between the person's own SPACE taps)
  --inject VIDEO    positive control: a real video with a KNOWN vertical oscillation added below the chin
                    (--inject-rate br/min, --inject-amp pixels). Proves the pipeline can find a breathing-sized motion
                    at all before any real-truth number is trusted — the check Era 28 never had.

    ./venv/Scripts/python.exe scripts/rr_lab_eval.py --live
    ./venv/Scripts/python.exe scripts/rr_lab_eval.py --inject dataset/hr/ubfc_rppg/dataset_2/subject1/vid.avi --inject-rate 27 --inject-amp 1.0
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import signal as sp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core import rr_motion as M                     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WIN_S, STEP_S, SETTLE_S = 30.0, 2.0, 3.0
MOTION = ("face", "l_shoulder", "r_shoulder", "chest")


# ---------------------------------------------------------------- truth -------------------------------------------
def live_sessions():
    for meta in sorted((ROOT / "dataset" / "rr_live").glob("*/*/meta.json")):
        m = json.loads(meta.read_text(encoding="utf-8"))
        d = meta.parent
        t = np.loadtxt(d / "frames.csv", delimiter=",", skiprows=1, usecols=1, ndmin=1)
        segs = []
        for s in m["segments"]:
            if s["kind"] == "paced":
                segs.append(dict(name=s["name"], kind="paced", t0=s["t_start"], t1=s["t_end"],
                                 truth=lambda a, b, r=float(s["rate_bpm"]): r))
            else:
                taps = np.array([x for x in m["taps"] if s["t_start"] <= x <= s["t_end"]])
                def tap_truth(a, b, taps=taps):
                    tt = taps[(taps >= a) & (taps <= b)]
                    return 60.0 / float(np.median(np.diff(tt))) if len(tt) >= 4 else None
                segs.append(dict(name=s["name"], kind="natural", t0=s["t_start"], t1=s["t_end"], truth=tap_truth))
        yield dict(id=f"{m['name']}/{d.name}", video=d / "video.avi", times=t, segments=segs, inject=None)


def inject_session(video, rate, amp):
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    t = np.arange(n) / fps
    return dict(id=f"inject_{Path(video).parent.name}_{rate}bpm_{amp}px", video=Path(video), times=t,
                segments=[dict(name="inject", kind="paced", t0=0.0, t1=float(t[-1]), truth=lambda a, b: float(rate))],
                inject=(float(rate), float(amp)))


# ---------------------------------------------------------------- pass 1: app camera + shipped RR ------------------
def pass_app(sess):
    """Run the app's own Camera on the file: per-frame face box, pooled ROI RGB, and the SHIPPED RR answer."""
    from core.camera import Camera
    from core.rppg import AdvancedRPPG
    from core.live_resampler import UniformResampler
    cam = Camera(source=str(sess["video"]))
    if cam.dummy_mode:
        raise RuntimeError("camera could not open " + str(sess["video"]))
    times = sess["times"]
    eng = AdvancedRPPG(fps=30, window_size=300, algorithm="CHROM")
    rs = UniformResampler(30.0)
    boxes, prod, rgb_t, rgb = [], [], [], []
    i = 0
    while i < len(times):
        fb, roi, _, mot = cam.get_frame(annotate=True)
        if fb is None:
            break
        b = cam.last_face_box
        boxes.append((b[0], b[1], b[0] + b[2], b[1] + b[3]) if b else None)
        if roi is not None:
            for s_rgb, s_mot in rs.push(float(times[i]), roi, mot):
                eng.add_frame(s_rgb, 0.0)
                res = eng.process_ppg_signal()
                rgb.append(s_rgb); rgb_t.append(float(times[i]))
                if res.get("ready", True) and res.get("rr", 0) > 0 and res.get("rr_confidence", 0) >= 30:
                    prod.append((float(times[i]), float(res["rr"])))
        i += 1
    cam.release()
    return boxes, prod, np.array(rgb_t), np.array(rgb, float)


# ---------------------------------------------------------------- camera RSA ---------------------------------------
def cam_beats(t, rgb, fs=30.0):
    """Beat times from a CHROM pulse built on the uniformly-resampled ROI colour (independent of the engine)."""
    if len(rgb) < fs * 20:
        return np.array([])
    x = rgb / (sp.savgol_filter(rgb, int(fs * 1.6) | 1, 1, axis=0) + 1e-9)       # detrend each channel by its own slow level
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    xs, ys = 3 * r - 2 * g, 1.5 * r + g - 1.5 * b
    sos = sp.butter(3, (0.7, 3.0), btype="band", fs=fs, output="sos")
    xs, ys = sp.sosfiltfilt(sos, xs), sp.sosfiltfilt(sos, ys)
    pulse = xs - (np.std(xs) / (np.std(ys) + 1e-9)) * ys
    f, p = sp.welch(pulse, fs=fs, nperseg=int(fs * 20))
    m = (f >= 0.7) & (f <= 3.0)
    hr = f[m][np.argmax(p[m])]
    pulse = sp.sosfiltfilt(sp.butter(2, (max(0.6, 0.65 * hr), 1.6 * hr), btype="band", fs=fs, output="sos"), pulse)
    pk, _ = sp.find_peaks(pulse, distance=int(fs * 0.65 / hr))
    tb = []
    for k in pk:
        if 0 < k < len(pulse) - 1:
            a, b_, c = pulse[k - 1], pulse[k], pulse[k + 1]
            tb.append(t[k] + float(np.clip((a - c) / (2 * (a - 2 * b_ + c) + 1e-12), -0.5, 0.5)) / fs)
    return np.array(tb)


def ibi_series(tb):
    if len(tb) < 10:
        return np.array([]), np.array([])
    ibi = np.diff(tb); tm = tb[1:]
    med = np.median(ibi)
    ok = np.abs(ibi - med) < 0.25 * med
    return tm[ok], ibi[ok]


# ---------------------------------------------------------------- pass 2: motion tracking per segment ---------------
def pass_motion(sess, boxes):
    """One MotionTracker per truth segment, anchored on that segment's median face box (regions stay FIXED within
    a segment — re-placing them every frame would inject box jitter as fake motion)."""
    times = sess["times"]
    cap = cv2.VideoCapture(str(sess["video"]))
    out = {}
    trackers = []
    for sg in sess["segments"]:
        idx = [i for i, t in enumerate(times[:len(boxes)]) if sg["t0"] <= t <= sg["t1"] and boxes[i] is not None]
        if len(idx) < 30:
            continue
        box = np.median(np.array([boxes[i] for i in idx]), axis=0)
        trackers.append((sg, box))
    if not trackers:
        return out
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    live = {sg["name"]: M.MotionTracker(box, W, H) for sg, box in trackers}
    rate_amp = sess["inject"]
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok or i >= len(times):
            break
        t = float(times[i])
        if rate_amp:
            rate, amp = rate_amp
            chin = int(trackers[0][1][3])
            ty = amp * np.sin(2 * np.pi * rate / 60.0 * t)
            sh = cv2.warpAffine(fr, np.float32([[1, 0, 0], [0, 1, ty]]), (W, H), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT)
            fr[chin:] = sh[chin:]
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        for sg, _ in trackers:
            if sg["t0"] <= t <= sg["t1"]:
                live[sg["name"]].update(gray, t)
        i += 1
    cap.release()
    for name, tr in live.items():
        out[name] = tr.series()
    return out


# ---------------------------------------------------------------- scoring ------------------------------------------
def evaluate(sess):
    if sess["inject"] is None:
        boxes, prod, rgb_t, rgb = pass_app(sess)
    else:          # positive control: boxes from the app camera too (prod RR is meaningless on injected motion)
        boxes, prod, rgb_t, rgb = pass_app(sess)
        prod = []
    motion = pass_motion(sess, boxes)
    tb = cam_beats(rgb_t, rgb) if len(rgb) else np.array([])
    ibi_t, ibi = ibi_series(tb)
    rows = []
    for sg in sess["segments"]:
        if sg["name"] not in motion:
            continue
        ser = motion[sg["name"]]
        e = sg["t0"] + SETTLE_S + WIN_S
        while e <= sg["t1"] + 1e-6:
            truth = sg["truth"](e - WIN_S, e)
            if truth is None:
                e += STEP_S; continue
            cands = {}
            for k in MOTION:
                if k in ser:
                    t_, y_, _ = ser[k]
                    f, p = M.window_spectrum(t_, y_, e, WIN_S)
                    cands[k] = (f, p, M.spectral_sqi(p) if p is not None else 0.0)
            if len(ibi):
                f, p = M.window_spectrum(ibi_t, ibi, e, WIN_S, hi=0.5)
                if p is not None:      # put on the common grid (motion grid goes to 0.75 Hz)
                    fg = next((c[0] for c in cands.values() if c[0] is not None), None)
                    if fg is not None:
                        p = np.interp(fg, f, p, right=0.0); p /= p.sum() + 1e-12; f = fg
                cands["cam_rifv"] = (f, p, M.spectral_sqi(p) if p is not None else 0.0)
            r = dict(session=sess["id"], segment=sg["name"], kind=sg["kind"], t=round(e, 2), truth=round(truth, 2))
            for k, (f, p, q) in cands.items():
                r[k] = M.rr_from_spectrum(f, p) if p is not None else None
                r[k + "_sqi"] = round(q, 3)
            for label, keys in (("fuse_motion", MOTION), ("fuse_all", MOTION + ("cam_rifv",)),
                                ("fuse_shoulders", ("l_shoulder", "r_shoulder"))):
                rr, conf, _ = M.fuse({k: cands[k] for k in keys if k in cands})
                r[label], r[label + "_conf"] = rr, round(conf, 3)
            best = max(((k, v) for k, v in cands.items() if v[1] is not None), key=lambda kv: kv[1][2], default=None)
            r["best_sqi"] = M.rr_from_spectrum(best[1][0], best[1][1]) if best else None
            pv = [v for (tt, v) in prod if e - 1.0 <= tt <= e + 1.0]
            r["prod"] = pv[-1] if pv else None
            rows.append(r)
            e += STEP_S
    return rows


METHODS = ("prod",) + MOTION + ("cam_rifv", "fuse_shoulders", "fuse_motion", "fuse_all", "best_sqi")


def report(rows, title):
    print(f"\n=== {title}: {len(rows)} windows, {len({r['session'] for r in rows})} sessions ===")
    print(f"{'method':16s} {'cover':>6s} {'MAE':>6s} {'med':>6s} {'<=2':>5s} {'<=3':>5s}")
    for mth in METHODS:
        v = [(r["truth"], r[mth]) for r in rows if r.get(mth) is not None]
        if not v:
            print(f"{mth:16s} {'0%':>6s}"); continue
        tr, es = np.array(v).T
        e = np.abs(es - tr)
        print(f"{mth:16s} {100*len(v)/len(rows):5.0f}% {e.mean():6.2f} {np.median(e):6.2f} {100*np.mean(e<=2):4.0f}% {100*np.mean(e<=3):4.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--inject")
    ap.add_argument("--inject-rate", type=float, default=27.0)
    ap.add_argument("--inject-amp", type=float, default=1.0)
    ap.add_argument("--out", default=str(ROOT / "dataset" / "cache" / "rr_lab_eval.csv"))
    a = ap.parse_args()
    sessions = list(live_sessions()) if a.live else [inject_session(a.inject, a.inject_rate, a.inject_amp)]
    if not sessions:
        print("No sessions. Record some with tools/rr_recorder.py first."); return 1
    rows = []
    for s in sessions:
        try:
            r = evaluate(s)
        except Exception as exc:
            print(s["id"], "FAILED", type(exc).__name__, exc, flush=True); continue
        print(f"{s['id']}: {len(r)} windows", flush=True)
        rows += r
    if not rows:
        return 1
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("session", "segment", "kind", "t", "truth"), k))
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    report(rows, "ALL")
    for kind in ("paced", "natural"):
        sel = [r for r in rows if r["kind"] == kind]
        if sel and len(sel) != len(rows):
            report(sel, kind)
    print("\nwritten", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
