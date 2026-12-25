#!/usr/bin/env python3
"""
Heart rate from a phone video of a fingertip on the back camera with the flash on - a CONTACT REFERENCE for the live
webcam heart rate (not a clinical ground truth: nobody has checked this phone against an ECG or an oximeter).

    ./venv/Scripts/python.exe tools/finger_hr.py <phone video> [--out <folder>]
    ./venv/Scripts/python.exe tools/finger_hr.py <phone video> --run "poc/patients/<name>/<time>_live" [--phone-start HH:MM:SS]
    ./venv/Scripts/python.exe tools/finger_hr.py --self-test

How to record: flash on, fingertip resting (not pressing) over lens AND flash, hand on the table, do not move until the
90 s scan is over. Send the original file: chat apps re-encode the video and change its creation time.

How a second earns "good" (12 s window centred on it; every rule must hold, otherwise no number is given):
  finger on     red dominates the whole picture and its brightness pattern stands still for the full 12 s
  two counts    the spectrum peak and the beat-to-beat intervals agree within 4 BPM (5% above 80), and so does the
                repeat time of the wave (autocorrelation), which is what tells one beat with two bumps from two beats
  clear rhythm  the wave repeats itself, most of the power sits on the beat, beats are evenly spaced
  neighbours    the seconds around it say the same, for at least 5 s in a row
The recording is "usable" only with 10 or more good seconds (about 21 s of still finger) that are at least a quarter of
what was measurable. A wrong number that looks sure is worse than "not usable".

Output, default <video name>_pulse next to the video: finger_hr.csv (second, bpm, good, quality) and finger_hr.png.
"""
import argparse
import csv
import json
import re
import struct
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, periodogram, sosfiltfilt

ROOT = Path(__file__).resolve().parent.parent

FS = 30.0
WIN = 12                                               # seconds per heart-rate window
HALF = int(WIN * FS / 2)
LO, HI = 42.0, 180.0                                   # BPM
GRID = 10                                              # the picture is averaged into GRID x GRID blocks
MIN_REPEAT, MIN_CLARITY, MIN_EVEN = 0.60, 0.60, 0.75   # rhythm limits, set on the synthetic signals of --self-test
MIN_GOOD, MIN_RUN, MIN_SHARE = 10, 5, 0.25             # good seconds in total / in a row / of all measurable seconds
MAX_JUMPS = 6                                          # brightness jumps repaired per window before it is given up
NAMES = ("red", "green", "blue")


# ---- reading -------------------------------------------------------------------------------------------------------
def read_video(path):
    """-> t (s), blocks (frames, GRID, GRID, RGB), note about the timestamps."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open the video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or FS
    t, blocks = [], []
    while cap.grab():
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        ok, f = cap.retrieve()
        if not ok:
            break
        k = max(1, min(f.shape[:2]) // 135)            # 1080p -> every 8th pixel: plenty for an average
        s = f[::k, ::k, ::-1].astype(np.float32)
        h, w = (s.shape[0] // GRID) * GRID, (s.shape[1] // GRID) * GRID
        blocks.append(s[:h, :w].reshape(GRID, h // GRID, GRID, w // GRID, 3).mean((1, 3)))
        t.append(ms / 1000.0)
    cap.release()
    if len(t) < 2:
        raise SystemExit(f"No frames could be read from {path}")
    t, note = np.array(t), "frame times from the video"
    if np.any(np.diff(t) <= 0):
        t, note = np.arange(len(t)) / fps, f"frame times missing in the video, {fps:.2f} fps assumed"
    return t - t[0], np.array(blocks), note


def to_grid(t, blocks):
    """Phones film at an uneven rate: put the blocks on an even 30 Hz grid. Also marks grid points inside a gap."""
    n_avg = int(round(1.0 / (FS * np.median(np.diff(t)))))
    if n_avg > 1:                                      # 60 / 120 fps: average first instead of skipping frames
        n = len(t) // n_avg * n_avg
        t, blocks = t[:n].reshape(-1, n_avg).mean(1), blocks[:n].reshape(-1, n_avg, *blocks.shape[1:]).mean(1)
    g = np.arange(t[0], t[-1], 1.0 / FS)
    i = np.clip(np.searchsorted(t, g, side="right") - 1, 0, len(t) - 2)
    a = ((g - t[i]) / (t[i + 1] - t[i]))[:, None, None, None]
    return g, blocks[i] * (1 - a) + blocks[i + 1] * a, (t[i + 1] - t[i]) > 0.25


# ---- which frames show a still finger --------------------------------------------------------------------------------
def spread(mask, before, after):
    """Also mark `before` s ahead of and `after` s behind every marked frame."""
    k = np.ones(int(FS * before) + int(FS * after) + 1)
    full = np.convolve(mask.astype(float), k)
    return full[int(FS * before):int(FS * before) + len(mask)] > 0.5


def finger_state(b, gap):
    """-> covered, still (per frame). The pulse makes all blocks brighter and darker together; a moving finger changes
    the PATTERN of the blocks, and so does nothing else, so automatic exposure is not mistaken for movement."""
    r, other = b[..., 0], b[..., 1:].max(-1)
    covered = (((r > 25) & (r > 1.3 * other)).mean((1, 2)) >= 0.95) & ~gap
    level = r.mean((1, 2)) + 1e-6
    pat = r / level[:, None, None]
    k = int(FS / 4)
    n = len(r)
    i0, i1 = np.clip(np.arange(n) - k, 0, n - 1), np.clip(np.arange(n) + k, 0, n - 1)
    change = np.abs(pat[i1] - pat[i0]).mean((1, 2))
    usual = np.median(change[covered]) if covered.any() else 0.0
    moving = (change > np.clip(4 * usual, 0.012, 0.04)) | (np.abs(np.log(level[i1] / level[i0])) > 0.25)
    return covered, covered & ~spread(~covered, 0.5, 1.5) & ~spread(moving, 0.5, 0.5)


# ---- cleaning ----------------------------------------------------------------------------------------------------------
_SOS = butter(2, [0.6, 6.0], "bandpass", fs=FS, output="sos")


def clean(level, still):
    """Brightness of one colour -> pulse wave (blood darkens the picture, so the sign is flipped), NaN where the finger
    is not still. Exposure steps are far steeper than any heartbeat: those frames are taken out of the slope before the
    wave is put together again. Slow drift goes with the band-pass."""
    x, jump = np.full(len(level), np.nan), np.zeros(len(level), bool)
    for a, e in segments(still):
        if e - a < WIN * FS:
            continue
        d = np.diff(-np.log(np.maximum(level[a:e], 0.5)), prepend=0.0)
        d[0] = 0.0
        lim = np.empty(len(d))
        w = int(4 * FS)
        for s in range(0, len(d), w):                  # the steep tenth of a normal beat sets the scale, per 4 s
            lo = max(0, min(s, len(d) - w))
            lim[s:s + w] = 3.5 * np.percentile(np.abs(d[lo:lo + w]), 90)
        jump[a:e] = np.abs(d) > lim
        x[a:e] = sosfiltfilt(_SOS, np.cumsum(np.where(jump[a:e], 0.0, d)))
    return x, jump


def segments(mask):
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, int), 0]))
    return list(zip(e[::2], e[1::2]))


# ---- heart rate of one window --------------------------------------------------------------------------------------------
def refine(y, i):
    """Peak position between samples (parabola through three points)."""
    if 0 < i < len(y) - 1:
        a, b, c = y[i - 1], y[i], y[i + 1]
        den = a - 2 * b + c
        if den < 0:
            return i + 0.5 * (a - c) / den
    return float(i)


def by_spectrum(x):
    """Tallest peak, or the one at half its rate if there is a real one there (a double bump can make the second
    harmonic the taller of the two). -> BPM, share of the power that sits on the beat and its harmonics."""
    f, p = periodogram(x * np.hanning(len(x)), FS, nfft=8192)
    band = (f >= LO / 60) & (f <= HI / 60)
    pk = [i for i in find_peaks(p)[0] if band[i]]
    if not pk:
        return np.nan, 0.0
    top = max(pk, key=lambda i: p[i])
    half = [i for i in pk if abs(f[i] - f[top] / 2) < 0.06 and p[i] > 0.10 * p[top]]
    top = max(half, key=lambda i: p[i]) if half else top
    f0 = refine(p, top) * (f[1] - f[0])
    on_beat = np.zeros(len(f), bool)
    for h in (1, 2, 3):
        on_beat |= np.abs(f - h * f0) < 0.17           # width of the peak a 12 s window can resolve
    total = (f > 0.5) & (f < 6.0)
    return 60 * f0, float(p[on_beat & total].sum() / (p[total].sum() + 1e-12))


def by_repeat(x):
    """Shortest delay at which the wave looks like itself. -> BPM, how alike (0-1). Half a beat never looks as alike as a
    whole one, two beats look no better than one."""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    r = np.fft.irfft(f * np.conj(f))[:n]
    r = r / (r[0] + 1e-12) * n / (n - np.arange(n))
    lo, hi = int(FS * 60 / (HI + 8)), int(np.ceil(FS * 60 / (LO - 3)))
    pk = [i for i in find_peaks(r[:hi + 2])[0] if i >= lo]
    if not pk:
        return np.nan, 0.0
    best = max(r[i] for i in pk)
    if best <= 0:                                      # noise: the wave never looks like itself
        return np.nan, 0.0
    i = next(i for i in pk if r[i] >= 0.85 * best)
    return 60 * FS / refine(r, i), float(max(0.0, r[i]))


def find_beats(x, bpm):
    """Beats = tops of the wave after keeping only what changes about as fast as a beat (0.5 to 1.6 x the rate at which
    the wave repeats). That removes the second bump, however tall it is; `bpm` only sets the filter, not the count."""
    f = bpm / 60
    y = sosfiltfilt(butter(2, [0.5 * f, min(1.6 * f, 0.45 * FS)], "bandpass", fs=FS, output="sos"), x)
    pk, _ = find_peaks(y, prominence=0.5 * np.std(y))
    return np.array([refine(y, i) for i in pk])


def by_beats(x, bpm):
    """-> BPM from the usual beat-to-beat time, share of the window filled by beats of about that length."""
    if not np.isfinite(bpm):
        return np.nan, 0.0
    ibi = np.diff(find_beats(x, bpm))
    if len(ibi) < 5:
        return np.nan, 0.0
    even = ibi[np.abs(ibi - np.median(ibi)) <= 0.2 * np.median(ibi)]
    if not len(even):
        return np.nan, 0.0
    return 60 * FS / even.mean(), float(min(1.0, even.sum() / (len(x) - np.median(ibi))))


def rate_window(x, jumps):
    """-> (bpm, quality 0-1, why not). bpm is given even when the window fails, for the picture and the csv."""
    s, clarity = by_spectrum(x)
    r, repeat = by_repeat(x)
    b, even = by_beats(x, r)
    bpm = float(np.nanmean([s, b])) if np.isfinite([s, b]).any() else np.nan
    q = float(min(clarity, even, repeat))
    if not np.isfinite([s, b, r]).all() or repeat < MIN_REPEAT or clarity < MIN_CLARITY:
        return bpm, q, "no clear rhythm"
    if even < MIN_EVEN:
        return bpm, q, "beats not evenly spaced"
    if max(abs(s - b), abs(s - r)) > max(4.0, 0.05 * s):
        return bpm, q, "the two ways of counting disagree"
    if jumps > MAX_JUMPS:
        return bpm, q, "too many brightness jumps"
    if not LO <= bpm <= HI:
        return bpm, q, "outside 42-180 BPM"
    return bpm, q, ""


# ---- whole recording ------------------------------------------------------------------------------------------------------
def analyse(t, blocks):
    g, b, gap = to_grid(t, blocks)
    covered, still = finger_state(b, gap)
    level = b.mean((1, 2))
    n_sec = int(len(g) / FS)
    per = {}
    for c, name in enumerate(NAMES):
        if not covered.any() or np.median(level[covered, c]) < 1.0:
            continue                                   # black: nothing to measure
        x, jump = clean(level[:, c], still)
        rows = []
        for s in range(n_sec + 1):
            i = int(s * FS)
            if i - HALF < 0 or i + HALF > len(x):
                rows.append((np.nan, 0.0, "too close to the start or end"))
            elif np.isnan(x[i - HALF:i + HALF]).any():
                rows.append((np.nan, 0.0, "finger moving or just placed" if covered[i - HALF:i + HALF].all() else "finger not covering the lens"))
            else:
                n_jump = len(segments(jump[i - HALF:i + HALF]))
                rows.append(rate_window(x[i - HALF:i + HALF], n_jump))
        per[name] = dict(x=x, bpm=np.array([r[0] for r in rows]), q=np.array([r[1] for r in rows]), why=[r[2] for r in rows])
    res = dict(seconds=np.arange(n_sec + 1), duration=float(t[-1]), covered_s=float(covered.sum() / FS),
               still_s=float(still.sum() / FS), level=np.median(level[covered] if covered.any() else level, 0), g=g)
    if not per:
        return dict(res, channel=None, x=np.full(len(g), np.nan), bpm=np.full(n_sec + 1, np.nan), q=np.zeros(n_sec + 1),
                    good=np.zeros(n_sec + 1, bool), why=["finger not covering the lens"] * (n_sec + 1), **verdict_none("the finger never covered the lens"))
    # The colour is picked by signal quality, once for the whole recording (green can be almost black, red burnt out).
    ch = max(per, key=lambda k: (sum(q for q, w in zip(per[k]["q"], per[k]["why"]) if not w), per[k]["q"].sum()))
    p = per[ch]
    bpm, q, why = p["bpm"], p["q"], list(p["why"])
    measurable = q > 0
    for o in per.values():                             # another colour that is just as clear must not say something else
        for s in range(n_sec + 1):
            if not why[s] and not o["why"][s] and abs(o["bpm"][s] - bpm[s]) > 6:
                why[s] = "the colours disagree"
    passed = np.array([not w for w in why])
    for s in np.flatnonzero(passed):
        near = [k for k in range(max(0, s - 4), min(n_sec, s + 4) + 1) if measurable[k] and k != s]
        same = [k for k in near if passed[k] and abs(bpm[k] - bpm[s]) <= 6]
        if not near or len(same) < 0.5 * len(near):
            why[s] = "the seconds around it say something else"
    good = np.array([not w for w in why])
    for a, e in segments(good):
        if e - a < MIN_RUN:
            good[a:e] = False
            for s in range(a, e):
                why[s] = f"steady for less than {MIN_RUN} s"
    res.update(channel=ch, x=p["x"], bpm=bpm, q=q, why=why, good=good)
    return dict(res, **verdict(res, measurable))


def verdict_none(reason):
    return dict(usable=False, reason=reason, median=np.nan)


def verdict(r, measurable):
    n, m = int(r["good"].sum()), int(measurable.sum())
    runs = [np.median(r["bpm"][a:e]) for a, e in segments(r["good"])]
    if m == 0:
        return verdict_none(f"the finger was never still for {WIN} s in a row")
    if n < MIN_GOOD:
        return verdict_none(f"only {n} good seconds, at least {MIN_GOOD} are needed")
    if n < MIN_SHARE * m:
        return verdict_none(f"only {n} of {m} measurable seconds are good, so the good ones may be chance")
    if max(runs) > 1.3 * min(runs):
        return verdict_none(f"separate parts disagree ({min(runs):.0f} and {max(runs):.0f} BPM)")
    return dict(usable=True, reason="", median=float(np.median(r["bpm"][r["good"]])))


def report(r):
    n = int(r["good"].sum())
    print(f"Recording: {r['duration']:.1f} s, finger on the lens {r['covered_s']:.0f} s, still {r['still_s']:.0f} s."
          f" Brightness red {r['level'][0]:.0f}, green {r['level'][1]:.0f}, blue {r['level'][2]:.0f}; used: {r['channel'] or 'none'}.")
    print("USABLE as a contact reference." if r["usable"] else f"NOT USABLE: {r['reason']}.")
    if n:
        parts = [f"{a}-{e - 1} s (signal {a - WIN // 2}-{e - 1 + WIN // 2} s)" for a, e in segments(r["good"])]
        print(f"Good seconds: {n} -> " + ", ".join(parts))
    if r["usable"]:
        b = r["bpm"][r["good"]]
        print(f"Heart rate from the finger: {r['median']:.0f} BPM (median), range {b.min():.0f}-{b.max():.0f} over the good seconds.")
    elif n:
        print("No heart rate is given: too little of this recording can be trusted.")
    bad = {}
    for w in r["why"]:
        if w:
            bad[w] = bad.get(w, 0) + 1
    if bad:
        print("Seconds left out: " + ", ".join(f"{k} {v}" for k, v in sorted(bad.items(), key=lambda kv: -kv[1])) + ".")


# ---- files -------------------------------------------------------------------------------------------------------------------
def save(r, out, title, app=None):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "finger_hr.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["second", "bpm", "good", "quality"])
        for s, b, g, q in zip(r["seconds"], r["bpm"], r["good"], r["q"]):
            w.writerow([s, "" if np.isnan(b) else f"{b:.1f}", int(g), f"{q:.2f}"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid, blue, orange, violet = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230", "#6a4ce2"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft, "ytick.color": soft,
                         "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})
    rows = min(6, max(1, int(np.ceil(r["duration"] / 30.0 - 0.05))))
    fig, axs = plt.subplots(rows + 1, 1, figsize=(14, 1.7 * rows + 3.8), height_ratios=[1] * rows + [2.1], layout="constrained")
    g, x = r["g"], r["x"]
    trusted = np.zeros(len(g), bool)
    for a, e in segments(r["good"]):
        trusted[max(0, int(a * FS) - HALF):int((e - 1) * FS) + HALF] = True
    rate = np.nanmedian(r["bpm"][r["good"]]) if r["good"].any() else np.nan       # no beats are drawn on a recording without a rate
    beats = np.concatenate([a + find_beats(x[a:e], rate) for a, e in segments(~np.isnan(x)) if np.isfinite(rate)] or [np.array([])]).astype(int)
    beats = beats[trusted[beats]] if len(beats) else beats
    scale = np.nanpercentile(np.abs(x[trusted] if trusted.any() else x), 99) if np.isfinite(x).any() else 1.0
    y = x / (scale + 1e-12)
    for j, ax in enumerate(axs[:-1]):
        ax.plot(g, np.where(trusted, np.nan, y), color="#c2c2c2", lw=1, label="not trusted")
        ax.plot(g, np.where(trusted, y, np.nan), color=blue, lw=1.4, label="pulse wave, trusted")
        ax.plot(g[beats], y[beats], "o", color=orange, ms=5, mec="white", mew=0.8, label="beat")
        ax.set(xlim=(30 * j, 30 * (j + 1)), ylim=(-1.6, 1.6), yticks=[])
        ax.spines["left"].set_visible(False)
    head = f"{r['median']:.0f} BPM from the finger" if r["usable"] else "Not usable: " + r["reason"]
    axs[0].set_title(f"{title}\n{head}", fontsize=12)
    axs[0].legend(loc="upper right", ncols=3, frameon=False, fontsize=9, bbox_to_anchor=(1, 1.35))
    ax = axs[-1]
    ok = r["good"]
    ax.plot(r["seconds"][~ok], r["bpm"][~ok], "x", color="#9c9c9c", ms=5, label="rejected")
    ax.plot(r["seconds"], np.where(ok, r["bpm"], np.nan), "-o", color=blue, lw=2, ms=5, label="finger, good")
    if app is not None:
        ax.plot(app[0], app[1], color=violet, lw=2, label="webcam app, same moments")
    ax.set(xlim=(0, max(30.0, r["duration"])), ylim=(40, 180 if np.nanmax(np.r_[r["bpm"], 0]) > 125 else 130), xlabel="seconds in the phone video", ylabel="BPM")
    ax.grid(axis="y", color=grid)
    ax.set_axisbelow(True)
    ax.set_title("Heart rate per second", fontsize=11)
    ax.legend(loc="upper right", ncols=3, frameon=False, fontsize=9, bbox_to_anchor=(1, 1.16))
    fig.savefig(out / "finger_hr.png", dpi=110)
    plt.close(fig)
    print(f"Saved: {out / 'finger_hr.csv'} and finger_hr.png")


# ---- comparison with a live run of the app -----------------------------------------------------------------------------------
def file_time(path):
    """Creation time inside an mp4 / mov (box 'mvhd', UTC, seconds since 1904) -> (local datetime or None, is it a phone
    that writes the START). Android writes it when the recording is closed, iPhones ('qt  ') when it begins."""
    with open(path, "rb") as f:
        size, pos, brand = Path(path).stat().st_size, 0, b""
        while pos + 8 <= size:                         # walk the top-level boxes; moov can be at either end
            f.seek(pos)
            n, kind = struct.unpack(">I4s", f.read(8))
            head = 8
            if n == 1:
                n, head = struct.unpack(">Q", f.read(8))[0], 16
            n = n or size - pos
            if kind == b"ftyp":
                brand = f.read(4)
            if kind == b"moov":
                box = f.read(min(n - head, 4096))
                i = box.find(b"mvhd")
                if i < 0 or len(box) < i + 16:
                    return None, False
                sec = struct.unpack(">Q", box[i + 8:i + 16])[0] if box[i + 4] else struct.unpack(">I", box[i + 8:i + 12])[0]
                when = datetime(1904, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=min(sec, 2 ** 33))
                return (when.astimezone().replace(tzinfo=None) if when.year >= 2010 else None), brand == b"qt  "
            if n < 8:
                break
            pos += n
    return None, False


def phone_start(path, given, duration, run_start):
    """-> (datetime or None, where it came from)."""
    if given:
        h, m, s = (given.split(":") + ["0", "0"])[:3]
        return run_start.replace(hour=int(h), minute=int(m), second=0) + timedelta(seconds=float(s)), "--phone-start"
    named = None
    m = re.search(r"(20\d{6})[_-]?(\d{6})", Path(path).stem)
    if m:
        try:
            named = datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S")
        except ValueError:
            pass
    made, at_start = file_time(path)
    if made:
        src = "the creation time in the video" + ("" if at_start else ", which Android phones write at the END, minus its length")
        start = made if at_start else made - timedelta(seconds=duration)
        if named and abs((start - named).total_seconds()) > 5:
            src += f" (WARNING: the file name says {named:%H:%M:%S})"
        return start, src
    return (named, "the time in the file name") if named else (None, "")


def replay(run):
    """The app's own engine and ensemble on the saved colours of the run -> (duration, final, CHROM final, times, picks)."""
    sys.path.insert(0, str(ROOT))
    from core.hr_ensemble import HREnsembleSession, load_models
    from core.rppg import AdvancedRPPG
    models = load_models()
    if models is None:
        raise SystemExit("The app's heart-rate models could not be loaded, so there is nothing to compare with.")
    z = np.load(run / "live_trace.npz", allow_pickle=False)
    t, rgb, motion = z["t"] - z["t"][0], z["rgb"], z["motion"]
    ok = np.isfinite(rgb).all(1) & np.r_[True, np.diff(t) > 0]
    t, rgb, motion = t[ok], rgb[ok], motion[ok]
    g = np.arange(0.0, t[-1], 1 / 30)
    i = np.clip(np.searchsorted(t, g, side="right") - 1, 0, len(t) - 2)
    g = g[(t[i + 1] - t[i]) <= 0.5]                    # like the app: a stall or a lost face is not filled in
    rgb, motion = np.stack([np.interp(g, t, rgb[:, k]) for k in range(3)], 1), np.interp(g, t, motion)
    eng = AdvancedRPPG(fps=30, window_size=300)
    eng.capture_spectra = True
    ses = HREnsembleSession(models, 30, 300, threaded=False)
    when = {"sel": [], "trk": []}
    for k in range(len(g)):
        eng.add_frame(tuple(rgb[k]), motion_delta=float(motion[k]))
        ses.feed(tuple(rgb[k]), float(motion[k]), eng.process_ppg_signal())
        for name, hist in (("sel", ses.sel_hist), ("trk", ses.trk_hist)):
            when[name] += [g[k]] * (len(hist) - len(when[name]))
    if ses.error:
        raise SystemExit(f"The app's ensemble failed on this run: {ses.error}")
    # A pick describes the 10 s BEFORE it, so it belongs to the moment 5 s earlier; same 12 s smoothing as the finger.
    sec = np.arange(0, int(g[-1]) + 1)
    picks = np.full(len(sec), np.nan)
    for s in sec:
        m = [np.median(v) for v in (np.array(h)[np.abs(np.array(when[n]) - 5 - s) <= WIN / 2] for n, h in (("sel", ses.sel_hist), ("trk", ses.trk_hist)) if h) if len(v)]
        picks[s] = np.mean(m) if len(m) == 2 else np.nan
    est = ses.estimate()
    return dict(duration=float(t[-1]), bpm=est["bpm"], selector=est["selector"], tracker=est["tracker"],
                chrom=eng.get_final_summary().get("final_bpm"), sec=sec, picks=picks)


def compare(r, video, run, given):
    """Prints the comparison; returns the app's picks on the phone's clock (for the picture) when the two overlap."""
    run = Path(run)
    m = re.match(r"(\d{8}_\d{6})", run.resolve().name)
    if not m or not (run / "live_trace.npz").exists():
        raise SystemExit(f"Not a live run folder (<YYYYMMDD_HHMMSS>_live with live_trace.npz): {run}")
    t_run = datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
    print(f"\nComparison with the live run of {t_run:%Y-%m-%d %H:%M:%S} (replaying the app's own method, this takes a while)")
    app = replay(run)
    fmt = lambda v: "none" if v is None else f"{v:.0f}"
    print(f"App, final number: {fmt(app['bpm'])} BPM (selector {fmt(app['selector'])}, tracker {fmt(app['tracker'])}). CHROM only: {fmt(app['chrom'])} BPM.")
    if (run / "result.json").exists():
        saved = json.loads((run / "result.json").read_text(encoding="utf-8")).get("ensemble")
        if saved is not None and app["bpm"] is not None and abs(saved - app["bpm"]) > 1:
            print(f"  (the saved report of that run says {saved:.0f}: it was made at the webcam's own frame rate, not at 30 per second)")
    t_phone, src = phone_start(video, given, r["duration"], t_run)
    overlap, off, inside = 0.0, 0.0, np.zeros(len(r["good"]), bool)
    if t_phone is None:
        print("Phone start: unknown (no --phone-start, no creation time, no time in the file name), so no second-by-second comparison.")
    else:
        off = (t_phone - t_run).total_seconds()        # phone second s happened at run second s + off
        overlap = min(app["duration"], off + r["duration"]) - max(0.0, off)
        inside = (r["seconds"] + off >= 0) & (r["seconds"] + off <= app["duration"])
        print(f"Phone start: {t_phone:%Y-%m-%d %H:%M:%S}, from {src}. Both clocks may be some seconds off.")
        if overlap <= 0:
            print(f"WARNING: the two recordings do NOT overlap ({abs(off) / 3600:.1f} hours apart). The numbers below are from"
                  " different moments and say nothing about how right the app is.")
        else:
            print(f"The phone started {abs(off):.0f} s {'after' if off >= 0 else 'before'} the scan; {overlap:.0f} s overlap.")
    if not r["usable"]:
        print("The finger recording is not usable, so the app is not compared with it.")
        return None
    same = r["good"] & inside
    use = same if same.any() else r["good"]
    ref = float(np.median(r["bpm"][use]))
    print(f"Finger, median over {'the same period' if same.any() else 'its own good seconds'}: {ref:.0f} BPM ({int(use.sum())} good seconds).")
    for name, v in (("App", app["bpm"]), ("CHROM only", app["chrom"])):
        if v is not None:
            print(f"{name} minus finger: {v - ref:+.0f} BPM (medians; does not depend on the clocks)")
    if overlap <= 0:
        return None
    on_app = np.interp(r["seconds"] + off, app["sec"], app["picks"], left=np.nan, right=np.nan)
    d = (on_app - r["bpm"])[same & np.isfinite(on_app)]
    if len(d):
        print(f"Second by second ({len(d)} s, depends on the clocks): the app is off by {np.abs(d).mean():.1f} BPM on average,"
              f" within 5 BPM for {100 * np.mean(np.abs(d) <= 5):.0f}% of them.")
    return r["seconds"], on_app


# ---- synthetic checks ----------------------------------------------------------------------------------------------------------
def synth(rng, dur=60, rate=72.0, amp=0.012, bump=0.35, noise=0.0008, level=(84, 4, 4), strength=(1.0, 1.6, 1.2)):
    """A made-up finger video as blocks -> t, blocks, the true rate at each time. `rate` is a number or (from, to)."""
    t = np.cumsum(np.where(rng.random(int(dur * 30)) < 0.02, 2 / 30, 1 / 30) + rng.normal(0, 0.001, int(dur * 30)))
    t = t[t < dur] - t[0]
    a, e = rate if isinstance(rate, tuple) else (rate, rate)
    hr = (a + (e - a) * t / dur) * (1 + 0.025 * np.sin(2 * np.pi * 0.23 * t + rng.random() * 6))   # breathing sways it
    ph = np.cumsum(hr / 60 * np.gradient(t)) % 1.0
    wave = np.exp(-((ph - 0.22) / 0.10) ** 2) + bump * np.exp(-((ph - 0.62) / 0.11) ** 2)
    drift = 0.03 * np.sin(2 * np.pi * t / 41 + rng.random() * 6) + np.cumsum(rng.normal(0, 0.0006, len(t)))
    pat = 1 + 0.25 * np.linspace(-1, 1, GRID)[None, :] * np.linspace(-1, 1, GRID)[:, None]
    lum = np.stack([np.exp(-amp * k * wave + drift + rng.normal(0, noise, len(t))) for k in strength], 1)
    b = lum[:, None, None, :] * pat[None, :, :, None] * np.array(level, float)
    b += rng.normal(0, 0.02, b.shape)                  # rounding and compression left in an average of ~300 pixels
    return t, np.clip(b, 0, 255), hr


def noise_video(rng, kind, dur=60):
    t, b, _ = synth(rng, dur, amp=0.0)
    n = len(t)
    if kind == "white":
        y = rng.normal(0, 0.01, n)
    elif kind == "wander":
        y = np.cumsum(rng.normal(0, 0.003, n))
    else:                                              # the hard one: noise squeezed into the heart-rate band
        y = sosfiltfilt(butter(2, [0.8, 2.2], "bandpass", fs=30, output="sos"), rng.normal(0, 0.03, n))
    return t, b * np.exp(y)[:, None, None, None], None


def self_test(n_noise=20):
    ok_all = True

    def line(name, ok, text):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name:34s} {text}")

    def known(name, t, b, hr, skip=None, need=20):
        r = analyse(t, b)
        sec = r["seconds"][r["good"]]
        truth = np.array([hr[np.abs(t - s) <= WIN / 2].mean() for s in sec])
        err = np.abs(r["bpm"][r["good"]] - truth) if len(sec) else np.array([np.inf])
        ok = r["usable"] and err.max() <= 2.0 and len(sec) >= need
        if skip:                                       # no good second may use the time the finger was away
            ok &= not any(skip[0] - WIN / 2 < s < skip[1] + WIN / 2 for s in sec)
        line(name, ok, f"{len(sec)} good s, median {np.median(r['bpm'][r['good']]) if len(sec) else float('nan'):.1f} (true"
                       f" {truth.mean() if len(sec) else float('nan'):.1f}), worst second off by {err.max():.1f}, used {r['channel']}"
                       + ("" if r["usable"] else f"; not usable: {r['reason']}"))

    rng = np.random.default_rng(1)
    for bpm in (50, 72, 110, 160):
        known(f"steady {bpm}", *synth(rng, rate=float(bpm)))
    known("falls from 95 to 75", *synth(rng, rate=(95.0, 75.0)))
    for bpm in (55, 80):
        known(f"double bump, {bpm}", *synth(rng, rate=float(bpm), bump=0.75))
    t, b, hr = synth(rng, rate=78.0)
    for at in (9, 17, 24, 33, 41, 50):                 # the phone changes its exposure, all colours together
        b[t >= at] *= rng.choice([0.88, 0.94, 1.06, 1.12])
    known("exposure steps, 78", t, b, hr)
    known("weak pulse (0.4%), 66", *synth(rng, rate=66.0, amp=0.004))
    known("red burnt out, green good, 84", *burnt(*synth(rng, rate=84.0, level=(300, 90, 40))))
    t, b, hr = synth(rng, rate=70.0)
    off = (t > 26) & (t < 34)
    b[off] = 120 + rng.normal(0, 5, b[off].shape)
    known("finger lifted 26-34 s, 70", t, b, hr, skip=(26, 34))
    t, b, _ = synth(rng, rate=70.0)
    tilt = np.linspace(-1, 1, GRID)[None, None, :, None]
    b *= 1 + 0.12 * tilt * np.interp(t, np.arange(0, 61, 0.7), rng.normal(0, 1, 88))[:, None, None, None]
    r = analyse(t, b)
    line("finger moving all the time", not r["usable"], "not usable: " + r["reason"] if r["reason"] else f"said {r['median']:.0f}")
    r = analyse(*noise_video(rng, "white", 15)[:2])
    line("15 s of noise", not r["usable"], "not usable: " + r["reason"] if r["reason"] else f"said {r['median']:.0f}")
    for kind in ("white", "wander", "heart-band"):
        res = [analyse(*noise_video(np.random.default_rng(100 + k), kind)[:2]) for k in range(n_noise)]
        said = sum(q["usable"] for q in res)
        line(f"{kind} noise, {n_noise} x 60 s", said == 0, f"{said} called usable, {sum(int(q['good'].sum()) for q in res)} good seconds"
                                                           f" in {sum(int((q['q'] > 0).sum()) for q in res)} measured")
    print("Self-test passed." if ok_all else "Self-test FAILED.")
    return 0 if ok_all else 1


def burnt(t, b, hr):
    return t, np.minimum(b, 254.0 + 0 * b), hr


def main():
    ap = argparse.ArgumentParser(description="Heart rate from a phone video of a fingertip (contact reference).")
    ap.add_argument("video", nargs="?", help="phone video: fingertip on the back camera, flash on")
    ap.add_argument("--run", help="live run folder of the app, recorded at the same time")
    ap.add_argument("--phone-start", help="HH:MM:SS when the phone recording began (otherwise taken from the file)")
    ap.add_argument("--out", help="output folder (default: <video name>_pulse next to the video)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.video:
        ap.error("give a phone video, or --self-test")
    video = Path(a.video)
    if not video.is_file():
        print(f"No such file: {video}")
        return 2
    print(f"Reading {video.name} ...")
    t, blocks, note = read_video(video)
    r = analyse(t, blocks)
    print(f"{len(t)} frames, {len(t) / t[-1]:.1f} per second ({note}).")
    report(r)
    app = compare(r, video, a.run, a.phone_start) if a.run else None
    save(r, Path(a.out) if a.out else video.with_name(video.stem + "_pulse"), video.name, app)
    return 0


if __name__ == "__main__":
    sys.exit(main())
