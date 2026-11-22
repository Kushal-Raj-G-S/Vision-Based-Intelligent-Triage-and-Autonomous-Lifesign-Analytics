#!/usr/bin/env python3
"""
Breathing ground-truth recorder for the live webcam — real labelled respiration data on the exact camera the app uses.

Why this exists: Era 28 showed the UBFC datasets have no trustworthy breathing truth (two independent breathing
estimates from their own contact sensor disagree as much as the camera does). Without truth, no camera RR method
can be judged. This records it ourselves, free, on the target device.

    ./venv/Scripts/python.exe tools/rr_recorder.py --name <person> [--camera 0] [--quick]

Protocol (about 7 minutes; --quick runs a 3-minute version):
  1. natural  90 s  breathe normally; press SPACE every time you START breathing in  -> tap-counted truth
  2. paced     6/10/15/20/25 breaths per minute, 60 s each: follow the circle
                 (circle GROWS = breathe IN, SHRINKS = breathe OUT)               -> known-rate truth
  --showcase: 90 s only - 45 s at 10 then 45 s at 20 breaths per minute (the adult validation recording)
  Sit as you would at the kiosk: head and shoulders in view, normal clothes, normal room light.

Keys:  SPACE = breath tap   N = skip to next part   Q = stop and save what was recorded

Output (dataset/ is git-ignored — this is face video, it must never reach the public repo):
  dataset/rr_live/<name>/<YYYYmmdd_HHMMSS>/
      video.avi    clean frames (MJPG; the guide circle is drawn only on the preview, never recorded)
      frames.csv   frame_index, t_seconds (real capture time, so the true frame rate is known)
      meta.json    segments [{name, kind, rate_bpm, t_start, t_end}], taps [t...], camera info
"""
import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

FULL = [("natural", "tap", None, 90)] + [(f"paced_{r}", "paced", r, 60) for r in (6, 10, 15, 20, 25)]
QUICK = [("natural", "tap", None, 60), ("paced_10", "paced", 10, 40), ("paced_20", "paced", 20, 40)]
# 90-second adult validation: two known rates back to back. Getting one rate right can be luck; following a switch
# from slow to fast cannot.
SHOWCASE = [("paced_10", "paced", 10, 45), ("paced_20", "paced", 20, 45)]
REST_S = 5.0


def open_camera(index):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY     # same as core/camera.py
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def draw_overlay(img, seg, t_in, taps_in_seg, rest_left):
    h, w = img.shape[:2]
    name, kind, rate, dur = seg
    if rest_left > 0:
        msg = f"Next: {name.replace('_', ' ')}  - starting in {rest_left:0.0f}s"
        cv2.putText(img, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2)
        return
    cv2.putText(img, f"{name.replace('_', ' ')}   {max(0, dur - t_in):0.0f}s left", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2)
    if kind == "paced":
        phase = (t_in * rate / 60.0) % 1.0
        size = 0.5 - 0.5 * math.cos(2 * math.pi * phase)              # 0 -> 1 -> 0 over one breath
        r = int(20 + 70 * size)
        word = "IN" if phase < 0.5 else "OUT"
        cv2.circle(img, (w - 110, 120), r, (0, 140, 255), 3)
        cv2.putText(img, word, (w - 140, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 140, 255), 2)
        cv2.putText(img, f"{rate} breaths/min", (w - 230, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)
    else:
        cv2.putText(img, "Breathe normally. SPACE each time you breathe IN", (20, h - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
        cv2.putText(img, f"taps: {taps_in_seg}", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="who is being recorded (folder name only)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--showcase", action="store_true", help="90 s: 45 s at 10 br/min then 45 s at 20 br/min")
    a = ap.parse_args()
    safe = "".join(ch for ch in a.name if ch.isalnum() or ch in "-_") or "anon"
    out = ROOT / "dataset" / "rr_live" / safe / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    cap = open_camera(a.camera)
    ok, frame = cap.read()
    if not ok:
        print("Could not open the camera. Close the VITAL app (it holds the webcam) and try again.")
        return 1
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(out / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w, h))
    plan = SHOWCASE if a.showcase else (QUICK if a.quick else FULL)

    frames_f = open(out / "frames.csv", "w", newline="", encoding="utf-8")
    fw = csv.writer(frames_f); fw.writerow(["frame", "t"])
    segments, taps = [], []
    t0 = time.perf_counter()
    idx = 0
    stopped = False
    print(f"Recording to {out}")
    for seg in plan:
        name, kind, rate, dur = seg
        rest_end = time.perf_counter() + REST_S
        seg_start = None
        seg_taps = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            now = time.perf_counter()
            writer.write(frame)
            fw.writerow([idx, f"{now - t0:.4f}"]); idx += 1
            rest_left = rest_end - now
            if rest_left <= 0 and seg_start is None:
                seg_start = now
            t_in = (now - seg_start) if seg_start is not None else 0.0
            preview = frame.copy()
            draw_overlay(preview, seg, t_in, seg_taps, rest_left if seg_start is None else 0)
            cv2.imshow("VITAL breathing recorder (SPACE tap, N next, Q quit)", preview)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" ") and seg_start is not None and kind == "tap":
                taps.append(round(now - t0, 4)); seg_taps += 1
            if k in (ord("q"), ord("Q")):
                stopped = True
            if seg_start is not None and (t_in >= dur or k in (ord("n"), ord("N")) or stopped):
                segments.append(dict(name=name, kind=kind, rate_bpm=rate,
                                     t_start=round(seg_start - t0, 4), t_end=round(now - t0, 4)))
                break
            if stopped:
                break
        if stopped:
            break

    cap.release(); writer.release(); frames_f.close(); cv2.destroyAllWindows()
    t_all = idx / max(1e-6, (time.perf_counter() - t0))
    if abs(t_all - 30.0) > 1.5:
        # The writer had to be opened before the real rate was known (webcams deliver 10-30 fps, not the nominal 30).
        # Re-write the header with the measured rate so the file plays at real speed when UPLOADED to the app.
        src, dst = out / "video.avi", out / "video_fixed.avi"
        rc = cv2.VideoCapture(str(src))
        rw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"MJPG"), float(round(t_all, 2)), (w, h))
        while True:
            ok2, f2 = rc.read()
            if not ok2:
                break
            rw.write(f2)
        rc.release(); rw.release()
        dst.replace(src)
    meta = dict(name=safe, recorded=datetime.now().isoformat(timespec="seconds"), camera_index=a.camera,
                width=w, height=h, frames=idx, measured_fps=round(t_all, 2), segments=segments, taps=taps,
                protocol="showcase" if a.showcase else ("quick" if a.quick else "full"))
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tap_rates = []
    for s in segments:
        if s["kind"] == "tap":
            tt = np.array([t for t in taps if s["t_start"] <= t <= s["t_end"]])
            if len(tt) >= 3:
                tap_rates.append(60.0 / float(np.median(np.diff(tt))))
    print(f"Saved {idx} frames ({t_all:.1f} fps measured), {len(segments)} parts, {len(taps)} breath taps.")
    if tap_rates:
        print(f"Your natural breathing (from taps): {tap_rates[0]:.1f} breaths/min")
    print(f"Folder: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
