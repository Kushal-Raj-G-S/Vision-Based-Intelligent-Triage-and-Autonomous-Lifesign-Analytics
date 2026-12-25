#!/usr/bin/env python3
"""
One 6-minute session with one adult on the live webcam. It answers two questions the public datasets cannot:

  HEART      does an HD picture give a stronger pulse?        2 settings, each twice, 35 s, sitting still
  BREATHING  is the live breathing rate right for adults?     10, 15, 20, 30 breaths/min x 40 s, following a circle

    ./venv/Scripts/python.exe tools/adult_session.py --name <person>           record one person, then score them
    ./venv/Scripts/python.exe tools/adult_session.py --report                  table over everyone recorded so far

Everything runs through the app's own Camera, heart-rate ensemble and breathing engine, so a result here is what the app
would do. Heart order is A B B A or B A A B, so that settling down over time favours neither. (Locking the exposure was dropped: this webcam
then gives an almost black picture. MSMF was dropped too: its 30 fps are half copies of the same 15.)
The heart part needs no reference to compare settings: it uses how many of the models' picks agree (research/hr_trust). An
oximeter or a counted pulse, typed in when asked, also gives the error.

Stop any scan in the VITAL app first: only one program can use the webcam.
Keys: Q = stop and keep what is there.   Output: dataset/adult_live/<name>/<time>/ (git-ignored: it holds face video).
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "dataset" / "adult_live"
HD = [(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")), (cv2.CAP_PROP_FRAME_WIDTH, 1280), (cv2.CAP_PROP_FRAME_HEIGHT, 720),
      (cv2.CAP_PROP_FPS, 30)]
HEART = {"app": [], "hd": HD}
LABEL = {"app": "as the app is now", "hd": "HD picture"}
RATES = (10, 15, 20, 30)
HEART_S, BREATH_S, REST_S = 35.0, 40.0, 5.0
WINDOW = "VITAL adult session (Q = stop)"
ORANGE = (30, 110, 240)


# ---- camera -----------------------------------------------------------------------------------------------------------
def open_camera(source, settings=()):
    from core.camera import Camera
    cam = Camera(source=source)
    if cam.dummy_mode:
        raise SystemExit("Could not open the camera. Stop the scan in the VITAL app and close other camera apps, then try again.")
    cam.capture_clean_frame = True
    if isinstance(source, int):
        for prop, val in settings:
            cam.video.set(prop, val)
    return cam


def when(cam):
    """When the frame just used arrived from the webcam (a video file has no such time)."""
    return getattr(cam.video, "stamp", 0) or time.perf_counter()


def show(frame, lines, circle=None):
    if frame is None:
        return False
    k = 640 / frame.shape[1]
    img = cv2.resize(frame, (640, int(frame.shape[0] * k)))
    for i, s in enumerate(lines):
        cv2.putText(img, s, (16, 34 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 5)
        cv2.putText(img, s, (16, 34 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, ORANGE, 2)
    if circle:
        size, word = circle
        cv2.circle(img, (530, 150), int(20 + 70 * size), ORANGE, 4)
        cv2.putText(img, word, (495, 275), cv2.FONT_HERSHEY_SIMPLEX, 1.1, ORANGE, 3)
    cv2.imshow(WINDOW, img)
    return cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"))


# ---- recording ----------------------------------------------------------------------------------------------------------
def record_heart(source, key, step, seconds):
    cam = open_camera(source, HEART[key])
    t, rgb, motion, faces, t0, quit_ = [], [], [], 0, time.perf_counter(), False
    n = 0
    while not quit_ and time.perf_counter() - t0 < seconds + REST_S:
        f, roi, _, m = cam.get_frame(annotate=False)
        now = when(cam) - t0 - REST_S
        if f is None:
            break
        n += 1
        if roi is not None and now >= 0:
            t.append(now); rgb.append(roi); motion.append(m)
        faces += roi is not None
        quit_ = show(cam.last_clean_frame, [f"Heart {step}/4: sit still, do not talk",
                                            f"starting in {-now:.0f}" if now < 0 else f"{max(0, seconds - now):.0f} s left"])
    size = cam.last_clean_frame.shape[1::-1] if cam.last_clean_frame is not None else (0, 0)
    box = cam.last_face_box[2] if cam.last_face_box else 0
    cam.release_video()
    span = max(1e-6, time.perf_counter() - t0)
    return dict(t=np.array(t), rgb=np.array(rgb, float).reshape(-1, 3), motion=np.array(motion, float), fps=n / span,
                size=np.array(size), face_px=float(box), face_share=faces / max(1, n)), quit_


def record_breathing(source, folder, seconds):
    """All rates in one recording, so the engine also has to follow the changes. -> engine log, parts"""
    from core.rr_motion import LiveMotionRR
    cam = open_camera(source)
    eng, writer, parts, quit_, idx = LiveMotionRR(age_years=30), None, [], False, 0
    t0 = time.perf_counter()
    with open(folder / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["frame", "t"])
        for i, rate in enumerate(RATES):
            start = time.perf_counter() - t0 + REST_S
            while not quit_:
                f, _, _, _ = cam.get_frame(annotate=False)
                now = when(cam) - t0
                if f is None:
                    quit_ = True
                    break
                img = cam.last_clean_frame
                if img is not None:
                    if writer is None:
                        writer = cv2.VideoWriter(str(folder / "breathing.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, img.shape[1::-1])
                    writer.write(img); w.writerow([idx, f"{now:.4f}"]); idx += 1
                    eng.feed(img, now, cam.last_face_box)
                if now >= start + seconds:
                    break
                phase = ((now - start) * rate / 60) % 1
                quit_ = show(img, [f"Breathing {i + 1}/{len(RATES)}: {rate} per minute",
                                   f"get ready, {start - now:.0f}" if now < start else f"follow the circle, {start + seconds - now:.0f} s left"],
                             None if now < start else (0.5 - 0.5 * math.cos(2 * math.pi * phase), "IN" if phase < 0.5 else "OUT"))
            if quit_:
                break
            parts.append(dict(rate=rate, start=start, end=start + seconds))
    if writer is not None:
        writer.release()
    cam.release_video()
    return eng, parts, idx / max(1e-6, time.perf_counter() - t0)


# ---- scoring ------------------------------------------------------------------------------------------------------------
def score_heart(z):
    """The app's own method on one setting. -> dict(bpm, agreement, sure, seconds of signal)"""
    from core.hr_ensemble import HREnsembleSession, load_models
    from core.rppg import AdvancedRPPG
    t, rgb, mo = z["t"], z["rgb"], z["motion"]
    if len(t) < 100 or t[-1] - t[0] < 15:
        return dict(bpm=None, agreement=0.0, sure=None)
    g = np.arange(t[0], t[-1], 1 / 30)
    rgb, mo = np.stack([np.interp(g, t, rgb[:, k]) for k in range(3)], 1), np.interp(g, t, mo)
    eng = AdvancedRPPG(fps=30, window_size=300); eng.capture_spectra = True
    ses = HREnsembleSession(load_models(), 30, 300, threaded=False)
    for c, m in zip(rgb, mo):
        eng.add_frame(tuple(c), motion_delta=float(m)); ses.feed(tuple(c), float(m), eng.process_ppg_signal())
    e = ses.estimate()
    return dict(bpm=None if e["bpm"] is None else round(e["bpm"], 1), agreement=round(e["agreement"], 1), sure=e["sure"])


def score_breathing(log, parts, window=20.0):
    """Only readings whose whole 20 s window lies inside one rate: anything else mixes two truths."""
    lg = np.asarray(log, float).reshape(-1, 5)
    out = []
    for p in parts:
        m = (lg[:, 0] - window >= p["start"] - 1.0) & (lg[:, 0] <= p["end"] + 0.5)
        r = lg[m & (lg[:, 2] >= 30), 1]
        out.append(dict(rate=p["rate"], made=int(m.sum()), shown=int(len(r)), median=round(float(np.median(r)), 1) if len(r) else None,
                        mae=round(float(np.mean(np.abs(r - p["rate"]))), 2) if len(r) else None))
    return out


def print_result(s):
    print(f"\n{s['name']}  {s['recorded']}")
    print("HEART (more agreement = stronger pulse; the app shows a number only when it is 'sure')")
    for i, h in enumerate(s["heart"], 1):
        if h:
            k = h["setting"]
            err = f", error {abs(h['bpm'] - s['pulse']):.1f}" if s.get("pulse") and h["bpm"] else ""
            print(f"  {i} {LABEL[k]:20s} {h['size'][0]}x{h['size'][1]} {h['fps']:4.1f} fps, face {h['face_px']:.0f} px | agreement {h['agreement']:5.1f}% |"
                  f" {h['bpm'] if h['bpm'] is not None else '--'} BPM, sure: {h['sure']}{err}")
    print("BREATHING (you followed a known rate)")
    for b in s["breathing"]:
        print(f"  true {b['rate']:2d} | app {b['median'] if b['median'] is not None else '--':>5} | error {b['mae'] if b['mae'] is not None else '--'}"
              f" | {b['shown']} of {b['made']} readings shown")


def report():
    S = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*/*/session.json"))]
    if not S:
        print("Nobody recorded yet."); return
    for s in S:
        print_result(s)
    print(f"\nEVERYONE: {len({s['name'] for s in S})} people, {len(S)} sessions")
    for k in HEART:
        h = [x for s in S for x in s["heart"] if x["setting"] == k]
        if h:
            print(f"  {LABEL[k]:24s} mean agreement {np.mean([x['agreement'] for x in h]):5.1f}% | sure in {sum(x['sure'] is True for x in h)} of {len(h)}")
    for r in RATES:
        b = [x for s in S for x in s["breathing"] if x["rate"] == r and x["mae"] is not None]
        print(f"  breathing {r:2d}/min: error {np.mean([x['mae'] for x in b]):.2f} over {len(b)} sessions" if b else f"  breathing {r:2d}/min: no readings")


# ---- main ---------------------------------------------------------------------------------------------------------------
def ask_pulse(when):
    try:
        v = input(f"Heart rate {when} (oximeter, or beats counted in 60 s; Enter = none): ").strip()
        return float(v) if v else None
    except (ValueError, EOFError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--fake", help="a video file instead of the webcam (test only)")
    ap.add_argument("--short", type=float, default=1.0, help="scale all durations (test only)")
    a = ap.parse_args()
    if a.report:
        report(); return 0
    if not a.name:
        ap.error("--name is needed")
    from core.full_speed import keep_full_speed
    keep_full_speed()
    global REST_S
    REST_S *= min(1.0, a.short)
    safe = "".join(c for c in a.name if c.isalnum() or c in "-_") or "anon"
    folder = OUT / safe / datetime.now().strftime("%Y%m%d_%H%M%S"); folder.mkdir(parents=True, exist_ok=True)
    src = a.fake or a.camera
    print("Sit close with light on your face, hair off the forehead, head AND shoulders in the picture.")
    before = None if a.fake else ask_pulse("now")
    order = random.choice([["app", "hd", "hd", "app"], ["hd", "app", "app", "hd"]])
    heart, quit_ = [], False
    for i, k in enumerate(order, 1):
        z, quit_ = record_heart(src, k, i, HEART_S * a.short)
        np.savez_compressed(folder / f"heart_{i}_{k}.npz", **z); heart.append((k, z))
        if quit_:
            break
    after = None if a.fake or quit_ else ask_pulse("again")
    eng, parts, fps = (None, [], 0.0) if quit_ else record_breathing(src, folder, BREATH_S * a.short)
    cv2.destroyAllWindows()
    if eng is not None and eng.tr is not None:
        np.savez_compressed(folder / "rr_motion.npz", **eng.export())
    print("\nRecorded. Working out the results, about a minute...")
    pulses = [p for p in (before, after) if p]
    s = dict(name=safe, recorded=datetime.now().isoformat(timespec="minutes"), pulse=round(float(np.mean(pulses)), 1) if pulses else None,
             pulse_before=before, pulse_after=after, order=order, breathing_fps=round(fps, 1), parts=parts,
             breathing=score_breathing(eng.log if eng is not None else [], parts), heart=[])
    for k, z in heart:
        s["heart"].append(dict(score_heart(z), setting=k, fps=round(z["fps"], 1), size=[int(v) for v in z["size"]], face_px=z["face_px"], face_share=round(z["face_share"], 2)))
    (folder / "session.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print_result(s)
    print(f"\nSaved: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
