#!/usr/bin/env python3
"""
End-to-end check of core.rr_motion.LiveMotionRR exactly as the app feeds it: the app's Camera on a file, its clean
frame and face box each frame, real timestamps. A KNOWN vertical oscillation is injected below the chin, so the
session answer must come back at that rate. Also checks the wall veto: the same oscillation injected over the WHOLE
frame (camera shake, background included) must NOT be reported as confident breathing.

    ./venv/Scripts/python.exe scripts/test_rr_motion_live.py [video] [--rate 18] [--amp 1.0]
Exit code 0 = both checks pass.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.camera import Camera              # noqa: E402
from core.rr_motion import LiveMotionRR     # noqa: E402


def run(video, rate, amp, whole_frame):
    cam = Camera(source=video)
    cam.capture_clean_frame = True
    fps = cam.get_source_fps()
    eng = LiveMotionRR(age_years=30)
    i = 0
    while True:
        fb, roi, _, _ = cam.get_frame(annotate=False)
        if fb is None:
            break
        fr = cam.last_clean_frame
        t = i / fps
        if fr is not None and cam.last_face_box:
            H, W = fr.shape[:2]
            ty = amp * np.sin(2 * np.pi * rate / 60.0 * t)
            sh = cv2.warpAffine(fr, np.float32([[1, 0, 0], [0, 1, ty]]), (W, H), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT)
            if whole_frame:
                fr = sh
            else:
                x, y, w, h = cam.last_face_box[:4]
                chin = int(y + h)
                fr = fr.copy(); fr[chin:] = sh[chin:]
        eng.feed(fr, t, cam.last_face_box)
        i += 1
    cam.release()
    return eng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", default="dataset/hr/ubfc_rppg/dataset_2/subject1/vid.avi")
    ap.add_argument("--rate", type=float, default=18.0)
    ap.add_argument("--amp", type=float, default=1.0)
    a = ap.parse_args()
    body = run(a.video, a.rate, a.amp, whole_frame=False)
    s = body.summary()
    print(f"body motion @ {a.rate} br/min: session rr={s}, confident readings={len(body.history)}, last={body.details}")
    ok1 = s is not None and abs(s - a.rate) <= 1.5
    shake = run(a.video, a.rate, a.amp, whole_frame=True)
    near = [h for h in shake.history if abs(h - a.rate) <= 1.5]
    print(f"whole-frame shake @ {a.rate}: confident readings AT the shake rate={len(near)} (of {len(shake.history)}), "
          f"last={shake.details}")
    ok2 = len(near) <= 0.2 * max(1, len(body.history))
    print("PASS" if ok1 and ok2 else "FAIL", f"(body found: {ok1}, shake rejected: {ok2})")
    return 0 if ok1 and ok2 else 1


if __name__ == "__main__":
    sys.exit(main())
