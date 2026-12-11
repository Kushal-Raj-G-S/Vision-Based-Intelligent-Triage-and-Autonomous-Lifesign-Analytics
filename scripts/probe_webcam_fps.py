"""Measure how many frames per second the webcam REALLY delivers under different capture settings (no processing).

    python scripts/probe_webcam_fps.py [--index 0] [--seconds 5]

Laptop webcams usually drop to ~15 fps in a dim room because auto-exposure lengthens each frame's exposure past 33 ms;
some also deliver fewer frames in their default (uncompressed YUY2) format. This tries each fix on its own and together.
"""
import argparse
import time

import cv2
import numpy as np


def measure(index, backend, settings, seconds):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return None
    for prop, val in settings:
        cap.set(prop, val)
    for _ in range(15):                       # let the driver settle / apply exposure
        cap.read()
    n, t0, bright = 0, time.perf_counter(), []
    while time.perf_counter() - t0 < seconds:
        ok, fr = cap.read()
        if ok:
            n += 1
            if n % 10 == 0:
                bright.append(float(fr.mean()))
    fps = n / (time.perf_counter() - t0)
    info = dict(fps=fps, w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                fourcc="".join(chr((int(cap.get(cv2.CAP_PROP_FOURCC)) >> 8 * i) & 0xFF) for i in range(4)),
                exposure=cap.get(cv2.CAP_PROP_EXPOSURE), bright=np.mean(bright) if bright else 0)
    cap.release()
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=5)
    a = ap.parse_args()
    MJPG = cv2.VideoWriter_fourcc(*"MJPG")
    base = [(cv2.CAP_PROP_FRAME_WIDTH, 640), (cv2.CAP_PROP_FRAME_HEIGHT, 480), (cv2.CAP_PROP_FPS, 30)]
    tests = [
        ("DSHOW default (what the app does now)", cv2.CAP_DSHOW, [(cv2.CAP_PROP_BUFFERSIZE, 1)]),
        ("DSHOW 640x480 ask 30fps", cv2.CAP_DSHOW, base),
        ("DSHOW 640x480 30fps MJPG", cv2.CAP_DSHOW, [(cv2.CAP_PROP_FOURCC, MJPG)] + base),
    ]
    for ev in (-5, -6, -7):                    # DirectShow exposure is log2 seconds: -5 = 31 ms, -6 = 16 ms, -7 = 8 ms
        tests.append((f"DSHOW MJPG 30fps manual exposure {ev} ({1000 * 2 ** ev:.0f} ms)", cv2.CAP_DSHOW,
                      [(cv2.CAP_PROP_FOURCC, MJPG)] + base + [(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25), (cv2.CAP_PROP_EXPOSURE, ev)]))
    tests.append(("MSMF 640x480 30fps", cv2.CAP_MSMF, base))
    for name, be, st in tests:
        r = measure(a.index, be, st, a.seconds)
        if r is None:
            print(f"{name:55s}  could not open")
            continue
        print(f"{name:55s}  {r['fps']:5.1f} fps  {r['w']}x{r['h']} {r['fourcc']!r:8s} exposure={r['exposure']:.0f}  "
              f"brightness={r['bright']:.0f}")


if __name__ == "__main__":
    main()
