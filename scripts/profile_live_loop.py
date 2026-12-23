"""Time every step of the app's per-frame work (the body of web/routes.py::generate_frames), on a recorded video.

    venv\\Scripts\\python.exe scripts\\profile_live_loop.py [video] [--frames 600]

Live accuracy depends on how many frames per second this loop can process: at the expo demo it managed only ~3.
"""
import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", default="uploads/demo_breathing_paced.avi")
    ap.add_argument("--frames", type=int, default=600)
    a = ap.parse_args()
    from core.camera import Camera
    from core.rppg import AdvancedRPPG
    from core.live_resampler import UniformResampler
    from core.rr_motion import LiveMotionRR
    from core import hr_ensemble as E
    cam = Camera(source=a.video)
    cam.capture_clean_frame = True
    eng = AdvancedRPPG(fps=30, window_size=300)
    eng.capture_spectra = True
    models = E.load_models()
    ens = E.HREnsembleSession(models, 30, 300, threaded=False) if models else None   # inline: shows its true cost
    rs = UniformResampler(30.0)
    mot = LiveMotionRR()
    T = defaultdict(float)
    n = 0
    t_sim = 0.0
    while n < a.frames:
        t0 = time.perf_counter()
        fb, roi, _, md = cam.get_frame(annotate=True)
        T["camera: read + face detect + JPEG"] += time.perf_counter() - t0
        if fb is None:
            break
        t_sim += 1 / 20.0
        if roi is not None:
            t1 = time.perf_counter()
            res = None
            for rgb, m in rs.push(t_sim, roi, md):
                eng.add_frame(rgb, 0.0)
                res = eng.process_ppg_signal()
                T["heart-rate DSP (CHROM)"] += time.perf_counter() - t1
                t2 = time.perf_counter()
                if ens is not None:
                    ens.feed(rgb, m, res)
                T["HR ensemble (selector+tracker+POS)"] += time.perf_counter() - t2
                t1 = time.perf_counter()
        t3 = time.perf_counter()
        mot.feed(cam.last_clean_frame, t_sim, cam.last_face_box)
        T["breathing motion tracking"] += time.perf_counter() - t3
        n += 1
    tot = sum(T.values())
    print(f"{n} frames (1.5 DSP steps per frame, as for a 20 fps webcam)")
    for k, v in sorted(T.items(), key=lambda kv: -kv[1]):
        print(f"  {k:38s} {1000 * v / n:7.1f} ms/frame  {100 * v / tot:5.1f}%")
    print(f"  {'TOTAL':38s} {1000 * tot / n:7.1f} ms/frame  -> max {n / tot:.1f} frames/s on this machine")


if __name__ == "__main__":
    main()
