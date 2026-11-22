#!/usr/bin/env python3
"""
End-to-end check that every proof-of-concept run gets Stage 5 (respiration), through the SAME job system the app uses:

  upload : core.poc_jobs.submit_video(video, name)                       — what happens when an uploaded video ends
  live   : core.poc_jobs.LiveTraceRecorder fed frame by frame from a recording with its real timestamps, a
           core.rr_motion.LiveMotionRR running alongside, then attach_rr_motion() + finish() — exactly the
           web/routes.py::_poc_finish_live hand-off. (A file stands in for the webcam; the code path is the live one.)

    ./venv/Scripts/python.exe scripts/test_poc_respiration.py <recording folder with video.avi + frames.csv> [--name "..."]
Prints the two run folders; each builds report.html in the background (watch status.json).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core import poc_jobs                       # noqa: E402
from core.camera import Camera                  # noqa: E402
from core.rr_motion import LiveMotionRR         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--name", default="POC respiration test")
    ap.add_argument("--upload-video", default=None, help="video for the upload path (defaults to <folder>/video.avi)")
    a = ap.parse_args()
    d = Path(a.folder)
    up = a.upload_video or str(d / "video.avi")
    up_dir = poc_jobs.submit_video(up, a.name + " upload")
    print("upload run:", up_dir)

    t = np.loadtxt(d / "frames.csv", delimiter=",", skiprows=1, usecols=1, ndmin=1)
    rec = poc_jobs.LiveTraceRecorder(a.name + " live")
    cam = Camera(source=str(d / "video.avi"))
    cam.capture_clean_frame = True
    cam.record_roi_parts = True
    eng = LiveMotionRR()
    base = 1000.0                                  # any perf_counter-like origin; the recorder re-zeroes it
    i = 0
    while i < len(t):
        fb, roi, _, mot = cam.get_frame(annotate=False)
        if fb is None:
            break
        now = base + float(t[i])
        eng.feed(cam.last_clean_frame, now, cam.last_face_box)
        if roi is not None:
            p = (cam.last_roi_parts or {}).get("prod")
            parts = [p[k][2 - c] for k in range(3) for c in range(3)] if p else None
            rec.add(now, roi, mot, parts, cam.last_clean_frame, cam.last_face_box)
        i += 1
    cam.release()
    print(f"live engine: session {eng.summary()}, {len(eng.history)} confident readings")
    rec.attach_rr_motion(eng, rr_rppg=None)
    live_dir = rec.finish()
    print("live run:", live_dir, "| rr_motion.npz saved:", (rec.run_dir / "rr_motion.npz").exists())
    # poc_jobs runs builds on daemon threads of THIS process (in the app, the server keeps them alive): wait here
    import json, time
    runs = [r for r in (up_dir, live_dir) if r]
    t0 = time.time()
    while time.time() - t0 < 1500:
        st = []
        for r in runs:
            try:
                st.append(json.loads((Path(r) / "status.json").read_text()).get("state"))
            except Exception:
                st.append(None)
        polished = all((Path(r) / "llm_polish.json").exists() or (Path(r) / "llm_polish.log").exists() for r in runs)
        if all(x in ("done", "failed", "skipped") for x in st) and (polished or time.time() - t0 > 600):
            break
        time.sleep(5)
    print("final states:", st, f"after {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
