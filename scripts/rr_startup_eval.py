#!/usr/bin/env python3
"""
Start-up behaviour of the live motion-respiration engine on the recorded adult sessions (dataset/rr_live, paced truth).

Runs each recording through the app's own Camera (Haar face box, clean frame) and several LiveMotionRR variants side by
side, logging every (re-)anchor, when the first reading appears, and the error of every reading whose window lies
inside one truth segment.

    ./venv/Scripts/python.exe scripts/rr_startup_eval.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.camera import Camera             # noqa: E402
from core import rr_motion as M            # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def sessions():
    for meta in sorted((ROOT / "dataset" / "rr_live").glob("*/*/meta.json")):
        m = json.loads(meta.read_text(encoding="utf-8"))
        t = np.loadtxt(meta.parent / "frames.csv", delimiter=",", skiprows=1, usecols=1, ndmin=1)
        segs = [(s["t_start"], s["t_end"], float(s["rate_bpm"])) for s in m["segments"] if s["kind"] == "paced"]
        if segs:
            yield m["name"], meta.parent / "video.avi", t, segs


class Variant:
    def __init__(self, name, **kw):
        self.name, self.kw = name, kw
        self.eng = M.LiveMotionRR()
        for k, v in kw.items():
            setattr(self.eng, k, v)
        self.anchors, self.rows = [], []
        self._last_anchor = None

    def feed(self, frame, t, box, segs):
        out = self.eng.feed(frame, t, box)
        if self.eng.t_anchor is not None and self.eng.t_anchor != self._last_anchor:
            self._last_anchor = self.eng.t_anchor
            self.anchors.append(round(float(t), 1))
        if out is None:
            return
        rr, conf = out
        w0 = t - min(self.eng.WIN_S, t - self.eng.t_anchor)
        truth = next((r for a, b, r in segs if a <= w0 and t <= b), None)
        self.rows.append((t, rr, conf, truth))


def main():
    variants = lambda: [Variant("shipped (MIN_S 20)"), Variant("MIN_S 15", MIN_S=15.0), Variant("MIN_S 12", MIN_S=12.0),
                        Variant("MIN_S 10", MIN_S=10.0)]
    for name, video, times, segs in sessions():
        cam = Camera(source=str(video))
        cam.capture_clean_frame = True
        vs = variants()
        i = 0
        while i < len(times):
            fb, roi, _, _ = cam.get_frame(annotate=False)
            if fb is None or cam.video_ended:
                break
            fr = getattr(cam, "last_clean_frame", None)
            for v in vs:
                v.feed(fr, float(times[i]), cam.last_face_box, segs)
            i += 1
        cam.release()
        print(f"\n=== {name}: {i} frames, truth segments {[(round(a), round(b), r) for a, b, r in segs]}")
        for v in vs:
            R = np.array([(t, rr, c, np.nan if tr is None else tr) for t, rr, c, tr in v.rows], float).reshape(-1, 4)
            shown = R[R[:, 2] >= 30] if len(R) else R
            first = shown[0, 0] if len(shown) else float("nan")
            scored = shown[np.isfinite(shown[:, 3])] if len(shown) else shown
            err = np.abs(scored[:, 1] - scored[:, 3]) if len(scored) else np.array([])
            early = err[scored[:, 0] < 50] if len(scored) else err
            print(f"  {v.name:20s} anchors at {v.anchors}  first shown reading t={first:5.1f}s  shown {len(shown)}/{len(R)}"
                  f"  scored {len(err)}: MAE {np.mean(err) if len(err) else float('nan'):.2f}, within 2: "
                  f"{100 * np.mean(err <= 2) if len(err) else float('nan'):.0f}%  | before 50 s: n={len(early)} "
                  f"MAE {np.mean(early) if len(early) else float('nan'):.2f}")


if __name__ == "__main__":
    main()
