"""The three skin colours of core/camera.py (paint / clean / steady) against the cached traces the heart-rate models are trained on.
  venv/Scripts/python.exe tests/test_skin_modes.py"""
import json, os, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import cv2, numpy as np
import core.camera as C
CACHE = R/"dataset/cache"; VIDEOS = ("d1_10-gt", "d2_subject4"); FRAMES = 250; TOL = 1e-3
W = np.array(C._POOL_WEIGHTS)

class Mode(unittest.TestCase):
    """which colour is chosen"""
    def mode(self, env=None, text=None):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"hr_skin.txt"
            if text is not None: f.write_text(text)
            with mock.patch.object(C, "_SKIN_FILE", f), mock.patch.dict(os.environ):
                os.environ.pop("VITAL_SKIN", None)
                if env is not None: os.environ["VITAL_SKIN"] = env
                return C._skin_mode()
    def test_default_is_paint(self): self.assertEqual(self.mode(), "paint")
    def test_file_decides(self): self.assertEqual(self.mode(text="steady\n"), "steady")
    def test_env_beats_file(self): self.assertEqual(self.mode("clean", "steady"), "clean")
    def test_invalid_values(self):
        self.assertEqual(self.mode("purple"), "paint"); self.assertEqual(self.mode(text="purple"), "paint")
        self.assertEqual(self.mode("purple", "steady"), "steady"); self.assertEqual(self.mode("", ""), "paint")

class Parity(unittest.TestCase):
    """real videos, every frame in order: camera colour == cached training colour"""
    def check(self, sid, **view):
        for m in C._SKIN_MODES:
            p = CACHE/f"roi_{m}"/f"{sid}.npz"
            if not p.exists(): self.skipTest(f"no cached trace {p.name}")
            z = np.load(p); video = json.loads(str(z["meta"]))["video"]
            if not os.path.exists(video): self.skipTest(f"no video for {sid}")
            cam = C.Camera(source=video); cam.skin_mode = m; n = min(FRAMES, len(z["valid"])); got = np.full((n, 3), np.nan)
            for i in range(n):
                roi = cam.get_frame(**view)[1]
                if roi is not None: got[i] = roi
            cam.release(); ok = z["valid"][:n]; want = z["rgb"][:n]
            np.testing.assert_array_equal(np.isfinite(got).all(1), ok, f"{sid} {m}: face found on different frames")
            self.assertGreater(ok.sum(), n//2); d = float(np.abs(got[ok]-want[ok]).max())
            print(f"{sid} {m}: {ok.sum()} frames, largest difference {d:.1e}"); self.assertLess(d, TOL, f"{sid} {m}")
    def test_annotated_view(self): self.check(VIDEOS[0])
    def test_clean_view(self): self.check(VIDEOS[1], annotate=False)

class Faces:
    """stand-in face detector: one box per call, drifting from `start`"""
    def __init__(self, start): self.x, self.y = start
    def detectMultiScale(self, *_, **__): self.x += 2; self.y += 1; return np.array([[self.x, self.y, 120, 120]], np.int32)

class Synthetic(unittest.TestCase):
    """no dataset needed: textured frames, fake face detector"""
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory(); cls.src = []; rng = np.random.default_rng(0)
        for k in range(2):
            p = os.path.join(cls.dir.name, f"{k}.avi"); w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240)); cls.src.append(p)
            for _ in range(13): w.write(cv2.resize(rng.integers(0, 255, (15, 20, 3), np.uint8), (320, 240)))
            w.release()
    @classmethod
    def tearDownClass(cls): cls.dir.cleanup()
    def run_on(self, cam, k, start, **view):
        cam.release_video(); cam.face_cascade = Faces(start); self.assertTrue(cam._open_source(self.src[k])); out = [cam.get_frame(**view) for _ in range(12)]
        return np.array([o[1] for o in out], float), [o[0] for o in out]
    def cam(self, m): c = C.Camera(); c.skin_mode = m; self.addCleanup(c.release); return c
    def test_steady_state_resets_between_sources(self):
        used, fresh = self.cam("steady"), self.cam("steady"); self.run_on(used, 0, (20, 20)); left = used._steady; self.assertIsNotNone(left)
        a = self.run_on(used, 1, (24, 24))[0]; b = self.run_on(fresh, 1, (24, 24))[0]; np.testing.assert_array_equal(a, b)
        with mock.patch.object(C.Camera, "release_video", lambda s: setattr(s, "last_w", 0)):                       # control: without the reset the answer changes
            fresh._steady = left; c = self.run_on(fresh, 1, (24, 24))[0]
        self.assertGreater(np.abs(c-b).max(), TOL)
    def test_modes_differ_only_in_the_colour(self):
        r = {m: self.run_on(self.cam(m), 0, (20, 20)) for m in C._SKIN_MODES}
        for m in ("clean", "steady"):
            self.assertGreater(np.abs(r[m][0]-r["paint"][0]).max(), .1); self.assertEqual(r[m][1], r["paint"][1], "the picture on screen changed")
    def test_view_never_changes_the_colour(self):
        for m in C._SKIN_MODES:
            a = self.run_on(self.cam(m), 0, (20, 20))[0]
            for view in (dict(annotate=False), dict(pulse=True), dict(annotate=False, pulse=True)):
                b, pics = self.run_on(self.cam(m), 0, (20, 20), **view); np.testing.assert_array_equal(a, b); self.assertTrue(all(pics))
    def test_recorded_patches_add_up_to_the_colour(self):
        for m in C._SKIN_MODES:
            c = self.cam(m); a = self.run_on(c, 0, (20, 20))[0]; self.assertIsNone(c.last_roi_parts); c.record_roi_parts = True; b = self.run_on(c, 0, (20, 20))[0]
            np.testing.assert_array_equal(a, b); np.testing.assert_allclose((W @ np.array(c.last_roi_parts["prod"]))[::-1], b[-1], atol=1e-9)
            self.assertEqual(np.array_equal(c.last_roi_parts["prod"], c.last_roi_parts["clean"]), m == "clean")

if __name__ == "__main__": unittest.main()
