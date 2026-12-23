"""The app must never present old or invented vitals as current. Real frame loop, fake camera, fake clock, no database."""
import io, os, sys, unittest
from unittest import mock
os.environ.update(DATABASE_URL="", NVIDIA_API_KEY="", API_KEY="", VITAL_POC="0", VITAL_HR_ENSEMBLE="0", VITAL_RR_MOTION="0")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); os.chdir(os.path.join(os.path.dirname(__file__), ".."))
import cv2, numpy as np, web, web.routes as routes
from core.rppg import AdvancedRPPG
JPG = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
class Cam:
    dummy_mode = False; is_moving = False; last_face_box = None; last_clean_frame = None; last_roi_parts = None; capture_clean_frame = False
    def __init__(self, script, clock): self.s, self.c, self.k = script, clock, 0
    def get_total_frames(self): return None
    def get_source_fps(self, default=30.0): return 30.0
    def release_video(self): self.dummy_mode = True
    def get_frame(self, annotate=True, pulse=False):
        self.c[0] += 1/30; t = self.k/30; self.k += 1; kind = self.s(t)
        if kind == "gone": return None, None, False, 0.0
        p = np.sin(2*np.pi*1.2*t); return JPG, ((120+.3*p, 110+.9*p, 100+.2*p) if kind == "face" else None), False, 0.0
class Stale(unittest.TestCase):
    def run_live(self, script, seconds):
        clock = [100.0]; cam = Cam(script, clock); ft = mock.Mock(wraps=routes.time); ft.perf_counter.side_effect = lambda: clock[0]; ft.time.side_effect = lambda: clock[0]; ft.sleep.side_effect = lambda s: None
        with mock.patch.object(web, "camera", cam), mock.patch.object(web, "rppg_engine", AdvancedRPPG(fps=30, window_size=300)), mock.patch.object(routes, "time", ft):
            web.session.is_live_camera = True; web.session.bpm_history = []; web.session.last_dsp = None; web.session.stop_event.clear(); web.session.start_time = clock[0]; web.session.frame_count = 0
            routes._start_live_resampler(True)
            for _, _ in zip(range(int(seconds*30)), routes.generate_frames()): pass
            return dict(web.session.metrics)
    def test_reading_exists_while_face_visible(self): self.assertAlmostEqual(self.run_live(lambda t: "face", 25)["bpm"], 72, delta=4)
    def test_face_lost_clears_reading(self):
        m = self.run_live(lambda t: "face" if t < 25 else "noface", 40); self.assertFalse(m["face_detected"]); self.assertEqual(m["bpm"], 0, "15 s after the face left, a heart rate is still shown"); self.assertEqual(m["status"], "NO_FACE")
    def test_camera_unplugged(self):
        m = self.run_live(lambda t: "face" if t < 25 else "gone", 40); self.assertEqual(m["status"], "CAMERA_LOST"); self.assertFalse(m["is_live"]); self.assertEqual(m["bpm"], 0)
    def test_photo_gives_no_vitals(self):
        img = cv2.imencode(".jpg", np.full((300, 300, 3), 127, np.uint8))[1].tobytes()
        with mock.patch("werkzeug.datastructures.FileStorage.save", lambda self, p: None), mock.patch.object(web, "camera", mock.Mock(analyze_image_file=lambda p: dict(frame_bytes=JPG, estimated_lux=100, face_detected=False))):
            web.app.test_client().post("/upload", data={"video": (io.BytesIO(img), "x.jpg")}, content_type="multipart/form-data"); m = dict(web.session.metrics); web.session.image_mode = False
        for k in ("bpm", "rr", "hrv", "stress_index"): self.assertEqual(m[k], 0, k)
        self.assertNotEqual(m["classification"], "NORMAL")
    def test_empty_video_rejected(self):
        r = web.app.test_client().post("/upload", data={"video": (io.BytesIO(b""), "empty_test.mp4")}, content_type="multipart/form-data"); self.assertEqual(r.status_code, 400); self.assertFalse(os.path.exists("uploads/empty_test.mp4"))
    def test_corrupt_video_rejected(self):
        r = web.app.test_client().post("/upload", data={"video": (io.BytesIO(b"not a video"*999), "corrupt_test.mp4")}, content_type="multipart/form-data"); self.assertEqual(r.status_code, 400); self.assertFalse(os.path.exists("uploads/corrupt_test.mp4"))
if __name__ == "__main__": unittest.main()
