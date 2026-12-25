"""Two open pages must not steal each other's camera frames. Real hub and frame loop, fake camera, no database."""
import os, sys, threading, time, unittest
from unittest import mock
os.environ.update(DATABASE_URL="", NVIDIA_API_KEY="", API_KEY="", VITAL_POC="0", VITAL_HR_ENSEMBLE="0", VITAL_RR_MOTION="0")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); os.chdir(os.path.join(os.path.dirname(__file__), ".."))
import cv2, numpy as np, web, web.routes as routes
from core.rppg import AdvancedRPPG
JPG = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
class Cam:
    dummy_mode = False; is_moving = False; last_face_box = None; last_clean_frame = None; last_roi_parts = None; capture_clean_frame = False
    def __init__(self, fps=60): self.n, self.fps, self.busy, self.clash, self.styles, self.threads = 0, fps, False, False, [], set()
    def get_total_frames(self): return None
    def get_source_fps(self, default=30.0): return 30.0
    def release_video(self): pass
    def get_frame(self, annotate=True, pulse=False):
        self.clash |= self.busy; self.busy = True; time.sleep(1/self.fps); self.n += 1; self.styles.append(annotate); self.threads.add(threading.get_ident()); self.busy = False
        return JPG, (120.0, 110.0, 100.0), False, 0.0
class Two(unittest.TestCase):
    def setUp(self):
        self.cam = Cam(); self.p = [mock.patch.object(web, "camera", self.cam), mock.patch.object(web, "rppg_engine", AdvancedRPPG(fps=30, window_size=300))]
        for p in self.p: p.start()
        web.session.is_live_camera = True; web.session.last_dsp = None; web.session.stop_event.clear(); web.session.frame_count = 0; web.session.start_time = time.time(); routes._start_live_resampler(True)
    def tearDown(self):
        routes._hub.new_session(); time.sleep(.3)
        for p in self.p: p.stop()
    def watch(self, g, sec, out):
        t = time.time()
        for _ in g:
            out.append(time.time())
            if time.time()-t > sec: break
        g.close()
    def test_both_pages_get_every_frame_and_camera_is_read_once(self):
        a, b = [], []; T = [threading.Thread(target=self.watch, args=(routes._hub.stream(), 2, x)) for x in (a, b)]; [t.start() for t in T]; [t.join() for t in T]
        self.assertFalse(self.cam.clash); self.assertEqual(len(self.cam.threads), 1, "more than one loop read the camera")
        self.assertGreater(len(a), .8*self.cam.n); self.assertGreater(len(b), .8*self.cam.n); self.assertLess(abs(web.session.frame_count-self.cam.n), 3)
    def test_a_frozen_page_does_not_slow_the_measurement(self):
        g = routes._hub.stream(); next(g); a = []; n0 = self.cam.n; self.watch(routes._hub.stream(), 1.5, a); self.assertGreater(self.cam.n-n0, 60); g.close()
    def test_second_page_survives_first_closing(self):
        a, b = [], []; t = threading.Thread(target=self.watch, args=(routes._hub.stream(), 2, b)); t.start(); self.watch(routes._hub.stream(), .5, a); t.join(); self.assertGreater(len(b), 80)
    def test_loop_stops_when_nobody_watches(self):
        self.watch(routes._hub.stream(), .2, []); time.sleep(3); n = self.cam.n; time.sleep(.5); self.assertEqual(self.cam.n, n)
    def test_other_page_follows_a_new_scan(self):
        b = []; t = threading.Thread(target=self.watch, args=(routes._hub.stream(), 3, b)); t.start(); time.sleep(.8); t1 = time.time()
        web.session.stop_event.set(); routes._hub.new_session(); time.sleep(.15); web.session.stop_event.clear(); t.join(); self.assertGreater(sum(x > t1+.6 for x in b), 60); self.assertFalse(self.cam.clash)
    def test_newest_page_decides_the_boxes(self):
        g = routes._hub.stream(clean=False); next(g); k = routes._hub.stream(clean=True); [next(k) for _ in range(10)]; self.assertFalse(self.cam.styles[-1]); k.close(); [next(g) for _ in range(10)]; self.assertTrue(self.cam.styles[-1]); g.close()
if __name__ == "__main__": unittest.main()
