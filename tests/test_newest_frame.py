"""The live webcam picture must not trail the person, however slow the loop is. Fake 30 fps camera with a driver queue."""
import os, sys, time, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from core.camera import Camera, NewestFrame
class Driver:
    """queues every frame like a real driver; each frame carries the time it was taken"""
    def __init__(self, fps=30, dies_after=None): self.t0, self.fps, self.k, self.dies, self.closed, self.busy, self.clash, self.props = time.perf_counter(), fps, 0, dies_after, False, False, False, {}
    def read(self):
        self.clash |= self.busy or self.closed; self.busy = True; self.k += 1; due = self.t0+self.k/self.fps; time.sleep(max(0, due-time.perf_counter())); self.busy = False
        return (False, None) if self.dies and self.k > self.dies else (True, np.full((4, 4, 3), due-self.t0))
    def set(self, p, v): self.clash |= self.busy; self.props[p] = v; return True
    def get(self, p): return self.props.get(p, 0)
    def isOpened(self): return not self.closed
    def release(self): self.clash |= self.busy; self.closed = True
def lag(cap, d, slow, n=25):
    out = []
    for _ in range(n): ok, f = cap.read(); out.append(time.perf_counter()-d.t0-float(f[0, 0, 0])); time.sleep(slow)
    return out
class T(unittest.TestCase):
    def test_slow_loop_stays_current(self):
        d = Driver(); plain = lag(d, d, .06); d = Driver(); c = NewestFrame(d); new = lag(c, d, .06); c.release()
        self.assertGreater(plain[-1], .4, "the fake driver should show the problem"); self.assertLess(max(new[3:]), .09); self.assertFalse(d.clash)
    def test_no_frame_twice(self):
        d = Driver(60); c = NewestFrame(d); s = [float(c.read()[1][0, 0, 0]) for _ in range(30)]; c.release(); self.assertEqual(len(set(s)), 30); self.assertEqual(s, sorted(s))
    def test_settings_and_closing_are_safe(self):
        d = Driver(); c = NewestFrame(d); [(c.read(), c.set(1, k)) for k in range(5)]; self.assertEqual(c.get(1), 4); c.release(); self.assertTrue(d.closed); self.assertFalse(d.clash); self.assertEqual(c.read(), (False, None))
    def test_lost_camera_is_reported(self):
        d = Driver(dies_after=5); c = NewestFrame(d); r = [c.read()[0] for _ in range(12)]; c.release(); self.assertIn(False, r)
    def test_files_are_not_touched(self):
        v = os.path.join(os.path.dirname(__file__), "..", "uploads", "test_subject5.avi")
        if not os.path.exists(v): self.skipTest("no video")
        c = Camera(source=v); self.assertNotIsInstance(c.video, NewestFrame); c.release()
if __name__ == "__main__": unittest.main()
