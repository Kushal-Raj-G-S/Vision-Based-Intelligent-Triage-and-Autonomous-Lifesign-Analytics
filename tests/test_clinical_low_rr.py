import os, sys, itertools, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from core import clinical as C
class LowRR(unittest.TestCase):
    def test_very_slow_breathing_is_not_normal(self):
        for rr in (4, 6, 8):
            a = C.assess(75, rr, 40, 60, 80); self.assertTrue(a.needs_manual_review); self.assertNotIn("normal", a.primary_diagnosis.lower())
    def test_everything_else_unchanged(self):
        """ESI, priority and shock never move; adults with RR > 8 and missing/unreliable RR keep their exact old wording"""
        a = C.assess(75, 0, 40, 60, 80); self.assertIn("normal", a.primary_diagnosis.lower())
        self.assertIn("normal", C.assess(75, 7, 40, 60, 80, rr_confidence=10).primary_diagnosis.lower()); self.assertIn("normal", C.assess(75, 9, 40, 60, 80).primary_diagnosis.lower())
        for hr, rr in itertools.product((40, 60, 80, 101, 130), (6, 8, 9, 15, 25)):
            x = C.assess(hr, rr, 40, 60, 80); y = C.assess(hr, max(rr, 9), 40, 60, 80); self.assertEqual((x.esi_level, x.priority_score, x.is_shock), (y.esi_level, y.priority_score, y.is_shock))
if __name__ == "__main__": unittest.main()
