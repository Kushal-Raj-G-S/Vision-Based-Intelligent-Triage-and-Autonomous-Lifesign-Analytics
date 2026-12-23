import os, sys, unittest
from unittest import mock
os.environ.update(DATABASE_URL="", NVIDIA_API_KEY="", VITAL_POC="0")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); os.chdir(os.path.join(os.path.dirname(__file__), ".."))
import web, web.routes as routes
from core import rr_judge
class Judge(unittest.TestCase):
    def go(self, flag, age, rr=None):
        web.session.patient_age, web.session.poc_video_path = age, "x.mp4"; f = {"final_rr": rr}
        with mock.patch.dict(os.environ, VITAL_RR_JUDGE=flag), mock.patch.object(rr_judge, "estimate_video", return_value=(33.3, .8)): routes._child_chest_rr(f)
        return f["final_rr"]
    def test_off_by_default(self): os.environ.pop("VITAL_RR_JUDGE", None); self.assertFalse(rr_judge.enabled())
    def test_only_children_without_a_reading(self): self.assertEqual([self.go("0", 2), self.go("1", 2), self.go("1", 30), self.go("1", None), self.go("1", 2, 25.0)], [None, 33.3, None, None, 25.0])
if __name__ == "__main__": unittest.main()
