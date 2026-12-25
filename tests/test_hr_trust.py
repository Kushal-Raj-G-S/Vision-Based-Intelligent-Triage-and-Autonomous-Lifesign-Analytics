"""A heart rate the models do not agree on must not be shown, and must force a manual check. Off without models/hr_trust.json.
Real engine and models, synthetic skin colour, no camera, no database.  venv/Scripts/python.exe tests/test_hr_trust.py"""
import json, os, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
os.environ.update(DATABASE_URL="", NVIDIA_API_KEY="", API_KEY="", VITAL_POC="0", VITAL_RR_MOTION="0", OMP_NUM_THREADS="1"); os.environ.pop("VITAL_HR_TRUST", None)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); os.chdir(os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, web, web.routes as routes
from agents.tools import get_vitals_dict
from core import clinical, hr_ensemble as E
from core.rppg import AdvancedRPPG
LEVELS = {"tol_bpm": 6.0, "levels": [[300, 60.0], [900, 55.0]]}
def trust(text):
    with tempfile.TemporaryDirectory() as d: p = Path(d)/E.TRUST_FILE; p.write_text(text if isinstance(text, str) else json.dumps(text)); return E.load_trust(p)
def skin(hr, seconds=24, seed=1):
    """per-frame R,G,B: pink noise, plus a pulse at `hr` (0 = no pulse at all)"""
    rng = np.random.default_rng(seed); n = seconds*30; t = np.arange(n)/30; f = np.fft.rfftfreq(n, 1/30); f[0] = f[1]; pink = lambda: (lambda x: x/x.std())(np.fft.irfft(np.fft.rfft(rng.normal(size=n))/np.sqrt(f), n))
    noise = .004*(.8*pink()[:, None]+.6*np.stack([pink() for _ in range(3)], 1)); ph = 2*np.pi*hr/60*t; p = np.sin(ph)+.35*np.sin(2*ph+.6)
    return np.array([134, 137, 123])*(1+noise+(.012 if hr else 0)*p[:, None]*np.array([.33, .77, .53]))
def measure(rgb):
    m = E.load_models(); m.trust = None; e = AdvancedRPPG(fps=30, window_size=300); e.capture_spectra = True; s = E.HREnsembleSession(m, 30, 300, threaded=False)
    for c in rgb: e.add_frame(tuple(c), motion_delta=0.0); s.feed(tuple(c), 0.0, e.process_ppg_signal())
    return s
class Trust(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.ses = {"pulse": measure(skin(75)), "noise": measure(skin(0))}
    def setUp(self):
        for s in self.ses.values(): s.models.trust = None; s._sure = None
        web.session.reset() if hasattr(web.session, "reset") else None
    def use(self, k, t=LEVELS): s = self.ses[k]; s.models.trust = trust(t) if t else None; s._sure = None; return s
    def display(self, s, bpm=90, **kw):
        with mock.patch.object(web.session, "hr_ensemble", s): web.session.metrics = dict(bpm=bpm, status="OK", classification="NORMAL", hrv=40, stress_index=50, warnings=["x"], sqi=80, confidence=80); routes._hide_unsure_hr(bpm, **kw); return dict(web.session.metrics)
    def triage(self, s):
        with mock.patch.object(web.session, "hr_ensemble", s), mock.patch.object(web.session, "live_fps", 30.0): web.session.bpm_history = [90.0]*20; web.session.metrics = dict(bpm=90, status="OK", sqi=80, confidence=80, rr=0); v = get_vitals_dict("live")
        self.assertTrue(v["success"], v.get("error")); return v, clinical.assess(hr=v["bpm"], rr=0, sqi=v["sqi"])
    def test_repo_ships_it_off_or_valid(self): p = E.MODEL_DIR/E.TRUST_FILE; self.assertTrue(not p.exists() or E.load_trust(p) is not None)
    def test_off_changes_nothing(self):
        for s in self.ses.values():
            e = s.estimate(); self.assertIsNone(e["sure"]); self.assertFalse(e["checking"]); m = self.display(s); self.assertEqual((m["bpm"], m["status"], m["warnings"], m["hrv"]), (90, "OK", ["x"], 40)); v, a = self.triage(s); self.assertEqual(v["sqi"], 80); self.assertFalse(a.needs_manual_review)
    def test_number_is_never_altered(self):
        for k in self.ses: a = self.use(k, None).estimate(); b = self.use(k).estimate(); self.assertEqual({x: a[x] for x in ("bpm", "selector", "tracker", "n_selector")}, {x: b[x] for x in ("bpm", "selector", "tracker", "n_selector")})
    def test_strong_pulse_is_shown(self):
        s = self.use("pulse"); e = s.estimate(); self.assertTrue(e["sure"]); self.assertGreater(e["agreement"], 85); self.assertAlmostEqual(e["bpm"], 75, delta=2); m = self.display(s, 75); self.assertEqual((m["bpm"], m["status"]), (75, "OK")); self.assertFalse(self.triage(s)[1].needs_manual_review)
    def test_noise_shows_no_number_and_needs_a_person(self):
        s = self.use("noise"); e = s.estimate(); self.assertIs(e["sure"], False); self.assertTrue(40 < e["bpm"] < 180, "noise does look like a heart rate: that is the danger"); m = self.display(s, e["bpm"])
        self.assertEqual((m["bpm"], m["status"], m["classification"], m["hrv"], m["stress_index"]), (0, "WEAK_PULSE", "UNKNOWN", 0, 0)); self.assertEqual(m["bpm_unsure"], e["bpm"]); self.assertIn(routes.WEAK_PULSE, m["warnings"]); v, a = self.triage(s); self.assertIs(v["hr_sure"], False); self.assertTrue(a.needs_manual_review)
    def test_too_early_to_tell(self):
        s = self.use("pulse", {"tol_bpm": 6, "levels": [[5000, 50]]}); self.assertTrue(s.estimate()["checking"]); m = self.display(s, 75); self.assertEqual((m["bpm"], m["status"]), (0, "CHECKING")); self.assertTrue(self.triage(s)[1].needs_manual_review)
    def test_video_end_keeps_its_status(self): m = self.display(self.use("noise"), 90, ended=True); self.assertEqual((m["bpm"], m["status"], m["bpm_unsure"]), (0, "OK", 90))
    def test_summary_card_hides_it_too(self):
        for status, bpm, want in (("WEAK_PULSE", 0, None), ("OK", 72, 72.0)):
            web.session.bpm_history = [72.0]*30; web.session.metrics = dict(bpm=bpm, status=status, classification="UNKNOWN" if not bpm else "NORMAL", confidence=50, rr=15, hrv=0, stress_index=0)
            r = web.app.test_client().post("/api/generate_report").get_json()["report"]; self.assertEqual(r["vitals"]["heart_rate_avg"], want); self.assertEqual("scan again" in r["clinical_summary"], not bpm)
        web.session.last_compiled_report = None
    def test_no_flicker(self):
        s = self.use("pulse"); need = float(np.interp(len(s.h["bpm"]), [300, 900], [60, 55])); self.assertIs(s._verdict(need-1)[0], False); self.assertIs(s._verdict(need+1)[0], False); self.assertTrue(s._verdict(need+4)[0]); self.assertTrue(s._verdict(need+1)[0]); self.assertIs(s._verdict(need-1)[0], False)
    def test_broken_file_means_off(self):
        for t in ("", "{}", "not json", {"tol_bpm": 6, "levels": []}, {"tol_bpm": 6, "levels": [[900, 50], [300, 60]]}, {"tol_bpm": 6, "levels": [[300, 160]]}): self.assertIsNone(trust(t), t)
        with mock.patch.dict(os.environ, VITAL_HR_TRUST="0"): self.assertIsNone(trust(LEVELS))
if __name__ == "__main__": unittest.main()
