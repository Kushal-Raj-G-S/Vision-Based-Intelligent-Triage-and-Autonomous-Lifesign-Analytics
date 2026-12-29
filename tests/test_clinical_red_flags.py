"""What the patient says can raise the urgency (never lower it), and a pulse the app is not sure of is not scored as normal.
No camera, no database, no AI.  venv/Scripts/python.exe tests/test_clinical_red_flags.py"""
import os, sys, unittest
from unittest import mock
os.environ.update(DATABASE_URL="", NVIDIA_API_KEY="", API_KEY="", VITAL_POC="0", VITAL_RR_MOTION="0")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); os.chdir(os.path.join(os.path.dirname(__file__), ".."))
from core import clinical as C
import web, web.routes as routes
URGENT = {
    "chest pain": ["CHEST PAIN", "I have pain in my chest", "my chest is hurting since morning", "chest feels very tight", "tightness in the chest", "pressure on my chest", "I think I'm having a heart attack",
                   "I have no fever but chest pain", "No. Chest pain.", "no, chest pain", "I cannot sleep, chest pain", "I can not sleep because of chest pain", "No fever, chest pain since two days"],
    "trouble breathing": ["trouble breathing", "I can't breathe", "I can\u2019t breathe properly", "I cannot breathe", "difficulty in breathing", "shortness of breath", "short of breath", "breathing problem", "I am breathless", "not able to breathe", "it is hard to breathe", "I am choking"],
    "fainting or loss of consciousness": ["I fainted this morning", "he passed out", "I feel like fainting", "lost consciousness", "she collapsed", "I blacked out", "blackout"],
    "heavy bleeding": ["heavy bleeding", "bleeding a lot from my hand", "my leg is bleeding heavily", "vomiting blood", "coughing up blood", "too much blood", "the bleeding does not stop"],
    "possible stroke": ["my left side is numb", "weakness on the right side", "his face is drooping", "slurred speech", "I had a stroke"],
    "seizure": ["he had a seizure", "she is having fits", "convulsions"],
    "severe allergic reaction": ["my throat is swelling", "swollen tongue", "anaphylaxis"],
    "poisoning or overdose": ["took an overdose of tablets", "snake bite", "drank poison"],
    "risk of self-harm": ["I want to kill myself", "suicidal thoughts"]}
ORDINARY = ["", None, "I have fever and headache since 2 days", "headache", "stomach pain", "cough and cold", "back pain", "a check up", "my shoes don't fit", "it fits fine", "food poisoning", "no chest pain", "I don't have chest pain",
            "I don't have any chest pain", "without any chest pain, just a cold", "not having any trouble breathing", "small cut on my finger, little bleeding", "sore throat", "body pain", "chest cold", "skin rash", "knee swelling", "blood test", "blood pressure check", "I want to diet"]
class RedFlags(unittest.TestCase):
    def test_heard(self):
        for want, said in URGENT.items():
            for t in said:
                with self.subTest(t): self.assertIn(want, C.red_flags(t))
    def test_ordinary(self):
        for t in ORDINARY:
            with self.subTest(t): self.assertEqual(C.red_flags(t), [])
    def test_the_real_kiosk_run(self):                       # 28 Dec 2026: was level 5, "Vitals within normal physiological range"
        a = C.assess(86.4, 15.2, sqi=10, age_years=21, complaint="CHEST PAIN", hr_sure=False)
        self.assertEqual((a.esi_level, a.needs_manual_review, a.is_shock), (2, True, False)); self.assertIn("chest pain", a.primary_diagnosis); self.assertNotIn("86", a.narrative_context())
    def test_unsure_pulse_is_not_normal(self):
        a = C.assess(86.4, 15.2, sqi=10, hr_sure=False); self.assertEqual((a.esi_level, a.needs_manual_review, a.priority_score), (3, True, 50)); self.assertIn("not measured", a.primary_diagnosis)
    def test_never_less_urgent(self):
        for age in (None, 0.1, 5, 40):
            for hr in range(0, 200, 10):
                for rr in range(0, 48, 4):
                    v = C.assess(hr, rr, age_years=age); f = C.assess(hr, rr, age_years=age, complaint="chest pain")
                    self.assertLessEqual(f.esi_level, min(2, v.esi_level)); self.assertGreaterEqual(f.priority_score, v.priority_score); self.assertEqual(f.is_shock, v.is_shock); self.assertTrue(f.needs_manual_review)
    def test_without_the_rules_nothing_changed(self):
        for hr in range(0, 200, 7):
            for rr in range(0, 48, 3):
                self.assertEqual(C.assess(hr, rr, 30, 60, 80, 90).to_dict(), C.assess_vitals(hr, rr, 30, 60, 80, 90).to_dict()); self.assertEqual(C.assess(hr, rr, complaint="headache").to_dict(), C.assess_vitals(hr, rr).to_dict())
    def test_through_the_app(self):                          # the kiosk's own request; saving is refused, so nothing is stored and no AI runs
        kept = {}; v = dict(success=True, bpm=86.4, rr=15.2, sqi=10, hr_sure=False, hr_checking=False, rr_confidence=80)
        with mock.patch("agents.tools.get_vitals_dict", return_value=v), mock.patch.object(routes, "save_new_patient", side_effect=lambda r: kept.update(r) or False):
            r = web.app.test_client().post("/api/triage_run", json=dict(source="live", fast=True, patient_name="T", age=21, sex="male", complaint="CHEST PAIN")).get_json()
        self.assertEqual((r["clinical_assessment"]["esi_level"], kept["esi_level"], kept["heart_rate"]), (2, 2, None)); self.assertIn("chest pain", kept["triage_summary"])
if __name__ == "__main__": unittest.main(verbosity=1)
