"""Sample patients for a demo, so the visitor does not walk into an empty waiting room.
  venv/Scripts/python.exe tools/demo_queue.py start    today's leftover patients -> 'seen', then 9 sample patients join today's queue (2 of them with a real report)
  venv/Scripts/python.exe tools/demo_queue.py clear    removes the sample patients again (only rows made by this script)
  venv/Scripts/python.exe tools/demo_queue.py show     prints the queue
Tokens restart every day, so run 'start' on the day of the demo. Levels come from core/clinical.py, like for every real patient."""
import importlib.util, sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from dotenv import load_dotenv; load_dotenv(R/".env")
from core import clinical
s = importlib.util.spec_from_file_location("neon_db", R/"web/neon_db.py"); db = importlib.util.module_from_spec(s); s.loader.exec_module(db)      # not 'import web': that would open the camera
# name, age, sex, complaint, heart rate, breathing rate, minutes ago, status
P = [("Ramesh Kumar", 58, "male", "Chest tightness and sweating", 96, 21, 52, "called"), ("Lakshmi Devi", 64, "female", "Trouble breathing since morning", 94, 23, 41, "waiting"),
     ("Arjun Shetty", 34, "male", "High fever and body pain", 112, 19, 47, "waiting"), ("Fatima Begum", 39, "female", "Vomiting and stomach pain", 106, 18, 33, "waiting"),
     ("Priya Nair", 27, "female", "Twisted ankle", 78, 15, 38, "waiting"), ("Suresh Gowda", 45, "male", "Back pain for a week", 74, 14, 25, "waiting"), ("Naveen Rao", 22, "male", "Cough and cold", 72, 15, 12, "waiting")]
# Two people from the UBFC-rPPG videos with normal readings: their Report button opens the real report of that video. name, complaint, folder, minutes ago
PROOF = [("Volunteer 1 (video)", "Routine check", "poc/patients/Volunteer 1 (video)/proof", 29), ("Volunteer 2 (video)", "Routine check", "poc/patients/Volunteer 2 (video)/proof", 18)]
DEMO, day = "left(id, 5) = 'demo-' AND video_path = 'demo'", time.strftime("%Y-%m-%d")
def sql(q, a=()):
    def f(c):
        with c.cursor() as k: k.execute(q, a or None); return k.fetchall() if k.description else k.rowcount
    return db._run(f)
def clear(): return sql(f"DELETE FROM triage_records WHERE {DEMO}")
def show():
    w = db.get_waiting_patients(); w.sort(key=lambda p: (p["status"] != "called", p["esi_level"], -(p["priority_score"] or 0), p["token_seq"])); [print(f"  {i}. {p['token']}  level {p['esi_level']}  {p['status']}") for i, p in enumerate(w, 1)] or print("  nobody waiting")
cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
if cmd == "start":
    print("old sample patients removed:", clear()); print("leftover patients of today marked as seen:", sql("UPDATE triage_records SET status = 'seen' WHERE token IS NOT NULL AND COALESCE(status, 'waiting') IN ('waiting', 'called') AND timestamp LIKE %s", (day+"%",)))
    midnight = time.mktime(time.strptime(day, "%Y-%m-%d"))
    from core import poc_jobs; import json; L = [(*p, None) for p in P]
    for n, c, run, ago in PROOF:
        if not (R/run/"report.html").exists(): print("  report missing, skipped:", n); continue
        d = json.loads((R/run/"result.json").read_text(encoding="utf-8")); assert d["hr_sure"]; L.append((n, None, None, c, round(float(d["ensemble"]), 1), round(float(d["rr_motion"]), 1), ago, "waiting", R/run))
    for i, (n, age, sex, c, hr, rr, ago, st, run) in enumerate(sorted(L, key=lambda p: -p[6]), 1):
        a = clinical.assess(hr=hr, rr=rr, hrv=38.0, stress_index=95.0, sqi=88.0, rr_confidence=85.0, age_years=age, complaint=c, hr_sure=True); why = f"{a.primary_diagnosis}. " + "; ".join(a.reasoning)
        r = dict(id=f"demo-{day}-{i}", name=n, video_path="demo", timestamp=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(max(midnight+i, time.time()-60*ago))), esi_level=a.esi_level, priority_score=a.priority_score, primary_diagnosis=a.primary_diagnosis, is_shock=a.is_shock,
                 triage_summary=why, agent_output=why, heart_rate=float(hr), respiration=float(rr), hrv=38.0, stress_index=95.0, age=age, sex=sex, complaint=c, status=st); db.save_new_patient(r)
        if st != "waiting": db.set_patient_status(r["id"], st)
        if run: poc_jobs.link_record(r["id"], run)
elif cmd == "clear": print("sample patients removed:", clear())
show()
