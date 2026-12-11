"""Run this before the demo (with both servers started): checks that every library loads and every service answers.

    venv\\Scripts\\python.exe scripts\\demo_check.py

Windows Smart App Control checks unsigned library files online the first time and can block one temporarily, so this
retries each import a few times. Needs internet (database, AI wording, chat).
"""
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEEDED = ["numpy", "cv2", "scipy.signal", "scipy.interpolate", "scipy.stats", "matplotlib.pyplot", "psycopg2", "crewai",
          "core.rppg", "core.rr_motion", "core.hr_ensemble", "core.poc_report"]
URLS = [("backend", "http://localhost:5002/status"), ("dashboard", "http://localhost:3000"),
        ("database (queue)", "http://localhost:5002/api/triage_queue"), ("cameras", "http://localhost:5002/api/cameras")]


def main():
    bad = 0
    for mod in NEEDED:
        for attempt in range(4):
            p = subprocess.run([sys.executable, "-c", f"import {mod}"], cwd=ROOT, capture_output=True, text=True)
            if p.returncode == 0:
                break
        ok = p.returncode == 0
        bad += not ok
        print(f"  {'OK  ' if ok else 'FAIL'} library {mod}" + ("" if ok else f"  -> {p.stderr.strip().splitlines()[-1][:120]}"))
    for name, url in URLS:
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                body = r.read(400)
            ok = r.status == 200
        except Exception as exc:                                       # noqa: BLE001
            ok, body = False, str(exc).encode()
        bad += not ok
        print(f"  {'OK  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  -> {body[:120]!r}"))
    print("\nREADY FOR DEMO" if not bad else f"\n{bad} PROBLEM(S) - fix these before the demo")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
