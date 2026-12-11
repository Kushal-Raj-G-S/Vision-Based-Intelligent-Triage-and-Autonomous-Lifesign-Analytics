"""Rebuild proof-of-concept reports from what each run saved (no camera, no app needed).

    venv\\Scripts\\python.exe scripts\\poc_rebuild.py "poc/patients/<name>/<run>"     # one run
    venv\\Scripts\\python.exe scripts\\poc_rebuild.py --unfinished                     # every run left unfinished
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core import poc_jobs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--unfinished", action="store_true")
    a = ap.parse_args()
    if a.unfinished:
        n = poc_jobs.recover_unfinished()
        print(f"re-queued {n} unfinished run(s); building...")
        import threading
        for t in [t for t in threading.enumerate() if t.name == "poc-job"]:
            t.join()
    for r in a.runs:
        poc_jobs.rebuild(r)
        print("rebuilt:", os.path.join(r, "report.html"))


if __name__ == "__main__":
    main()
