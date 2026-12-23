"""Freeze the FINAL TEST splits (by subject, fixed seed). Run once; refuses to overwrite."""
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); import hr_data
R = Path(__file__).resolve().parent.parent; OUT = R / "research/campaign/splits.json"
if OUT.exists(): sys.exit("splits.json exists - frozen")
rng = np.random.default_rng(20261223)
S = hr_data.discover(); by = {}
for s in S: by.setdefault(s["dataset"], set()).add(s["subject"])
hr_test = []
for d in sorted(by):
    u = sorted(by[d]); hr_test += [str(x) for x in rng.permutation(u)[:round(len(u) * 0.25)]]
t = pd.read_stata(R / "dataset/rr_video/peds_bd/Data Respiratory Rate Counting from Video Recording.dta")
have = {f[:-7] for f in os.listdir(R / "dataset/cache/peds_motion")}
names = t.filename.astype(str)
out = dict(seed=20261223, hr_test_subjects=sorted(hr_test),
           hr_test_sessions=sorted(s["id"] for s in S if s["subject"] in hr_test),
           hr_dev_sessions=sorted(s["id"] for s in S if s["subject"] not in hr_test),
           peds_test=sorted(n for n in names if n not in have), peds_dev=sorted(n for n in names if n in have))
OUT.write_text(json.dumps(out, indent=1))
print({k: len(v) for k, v in out.items() if k != "seed"}); print(sorted(hr_test))
