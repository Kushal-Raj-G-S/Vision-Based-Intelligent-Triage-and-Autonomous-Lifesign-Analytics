"""Cut-off table for models/hr_trust.json: 95th percentile of no-pulse (wall) agreement after so many cycles (30 = 1 s), fold models.
  venv/Scripts/python.exe research/hr_trust/levels.py steady dataset/cache/final_steady/hr_trust.json"""
import sys, io, json, contextlib
with contextlib.redirect_stdout(io.StringIO()): import score as S
import numpy as np
arm, out = sys.argv[1:3]; L = []
for c in (600, 900, 1200, 1800, 2700, 5400):
    a = S.arm(f"feat_{arm}", c); w = np.array([S.agree(*v) for v in a["wall:"].values()]); g = np.array([S.agree(*a[""][i]) for i in S.ids]); e = np.abs(np.array([S.ans(*a[""][i]) for i in S.ids])-S.t); th = float(np.percentile(w, 95)); s = g >= th; L.append([c, th])
    print(f"{c/30:5.0f} s: cut-off {th:4.1f}% | real sessions shown {100*s.mean():3.0f}%, error shown {np.nanmean(e[s]):.2f}, hidden {np.nanmean(e[~s]):.2f}")
v = np.minimum.accumulate([x[1] for x in L]); json.dump({"tol_bpm": 6.0, "levels": [[c, round(float(t), 1)] for (c, _), t in zip(L, v)], "note": f"95th percentile of agreement on 125 wall traces without a pulse, colour '{arm}', research/hr_trust/levels.py"}, open(out, "w"), indent=1); print(open(out).read())
