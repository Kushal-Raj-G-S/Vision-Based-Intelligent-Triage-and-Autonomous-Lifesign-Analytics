import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import *
O = json.load(open(R/"dataset/cache/hr_tracker2_oof.json")); ids = sorted(RS); t, ship, sub, ver, cond = info(ids); report("SHIPPED", ship, ids); a, b = (np.array([O[i][k] for i in ids]) for k in ("C2", "C2b")); report("C2 whole-face tracker", a, ids); report("C2b three views", b, ids)
w = b if np.abs(b-t).mean() < np.abs(a-t).mean() else a; report("C3 mean(shipped, tracker2)", (ship+w)/2, ids); report("constant", np.full(len(t), np.median(t)), ids)
