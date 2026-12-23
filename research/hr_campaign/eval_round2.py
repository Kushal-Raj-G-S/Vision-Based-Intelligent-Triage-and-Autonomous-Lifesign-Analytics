import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import *
O = json.load(open(R/"dataset/cache/hr_tracker2_oof.json")); ids = sorted(RS); t, ship, sub, ver, cond = info(ids); report("SHIPPED", ship, ids); a, b = (np.array([O[i][k] for i in ids]) for k in ("C2", "C2b")); report("C2 whole-face tracker", a, ids); report("C2b three views", b, ids)
w = b if np.abs(b-t).mean() < np.abs(a-t).mean() else a; report("C3 mean(shipped, tracker2)", (ship+w)/2, ids); report("constant", np.full(len(t), np.median(t)), ids)
print("\nby subset: shipped -> C2b -> C3, C3 change with 95% CI over people")
c3 = (ship+w)/2
for n, m in (("verified reference", ver), ("unverified reference", ~ver), ("UBFC-rPPG (at rest)", cond == "rppg"), ("UBFC-Phys", cond != "rppg")):
    q = lambda e: metrics(e[m], t[m], 5, 20); d = paired(c3[m], ship[m], t[m], sub[m], 10000); d2 = paired(b[m], ship[m], t[m], sub[m], 10000)
    print(f"{n:22s} n={m.sum():3d}  MAE {q(ship)['MAE']:.2f} -> {q(b)['MAE']:.2f} -> {q(c3)['MAE']:.2f} | RMSE {q(ship)['RMSE']:.2f} -> {q(c3)['RMSE']:.2f} | C3 {d[0]:+.2f} [{d[1]:+.2f},{d[2]:+.2f}] | C2b {d2[0]:+.2f} [{d2[1]:+.2f},{d2[2]:+.2f}]")
