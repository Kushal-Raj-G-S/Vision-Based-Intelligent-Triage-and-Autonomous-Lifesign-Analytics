import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hr_select import *
if __name__ == "__main__":
    D = pickle.load(open(R/"dataset/cache/hr_sel_dev.pkl", "rb")); P = pickle.load(open(R/"dataset/cache/hr_sel_P.pkl", "rb")); ids = sorted(P); t, ship, sub, ver, cond = info(ids); e = np.array([decode(D[i][0], D[i][1], P[i])["argmed"] for i in ids])
    print("session           cond   truth  refSpectral refQ  verified | new  ship  classical  sel  trk")
    for j in np.argsort(-np.maximum(np.abs(e-t), np.abs(ship-t)))[:16]:
        i = ids[j]; a = AU.get(i, {}); print(f"{i:18s}{cond[j]:7s}{t[j]:6.0f} {float(a.get('spectral', np.nan)):8.0f} {float(a.get('quality', np.nan)):6.2f}   {str(bool(ver[j])):6s} | {e[j]:4.0f} {ship[j]:5.0f} {f(RS[i],'classical'):6.0f} {f(RS[i],'selector_argmax'):6.0f} {f(D4[i],'oof'):5.0f}")
    b = np.abs(e-t) > 10; print("new >10 off: unverified %d, verified %d" % ((b & ~ver).sum(), (b & ver).sum()))
