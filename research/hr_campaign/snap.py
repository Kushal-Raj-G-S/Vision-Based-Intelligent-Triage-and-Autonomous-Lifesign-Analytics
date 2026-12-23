import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hr_select import *
def snap(z, x, Rb, W=600, sig=(0, 1), min_rel=0.0):
    """median over windows of the sub-bin peak nearest-and-strongest within Rb BPM of x"""
    if f"S{W}" not in z: W = 300
    S = z[f"S{W}"][:, list(sig)]; P = (S/(S.max(-1, keepdims=True)+1e-12)).mean(1); m = np.abs(B-x) <= Rb; v, w = [], []
    for p in P:
        k = np.where(m)[0]; j = k[np.argmax(p[k])]
        if 0 < j < 115 and p[j] >= p[j-1] and p[j] >= p[j+1]: a, b, c = p[j-1], p[j], p[j+1]; v.append(B[j]+1.2*0.5*(a-c)/(a-2*b+c-1e-12)); w.append(p[j])
    if len(v) < 3: return x
    v, w = np.array(v), np.array(w); o = np.argsort(v); c = np.cumsum(w[o]); return v[o][np.searchsorted(c, c[-1]/2)]
def conf(t, p): u = np.unique(t); return np.mean([p[t == k].max() for k in u])
if __name__ == "__main__":
    ids = dev(); t, ship, sub, ver, cond = info(ids); Z = {i: load(i) for i in ids}; D = pickle.load(open(R/"dataset/cache/hr_sel_dev.pkl", "rb")); P = pickle.load(open(R/"dataset/cache/hr_sel_P.pkl", "rb"))
    report("SHIPPED", ship, ids); S = {}
    for W in (300, 600):
        for Rb in (4, 6, 8, 10):
            e = np.array([snap(Z[i], s, Rb, W) for i, s in zip(ids, ship)]); S[W, Rb] = e; report(f"H5 snap W{W//30} R{Rb}", e, ids); report(f"H5 mean W{W//30} R{Rb}", (e+ship)/2, ids)
    new = np.array([decode(D[i][0], D[i][1], P[i])["argmed"] for i in ids]); cf = np.array([conf(D[i][0], P[i]) for i in ids]); print("conf vs |err| corr %.2f; conf verified %.2f unverified %.2f" % (np.corrcoef(cf, np.abs(new-t))[0, 1], cf[ver].mean(), cf[~ver].mean()))
    np.savez(R/"dataset/cache/hr_h6.npz", ids=ids, new=new, cf=cf, ship=ship, t=t, sub=sub)
    for nm, base in (("ship", ship), ("snap10s R6 mean", (S[300, 6]+ship)/2)):
        G = {c: np.where(cf > c, (base+new)/2, base) for c in np.arange(.3, .95, .05)}; G[9.] = base; e = np.zeros(len(t))
        for u in np.unique(sub): tr = sub != u; c = min(G, key=lambda c: np.abs(G[c]-t)[tr].mean()); e[~tr] = G[c][~tr]
        report(f"H6 gate on {nm} (LOSO c)", e, ids); G2 = {c: np.where(cf > c, new, base) for c in np.arange(.3, .95, .05)}; G2[9.] = base; e = np.zeros(len(t))
        for u in np.unique(sub): tr = sub != u; c = min(G2, key=lambda c: np.abs(G2[c]-t)[tr].mean()); e[~tr] = G2[c][~tr]
        report(f"H6 switch on {nm} (LOSO c)", e, ids)
