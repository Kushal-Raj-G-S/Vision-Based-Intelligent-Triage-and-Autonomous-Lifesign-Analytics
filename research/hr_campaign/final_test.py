"""ONE-SHOT HR final test (30 sessions, 18 people). Refuses to run twice."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snap import *
OUT = R/"research/campaign/FINAL_A.json"
if __name__ == "__main__":
    if OUT.exists(): sys.exit("final test already used")
    q = np.load(R/"dataset/cache/hr_h6.npz"); dv = list(q["ids"]); D = pickle.load(open(R/"dataset/cache/hr_sel_dev.pkl", "rb")); te = json.load(open(R/"research/campaign/splits.json"))["hr_test_sessions"]
    snd = np.array([snap(load(i), s, 6, 300) for i, s in zip(dv, q["ship"])]); base = (snd+q["ship"])/2; cs = [*np.arange(.3, .95, .05), 9.]; c = min(cs, key=lambda c: np.abs(np.where(q["cf"] > c, (base+q["new"])/2, base)-q["t"]).mean()); print("gate c = %.2f" % c)
    with Pool(12) as p: E = dict(p.map(prep, te))
    ms = [fit(D, dv, s, None) for s in (0, 1)]; t, ship, sub, ver, cond = info(te); P = {i: sum(m.predict_proba(E[i][2])[:, 1] for m in ms)/2 for i in te}
    new = np.array([decode(E[i][0], E[i][1], P[i])["argmed"] for i in te]); cf = np.array([conf(E[i][0], P[i]) for i in te]); b = (np.array([snap(load(i), s, 6, 300) for i, s in zip(te, ship)])+ship)/2; fin = np.where(cf > c, (b+new)/2, b)
    G = np.zeros(len(dv)); 
    for u in np.unique(q["sub"]): tr = q["sub"] != u; k = min(cs, key=lambda c: np.abs(np.where(q["cf"] > c, (base+q["new"])/2, base)-q["t"])[tr].mean()); G[~tr] = np.where(q["cf"] > k, (base+q["new"])/2, base)[~tr]
    cl = np.array([f(RS[i], "classical") for i in te]); M = {"FROZEN H6": fin, "SHIPPED": ship, "H3 selector alone": new, "classical": cl, "chrom_all W10": np.array([rules(load(i))["chrom_all W10 med"] for i in te]), "constant": np.full(len(te), np.median(q["t"]))}; res = {}
    M["mean of candidates"] = np.mean([M[k] for k in ("SHIPPED", "H3 selector alone", "classical", "chrom_all W10")], 0); M["median of candidates"] = np.median([M[k] for k in ("SHIPPED", "H3 selector alone", "classical", "chrom_all W10")], 0)
    for k, e in M.items(): report(k, e, te); res[k] = dict(metrics(e, t, 5, 20), ci=ci(e, t, sub), vs=paired(e, ship, t, sub, 10000), verified=np.abs(e-t)[ver].mean())
    A = np.r_[G, fin]; S = np.r_[q["ship"], ship]; TT = np.r_[q["t"], t]; SU = np.r_[q["sub"], sub]; print("DEV+TEST 125: new", fmt(metrics(A, TT, 5, 20))); print("              shipped", fmt(metrics(S, TT, 5, 20))); d = paired(A, S, TT, SU, 20000); print("  paired %+.3f [%+.3f, %+.3f]" % d)
    w = np.abs(A-TT)-np.abs(S-TT); I = np.r_[dv, te]; print("worse by >1:", [(str(I[j]), round(w[j], 1)) for j in np.argsort(-w) if w[j] > 1]); print("better by >1:", [(str(I[j]), round(w[j], 1)) for j in np.argsort(w) if w[j] < -1])
    json.dump(dict(res=res, pooled=d, all_new=metrics(A, TT, 5, 20), all_ship=metrics(S, TT, 5, 20), c=float(c)), open(OUT, "w"), default=float, indent=1)
