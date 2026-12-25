"""PREREG_D, D1 and D2: score the three colour versions, then the "not sure" rule.  venv/Scripts/python.exe research/hr_trust/score.py"""
import sys, os, json; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hr_campaign"))
from lab import *
C = R/"dataset/cache"; ids = sorted(RS); t, ship, sub, ver, cond = info(ids); DEV = set(json.load(open(R/"research/campaign/splits.json"))["hr_dev_sessions"]); dv = np.array([i in DEV for i in ids])
u = np.unique(sub); FO = dict(zip(u, np.random.default_rng(11).permutation(len(u)) % 8)); fold = np.array([FO[s] for s in sub]); TOL = 6.0
def ans(s, k): v = [iqm(x) for x in (s, k) if len(x) >= 3]; return float(np.mean(v)) if v else np.nan
def agree(s, k):
    a = ans(s, k); v = [100*np.mean(np.abs(x-a) <= TOL) for x in (s, k) if len(x) >= 3]; return float(np.mean(v)) if v else 0.0
def arm(f, cyc=10**9):
    S, K = np.load(C/f"trust_sel_{f}.npz"), np.load(C/f"trust_trk_{f}.npz"); g = lambda Z, i: Z[i][0][Z[i][2] < cyc] if i in Z.files else np.zeros(0)
    return {p: {i: (g(S, p+i), g(K, p+i)) for i in ids if p+i in S.files} for p in ("", "wall:")}
A = {f: arm(f"feat_{f}") for f in ("paint", "clean", "steady")}; E = {f: np.array([ans(*A[f][""][i]) for i in ids]) for f in A}
print("D1  (all numbers: unseen people)"); report("shipped, original faces", ship, ids)
for f in A: report(f, E[f], ids)
print("dev-95 MAE", {f: round(float(np.abs(E[f]-t)[dv].mean()), 2) for f in A}); best = min(("clean", "steady"), key=lambda f: np.abs(E[f]-t)[dv].mean())
d = paired(E[best], E["paint"], t, sub, 10000); g = lambda e: int((np.abs(e-t) > 20).sum())
print(f"candidate = {best}: change vs painted {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}], misses >20: {g(E['paint'])} -> {g(E[best])}   D1", "PASS" if d[2] <= .30 and d[0] <= 0 and g(E[best]) <= g(E["paint"]) else "FAIL")
def trust(f, cyc=10**9, say=True):
    a = arm(f"feat_{f}", cyc); ag = np.array([agree(*a[""][i]) for i in ids]); e = np.abs(np.array([ans(*a[""][i]) for i in ids])-t); wi = [i for i in ids if i in a["wall:"]]; w = np.array([agree(*a["wall:"][i]) for i in wi]); wf = np.array([fold[ids.index(i)] for i in wi])
    th = np.array([np.percentile(w[wf != k], 95) for k in range(8)]); show = ag >= th[fold]; flagged = w < th[wf]; rng = np.random.default_rng(0); B = []
    for _ in range(5000):
        m = np.concatenate([np.flatnonzero(sub == s) for s in rng.choice(u, len(u))]); h = show[m]
        if h.any() and (~h).any(): B.append(e[m][~h].mean()-e[m][h].mean())
    lo, hi = np.percentile(B, [2.5, 97.5]); cov = show.mean(); ok = flagged.mean() >= .9 and lo > 0
    if say:
        print(f"D2 [{f}{'' if cyc > 1e8 else f', first {cyc} cycles'}] walls: answer {np.nanpercentile([ans(*a['wall:'][i]) for i in wi], [5, 50, 95]).round(0)} BPM, agreement median {np.median(w):.0f}% 95th {np.percentile(w, 95):.0f}% | real: agreement median {np.median(ag):.0f}%")
        print(f"   no-pulse walls flagged {100*flagged.mean():.0f}% | real sessions shown {100*cov:.0f}% | error shown {e[show].mean():.2f} (n={show.sum()}, >20: {(e[show] > 20).sum()}) hidden {e[~show].mean() if (~show).any() else float('nan'):.2f} (n={(~show).sum()}, >20: {(e[~show] > 20).sum()}) difference [{lo:+.2f}, {hi:+.2f}]   {'PASS' if ok and cov >= .6 else 'FAIL'}")
        print("   by agreement:", " | ".join(f"{a_}-{b_}%: n={((ag >= a_) & (ag < b_)).sum()} error {e[(ag >= a_) & (ag < b_)].mean() if ((ag >= a_) & (ag < b_)).any() else float('nan'):.1f}" for a_, b_ in ((0, 40), (40, 55), (55, 70), (70, 85), (85, 101))), f"| threshold on everyone {np.percentile(w, 95):.1f}%")
    return float(np.percentile(w, 95))
for f in A: trust(f)
print("\nsecondary, 90 s as in a live scan:"); trust(best, 2700)
