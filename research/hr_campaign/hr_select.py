"""Learned candidate selector over the face-grid spectra. Chooses among MEASURED peaks per second, then a session aggregate."""
import sys, pickle, json
from multiprocessing import Pool
import numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import *
from sklearn.ensemble import HistGradientBoostingClassifier as HC
K = ["pos_all", "chrom_all", "pos_fore", "chrom_cheek", "pos_cells", "chrom_cells", "green_cells", "posreg_cells"]; KI = [SIG.index(k) for k in K]
def smooth(x, n):                                                    # causal-symmetric box over time
    c = np.cumsum(np.concatenate([np.zeros((1,)+x.shape[1:]), x]), 0); a = np.maximum(np.arange(len(x))-n, 0); b = np.minimum(np.arange(len(x))+n+1, len(x)); return (c[b]-c[a])/(b-a)[:, None]
UNTRUST = float(os.environ.get("HR_UNTRUST", "1"))                      # training weight where the reference contradicts itself
OLD = os.environ.get("HR_OLD", "0") == "1"                              # also use the app's existing 3-patch CHROM/POS spectra
def with_old(i, z):
    """append the 3-patch spectra (10 s buffer ENDING at t) as two more signals on the same window centres"""
    q = np.load(R/f"dataset/cache/feat/{i}.npz"); T = len(z["S300"]); k = np.clip(np.searchsorted(q["t"], np.arange(T)+10.0), 0, len(q["t"])-1); A = np.stack([q["chrom_spec"][k], q["pos_spec"][k]], 1)
    z["old"] = A/(A.max(-1, keepdims=True)+1e-12); return z
def feats(z, hop=2):
    """rows for every hop-th second: (time index, candidate bpm, X)"""
    S = z["S300"][:, KI]/(z["S300"][:, KI].max(-1, keepdims=True)+1e-12); Q = z["Q300"][:, KI]; T = len(S)
    if "old" in z: S = np.concatenate([S, z["old"]], 1)
    if "S600" in z: L = z["S600"][:, KI]/(z["S600"][:, KI].max(-1, keepdims=True)+1e-12); ix = np.clip(np.arange(T)-5, 0, len(L)-1); L = L[ix]
    else: L = S[:, :len(KI)]
    if "old" in z: L = np.concatenate([L, np.stack([smooth(z["old"][:, j], 5) for j in (0, 1)], 1)], 1)
    g = np.exp(np.log(S+.02).mean(1)); g /= g.max(-1, keepdims=True); l = np.exp(np.log(L+.02).mean(1)); l /= l.max(-1, keepdims=True); pc = S[:, :2].mean(1)
    n5, n15, al = smooth(g, 5), smooth(g, 15), np.repeat(g.mean(0)[None], T, 0); pa = np.repeat(pc.mean(0)[None], T, 0); norm = lambda x: x/x.max(-1, keepdims=True); n5, n15, al, pa = map(norm, (n5, n15, al, pa)); maps = [g, l, n5, n15, al, pa, norm(smooth(pc, 15))]
    top = B[S.argmax(-1)]; med = np.median(top, 0); rows, tt, cc = [], [], []
    for t in range(0, T, hop):
        c = []
        for p, k in ((g[t], 4), (l[t], 3), (n15[t], 3), (al[t], 3), (S[t, 0], 3), (S[t, 1], 3), (L[t, 0], 2), (S[t, 4], 2))+(((S[t, 8], 3), (S[t, 9], 2)) if S.shape[1] > 8 else ()):
            i, _ = find_peaks(p); i = i[np.argsort(-p[i])[:k]] if len(i) else np.array([p.argmax()]); c += list(i)
        c = sorted(set(int(x) for x in c)); m = [[c[0]]]
        for x in c[1:]: (m[-1].append(x) if x-m[-1][-1] <= 1 else m.append([x]))
        for grp in m:
            i = max(grp, key=lambda j: g[t, j]+n15[t, j]); b = B[i]; at = lambda p, h: p[int(np.clip(round((b*h/60-.7)/.02), 0, 115))] if 42 <= b*h <= 180 else 0.0
            r = [b, len(grp), len(m)]+[p[t, i] for p in maps]+list(S[t, :, i])+list(L[t, :, i])+list(Q[t])
            for p in (g, n15, al, pa): r += [at(p[t], .5), at(p[t], 2), at(p[t], 1.5), at(p[t], 2/3)]
            r += [(np.abs(top[t]-b) < 4).mean(), (np.abs(med-b) < 4).mean(), (np.abs(top[max(0, t-10):t+11]-b) < 4).mean(), (np.abs(top-b) < 4).mean(), top[t].std()]
            rows.append(r); tt.append(t); cc.append(b)
    return np.array(tt), np.array(cc), np.array(rows, np.float32)
KEY = os.environ.get("HR_KEY", "haar")
def prep(i):
    z = load(i, KEY); z = with_old(i, z) if OLD else z; t, c, X = feats(z); return i, (t, c, X, z["gt300"][t])
def decode(t, c, p):
    """session answers from candidate probabilities: argmax median; probability-mass peak; Viterbi median"""
    u = np.unique(t); pick = np.array([c[t == k][np.argmax(p[t == k])] for k in u]); w = np.array([p[t == k].max() for k in u]); mass = np.zeros(116)
    for b, q in zip(c, p): mass += q*np.exp(-.5*((B-b)/2.5)**2)
    o = np.argsort(pick); cw = np.cumsum(w[o]); wm = pick[o][np.searchsorted(cw, cw[-1]/2)]
    E = np.full((len(u), 116), 1e-3); idx = {k: j for j, k in enumerate(u)}
    for k, b, q in zip(t, c, p):
        j = int(round((b/60-.7)/.02)); E[idx[k], max(0, j-1):j+2] = np.maximum(E[idx[k], max(0, j-1):j+2], q)
    L = np.log(E); J = -0.12*np.abs(np.subtract.outer(np.arange(116), np.arange(116))); d = L[0]; bk = []
    for e in L[1:]: m = d[:, None]+J; a = m.argmax(0); bk.append(a); d = m[a, np.arange(116)]+e
    k = int(d.argmax()); path = [k]
    for a in bk[::-1]: k = int(a[k]); path.append(k)
    return dict(argmed=iqm(pick), wmed=wm, mass=B[mass.argmax()], vit=np.median(B[path]))
def fit(D, ids, seed, sub, depth=4, it=200):
    X = np.concatenate([D[i][2] for i in ids]); y = np.concatenate([np.abs(D[i][1]-D[i][3]) <= 4 for i in ids]).astype(int); w = np.concatenate([np.full(len(D[i][1]), 1/len(D[i][1])) for i in ids]); 
    if UNTRUST < 1: Z = np.load(R/"dataset/cache/ref_trust.npz"); tr = np.concatenate([Z[i][np.minimum(D[i][0]+5, len(Z[i])-1)] for i in ids]); w = w*np.where(tr > 0, 1., UNTRUST)
    w /= w.mean()
    return HC(max_depth=depth, max_iter=it, learning_rate=.06, min_samples_leaf=200, l2_regularization=5., max_features=.3, random_state=seed).fit(X, y, sample_weight=w)
def job(a):
    te, tr, s, kw = a; D = pickle.load(open(str(R/"dataset/cache/hr_sel_dev%s.pkl") % (("_old" if OLD else "")+("_mp" if KEY == "mp" else "")), "rb")); m = fit(D, tr, s, None, **kw); return {i: m.predict_proba(D[i][2])[:, 1] for i in te}
def cv(ids, seeds=2, folds=6, **kw):
    sub = info(ids)[2]; u = np.unique(sub); J = []
    for s in range(seeds):
        f = dict(zip(u, np.random.default_rng(s).permutation(len(u)) % folds)); J += [([i for i, q in zip(ids, sub) if f[q] == k], [i for i, q in zip(ids, sub) if f[q] != k], s, kw) for k in range(folds)]
    P = {i: 0 for i in ids}
    with Pool(12) as p:
        for r in p.imap_unordered(job, J):
            for i, v in r.items(): P[i] = P[i]+v/seeds
    return P
if __name__ == "__main__":
    ids = dev()
    with Pool(12) as p: D = dict(p.map(prep, ids))
    pickle.dump(D, open(str(R/"dataset/cache/hr_sel_dev%s.pkl") % (("_old" if OLD else "")+("_mp" if KEY == "mp" else "")), "wb")); t, ship, sub, ver, cond = info(ids); print(len(ids), "sessions")
    orc = np.mean([np.mean([np.abs(D[i][1][D[i][0] == k]-D[i][3][D[i][0] == k]).min() <= 4 for k in np.unique(D[i][0])]) for i in ids]); print("candidate recall within 4 BPM: %.0f%%" % (100*orc)); report("SHIPPED", ship, ids)
    P = cv(ids); pickle.dump(P, open(R/("dataset/cache/hr_sel_P%s.pkl" % (("_old" if OLD else "")+("_mp" if KEY == "mp" else ""))), "wb")); A = [decode(D[i][0], D[i][1], P[i]) for i in ids]
    for k in A[0]: report("H3 "+k, [a[k] for a in A], ids)
    for k in A[0]: report("H4 mean ship+"+k, (np.array([a[k] for a in A])+ship)/2, ids)
