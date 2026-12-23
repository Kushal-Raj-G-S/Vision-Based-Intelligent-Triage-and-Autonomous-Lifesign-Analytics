"""A5 learned judge: gradient-boosted trees choose among MEASURED spectral peaks (never output anything else)."""
import numpy as np
from scipy.signal import find_peaks
from rules import F, nrm, sharp, N
FB = 60*F
def aggs(v):
    """aggregate spectra, each normalised to max 1. All are averages of real tile spectra."""
    A = {}; S, SR, Sw = v["S"].astype(float), v["Sraw"].astype(float), v["Sw"].astype(float)
    for e in (0, 1, 2, 3): P = nrm(S, e); A[f"f{e}"] = (sharp(P)[:, None]**2*P).sum(0)
    for ax, s in (("y", slice(0, 16)), ("x", slice(16, 32)), ("i", slice(32, 48))): P = nrm(S[s], 2); A["f2"+ax] = (sharp(P)[:, None]**2*P).sum(0)
    P = nrm(SR, 1); A["raw1"] = (sharp(P)[:, None]**2*P).sum(0)
    wp = []
    for e in (1, 2):
        Pw = nrm(Sw, e); q = np.stack([sharp(p) for p in Pw]); L = (q[..., None]**2*Pw).sum(1); L /= L.sum(1, keepdims=True); A[f"w{e}"] = L.mean(0); A[f"wmed{e}"] = np.median(L, 0)+1e-9; wp.append(FB[L.argmax(1)])
    pc = [nrm(p[None].astype(float), 0)[0] for p, _, _ in v["pc"]]; A["pc"] = np.sum([sharp(p[None])[0]**2*p for p in pc], 0); A["pc0"] = pc[0]
    A["prod"] = np.exp(np.mean([np.log(A[k]/A[k].max()+1e-3) for k in ("f1", "f2", "w1", "w2", "pc")], 0))
    return {k: p/(p.max()+N) for k, p in A.items()}, wp
NAMES = None
def table(v, age):
    """-> candidate rates, feature matrix"""
    global NAMES
    A, wp = aggs(v); keys = sorted(A); C = []
    for k in keys:
        p = np.convolve(A[k], [.25, .5, .25], "same"); i, _ = find_peaks(p); i = i[np.argsort(-p[i])[:4]] if len(i) else np.array([p.argmax()]); C += list(FB[i])
    C = np.sort(np.array(C)); m = [[C[0]]]
    for c in C[1:]: (m[-1].append(c) if c-np.mean(m[-1]) < 1.5 else m.append([c]))
    cand = np.array([np.mean(x) for x in m]); votes = np.array([len(x) for x in m]); at = lambda p, f: np.interp(f, FB, p, left=0, right=0)
    tiles = FB[nrm(v["S"].astype(float), 2).argmax(1)]; tq = sharp(nrm(v["S"].astype(float), 2)); t1 = FB[nrm(v["S"].astype(float), 1).argmax(1)]; tr = FB[nrm(v["SR"] if "SR" in v else v["Sraw"].astype(float), 2).argmax(1)]
    X, nm = [], ["rate", "age", "rate_minus_age_prior", "votes", "n_cand"]
    for c, n in zip(cand, votes):
        r = [c, age, c-(45-0.35*age), n, len(cand)]
        for k in keys: r += [at(A[k], c)]
        for k in ("f1", "f2", "w2", "pc"): r += [at(A[k], c/2), at(A[k], 2*c), at(A[k], c*1.5), at(A[k], c/3)]
        for z, w in ((tiles, tq), (t1, tq), (tr, np.ones_like(tr))): b = np.abs(z-c) < 2.5; r += [b.mean(), w[b].sum()/(w.sum()+N)]
        for ax in range(3): r.append((np.abs(tiles[16*ax:16*ax+16]-c) < 2.5).mean())
        for w in wp: r += [(np.abs(w-c) < 3).mean(), abs(np.median(w)-c)]
        r += [abs(v["ship"]-c), abs(v["best"]-c)]
        X.append(r)
    if NAMES is None: NAMES = nm+keys+[f"{k}@{h}" for k in ("f1", "f2", "w2", "pc") for h in ("half", "dbl", "x1.5", "third")]+["t2n", "t2q", "t1n", "t1q", "trn", "trq", "ny", "nx", "ni", "w1n", "w1d", "w2n", "w2d", "d_ship", "d_best"]
    return cand, np.array(X, float)
