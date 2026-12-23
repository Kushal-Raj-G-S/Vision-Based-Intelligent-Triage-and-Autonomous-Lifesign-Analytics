"""A5 with sub-clip training and test-time agreement across sub-clips. Dev children only, 6-fold CV by child."""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import pickle, sys, json, itertools
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R/"scripts"), str(R/"research")]; import fullspeed; fullspeed.on()
from campaign_metrics import *
from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
def data(pk):
    D = {}
    for n, c, cand, X, ship, best, top in pickle.load(open(pk, "rb")): D.setdefault(n, {})[c] = (cand, X, ship, best, top)
    return D
def truth():
    t = pd.read_stata(R/"dataset/rr_video/peds_bd/Data Respiratory Rate Counting from Video Recording.dta"); return dict(zip(t.filename.astype(str), t.respiratory_rate.astype(float)))
def fit(D, T, ids, clips, kind, seed, depth=2, it=250):
    X = np.concatenate([D[i][c][1] for i in ids for c in clips]); e = np.concatenate([np.abs(D[i][c][0]-T[i]) for i in ids for c in clips]); w = np.concatenate([np.full(len(D[i][c][0]), 1/len(D[i][c][0])) for i in ids for c in clips])
    k = dict(max_depth=depth, max_iter=it, learning_rate=.05, min_samples_leaf=30, l2_regularization=2., max_features=.4, random_state=seed)
    return HC(**k).fit(X, e <= 2.5, sample_weight=w) if kind == "c" else HR(**k).fit(X, -np.minimum(e, 12)/12, sample_weight=w)
def score(m, X): return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else 1+m.predict(X)
def job(a):
    pk, te, tr, clips, kind, seed, kw = a; D = data(pk); T = truth(); m = fit(D, T, tr, clips, kind, seed, **kw); return kind, {i: {c: score(m, D[i][c][1]) for c in D[i]} for i in te}
def combine(D, S, i, w, kinds):
    """candidate score on the full clip + w * mean over sub-clips of the best score near the same rate"""
    c = D[i]["full"][0]; s = sum(S[k][i]["full"] for k in kinds)/len(kinds)
    if w: s = s+w*np.mean([[max((q for q, z in zip(sum(S[k][i][cl] for k in kinds)/len(kinds), D[i][cl][0]) if abs(z-x) < 3), default=0) for x in c] for cl in ("a", "b", "c")], 0)
    return c[np.argmax(s)], s.max()/(1+w)
def cv(pk, ids, clips, seeds=2, folds=6, **kw):
    J = []
    for s in range(seeds):
        f = np.random.default_rng(100+s).permutation(len(ids)) % folds
        for k in range(folds):
            for kind in "cr": J.append((pk, [i for i, q in zip(ids, f) if q == k], [i for i, q in zip(ids, f) if q != k], clips, kind, s, kw))
    S = {"c": {}, "r": {}}
    with Pool(8) as p:
        for kind, r in p.imap_unordered(job, J):
            for i, v in r.items():
                d = S[kind].setdefault(i, {c: 0 for c in v})
                for c in v: d[c] = d[c]+v[c]/seeds
    return S
if __name__ == "__main__":
    pk = str(R/"dataset/cache/rr_tabs_dev.pkl"); D = data(pk); T = truth(); ids = sorted(D); tr = np.array([T[i] for i in ids]); ship = np.array([D[i]["full"][2] for i in ids]); print("SHIPPED".ljust(34), fmt(metrics(ship, tr, 2, 5)))
    for nm, clips, kw in (("full only", ("full",), {}), ("sub-clips", ("full", "a", "b", "c"), {}), ("sub-clips d3", ("full", "a", "b", "c"), dict(depth=3, it=300))):
        S = cv(pk, ids, clips, **kw)
        for kinds, w in (("c", 0), ("cr", 0), ("cr", .5), ("cr", 1.), ("c", 1.)):
            e = np.array([combine(D, S, i, w, kinds)[0] for i in ids]); print(f"{nm} {kinds} tta={w}".ljust(34), fmt(metrics(e, tr, 2, 5)), " vs shipped %+.2f [%+.2f,%+.2f]" % paired(e, ship, tr, ids, 3000), flush=True)
