import os; os.environ["OMP_NUM_THREADS"] = "1"
import pickle, sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R/"scripts")); sys.path.insert(0, str(Path(__file__).parent))
from campaign_metrics import *; import a5
sys.path.insert(0, str(R/'research')); import fullspeed; fullspeed.on()
t = pd.read_stata(R/"dataset/rr_video/peds_bd/Data Respiratory Rate Counting from Video Recording.dta"); t.filename = t.filename.astype(str); T = dict(zip(t.filename, t.respiratory_rate.astype(float))); AG = dict(zip(t.filename, t.age.astype(float)))
V = pickle.load(open(R/"dataset/cache/rr_feats_dev.pkl", "rb")); TAB = R/"dataset/cache/rr_a5_tab.pkl"; ids = [i for i in json.load(open(R/"research/campaign/splits.json"))["peds_dev"] if i in V]
tr = np.array([T[i] for i in ids]); ship = np.array([V[i]["ship"] for i in ids]); tab = [a5.table(V[i], AG[i]) for i in ids]; g = np.concatenate([[k]*len(c) for k, (c, _) in enumerate(tab)]); X = np.concatenate([x for _, x in tab]); C = np.concatenate([c for c, _ in tab])
pickle.dump((ids, tab), open(R/"dataset/cache/rr_a5_tab.pkl", "wb")); err = np.abs(C-tr[g]); near = np.array([err[g == k].min() for k in range(len(ids))]); print("candidates/video %.1f | oracle MAE %.2f, within2 %.0f%%" % (len(C)/len(ids), near.mean(), 100*(near <= 2).mean()))
def cv(cols, mk, target, seeds=3, folds=6):
    P = np.zeros(len(C))
    for s in range(seeds):
        f = np.random.default_rng(s).permutation(len(ids)) % folds
        for k in range(folds):
            te = f[g] == k; m = mk(s); m.fit(X[~te][:, cols], target[~te], sample_weight=1/np.bincount(g)[g][~te]); P[te] += m.predict_proba(X[te][:, cols])[:, 1] if hasattr(m, "predict_proba") else m.predict(X[te][:, cols])
    return P/seeds
def pick(P): return np.array([C[g == k][np.argmax(P[g == k])] for k in range(len(ids))])
allc = list(range(X.shape[1])); noage = [i for i in allc if a5.NAMES[i] not in ("age", "rate_minus_age_prior")]
clf = lambda d, it, lr=.05: (lambda s: HC(max_depth=d, max_iter=it, learning_rate=lr, min_samples_leaf=20, l2_regularization=1.0, random_state=s))
res = {}
for n, c, mk, y in (("A5 d3x150", allc, clf(3, 150), (err <= 2.5).astype(int)), ("A5 d3 no age", noage, clf(3, 150), (err <= 2.5).astype(int)), ("A5 d2x200", allc, clf(2, 200), (err <= 2.5).astype(int)),
                    ("A5 -err regress", allc, lambda s: HR(max_depth=3, max_iter=150, learning_rate=.05, min_samples_leaf=20, random_state=s), -np.minimum(err, 15))):
    P = cv(c, mk, y); e = pick(P); res[n] = e; print(n.ljust(18), fmt(metrics(e, tr, 2, 5)), " vs shipped %+.2f [%+.2f,%+.2f]" % paired(e, ship, tr, ids, 3000), flush=True)
np.savez(R/"dataset/cache/rr_a5_cv.npz", ids=ids, tr=tr, ship=ship, **{k.replace(" ", "_"): v for k, v in res.items()})
