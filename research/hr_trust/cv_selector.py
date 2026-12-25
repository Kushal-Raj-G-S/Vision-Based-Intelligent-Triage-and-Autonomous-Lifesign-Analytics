"""PREREG_D: peak selector, 8 folds by person, every pick kept.  venv/Scripts/python.exe research/hr_trust/cv_selector.py feat_old feat_clean feat_steady
A wall trace is scored by the fold model that never saw that person. -> dataset/cache/trust_sel_<feat>.npz"""
import os, sys; os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R/"scripts"), str(R/"research")]
import fullspeed; fullspeed.on()
import hr_lab, hr_peaks as P
C = R/"dataset/cache"
def folds(sub): u = np.unique(sub); return dict(zip(u, np.random.default_rng(11).permutation(len(u)) % 8))       # same folds as tracker2.py
def fit(a):
    k, X, y, te = a; from sklearn.ensemble import HistGradientBoostingClassifier as H
    ok = np.isfinite(y); m = H(max_depth=4, learning_rate=.08, max_iter=200, l2_regularization=1.0, random_state=0).fit(X[ok], y[ok]); out = {}
    for name, (x, cyc, bpm) in te.items():
        p = m.predict_proba(x)[:, 1]; s = np.r_[0, np.flatnonzero(np.diff(cyc))+1, len(cyc)]; j = [a_+int(np.argmax(p[a_:b_])) for a_, b_ in zip(s[:-1], s[1:])]; out[name] = np.stack([bpm[j], p[j], cyc[s[:-1]]]).astype(np.float32)
    return out
def table(a): i, s = a; X, y, c, b = P.candidate_table(s, stride=5); return i, X, y, c, b
if __name__ == "__main__":
    W = hr_lab.load_all(C/"feat_wall") if (C/"feat_wall").exists() else []
    with Pool(8) as p:
        TW = {i: (X, c, b) for i, X, y, c, b in p.imap_unordered(table, [(s["id"], s) for s in W])}
        for feat in sys.argv[1:]:
            S = hr_lab.load_all(C/feat); sub = {s["id"]: s["meta"]["subject"] for s in S}; fo = folds(np.array([sub[i] for i in sorted(sub)])); T = {i: (X, y, c, b) for i, X, y, c, b in p.imap_unordered(table, [(s["id"], s) for s in S])}; J = []
            for k in range(8):
                tr = [i for i in sorted(T) if fo[sub[i]] != k]; te = {i: (T[i][0], T[i][2], T[i][3]) for i in T if fo[sub[i]] == k}; te.update({"wall:"+i: TW[i] for i in TW if fo[sub.get(i)] == k} if TW else {})
                J.append((k, np.concatenate([T[i][0] for i in tr]), np.concatenate([T[i][1] for i in tr]), te))
            out = {}; [out.update(o) for o in p.imap_unordered(fit, J)]; np.savez_compressed(C/f"trust_sel_{feat}.npz", **out); print(feat, len(out), "traces", flush=True)
