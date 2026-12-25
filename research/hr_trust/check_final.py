"""Do the FINAL models (trained on everyone) also stay unsure on walls without a pulse?  venv/Scripts/python.exe research/hr_trust/check_final.py <model dir>"""
import os, sys; os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R/"scripts"), str(R/"research")]
import fullspeed; fullspeed.on()
from core import hr_ensemble as E
import hr_peaks as P
def one(a):
    d, sid = a; M = E.load_models(Path(d)); T = E.load_trust(Path(d)/E.TRUST_FILE); z = np.load(R/f"dataset/cache/feat_wall/{sid}.npz"); s = {k: z[k] for k in z.files}; X, _, c, b = P.candidate_table(s, stride=5); p = M.selector.predict_proba(X)
    e = np.r_[0, np.flatnonzero(np.diff(c))+1, len(c)]; sel = np.array([b[i+int(np.argmax(p[i:j]))] for i, j in zip(e[:-1], e[1:])]); sc = c[e[:-1]]; n = len(s["bpm"]); ks = np.arange(E.TRK_START, min(n, 2700), E.TRK_STRIDE); trk = []
    for k in ks: i = E.seq_indices(k, k+1); x = np.stack([s["chrom_spec"][i], s["pos_spec"][i]], 1)[None].astype(np.float32); x /= x.max(3, keepdims=True)+1e-9; trk.append(E.GRID_BPM[int(M.tracker_posterior(x)[0].argmax())])
    trk = np.array(trk); out = []
    for L in (600, 900, 1800, 2700):
        if n < L: out.append((np.nan, np.nan, np.nan)); continue
        a_, b_ = sel[sc < L], trk[ks < L]; bpm = (E.iqr_median(a_)+E.iqr_median(b_))/2; g = E.agreement(a_, b_, bpm, T["tol"]); out.append((bpm, g, g < np.interp(L, T["cycles"], T["percent"])))
    return out
if __name__ == "__main__":
    ids = sorted(p.stem for p in (R/"dataset/cache/feat_wall").glob("*.npz"))
    with Pool(12) as p: O = np.array(p.map(one, [(sys.argv[1], i) for i in ids], chunksize=4), float)
    for j, L in enumerate((600, 900, 1800, 2700)): q = O[:, j][np.isfinite(O[:, j, 0])]; print(f"{L//30:3d} s: {len(q)} walls, answer {np.percentile(q[:, 0], [5, 50, 95]).round(0)}, agreement median {np.median(q[:, 1]):.0f}%, flagged 'not sure' {100*q[:, 2].mean():.0f}%")
