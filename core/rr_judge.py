"""Learned breathing judge for CHEST VIDEOS of young children (tile motion, no face). Flag VITAL_RR_JUDGE, default OFF.

It chooses among breathing rates that were actually measured as spectral peaks (never outputs anything else): gradient-boosted trees
score every candidate on the whole clip and on three overlapping parts of it, and the rate the parts agree on wins.
Trained on 255 expert-counted children under five (research/rr_ensemble, 2026-12-23). NOT for adults and NOT used by the live
shoulder-based engine: there is no adult camera data with real breathing truth to train or test it on.
numpy / scipy only; models/rr_judge.npz."""
import os
from pathlib import Path

import numpy as np
from scipy import signal as sp
from scipy.signal import find_peaks

from core import rr_motion as M
from core.hr_ensemble import TreeEnsemble

LO, HI, HZ, N = 0.25, 1.40, 8.0, 1e-12
F = np.arange(LO, HI + 1e-9, 0.005)
FB = 60 * F
CLIPS = {"full": (0, 1), "a": (0, .6), "b": (.2, .8), "c": (.4, 1)}
MODEL = Path(__file__).resolve().parent.parent / "models" / "rr_judge.npz"
_trees = None


def enabled() -> bool:
    return os.getenv("VITAL_RR_JUDGE", "0") == "1" and MODEL.exists()


def nrm(S, e): P = S*F**e; return P/(P.sum(-1, keepdims=True)+N)
def sharp(P):                                          # share of power within +-3/min of the peak
    k = P.argmax(-1); return np.array([p[max(0, i-10):i+11].sum() for p, i in zip(P, k)])
def cmr(A): return A - np.median(A, 0, keepdims=True)
def uni(t, A):
    g = np.arange(t[0], t[-1], 1/HZ); fs = 1/np.median(np.diff(t))
    if fs > 2*HZ*0.9: A = sp.sosfiltfilt(sp.butter(4, 0.4*HZ, fs=fs, output="sos"), A, axis=1)
    return g, np.stack([np.interp(g, t, y) for y in A])
def spec(U, win=None):
    w = np.hanning(U.shape[1]); X = np.abs(np.fft.rfft((U - U.mean(1, keepdims=True))*w, 4096, axis=1))**2
    f = np.fft.rfftfreq(4096, 1/HZ); return np.stack([np.interp(F, f, x) for x in X])
def _clip(z, clip):
    """spectra of one stretch of tile motion; z = dict(t, names, Y, X, I)"""
    t = np.asarray(z["t"]); a, b = CLIPS[clip]; m = (t >= t[0]+a*(t[-1]-t[0])) & (t <= t[0]+b*(t[-1]-t[0])); t = t[m]
    Y, X, I = z["Y"][:, m], z["X"][:, m], z["I"][:, m]; I = I - I.mean(1, keepdims=True)
    # shipped configuration, through the shipped functions
    ch = {}
    for ax, A in (("y", Y), ("x", X), ("i", I)):
        for k, y in zip(z["names"], cmr(A)):
            f, p = M.window_spectrum(t, y, t[-1], win_s=t[-1]-t[0]+1e-3, lo=LO, hi=HI, emph=2.0, grid_hz=HZ)
            if p is not None: ch[f"{k}{ax}"] = (f, p, M.spectral_sqi(p))
    ship = M.fuse(ch)[0]; rk = sorted(ch.values(), key=lambda v: -v[2])
    out = dict(ship=ship, best=M.rr_from_spectrum(rk[0][0], rk[0][1]), top=[(M.rr_from_spectrum(f, p), q) for f, p, q in rk[:12]])
    g, _ = uni(t, Y[:1]); S, SR, W = [], [], []
    for A in (Y, X, I):
        for raw, dst in ((cmr(A), S), (A - A.mean(1, keepdims=True), SR)):
            _, U = uni(t, raw); dst.append(spec(U))
            if dst is S: W.append(U)
    out["S"] = np.concatenate(S).astype(np.float32); out["Sraw"] = np.concatenate(SR).astype(np.float32); W = np.concatenate(W)
    # sliding 16 s windows, 2 s hop
    n = int(16*HZ); h = int(2*HZ); out["Sw"] = np.stack([spec(W[:, a:a+n]) for a in range(0, W.shape[1]-n+1, h)]).astype(np.float32) if W.shape[1] >= n else out["S"][None]
    # merged waves: first 3 principal components of the band-passed, velocity-weighted tiles
    b = sp.sosfiltfilt(sp.butter(3, [LO, HI], "band", fs=HZ, output="sos"), W, axis=1); v = np.gradient(b, axis=1)
    out["pc"] = []
    for blk in (slice(0, 16), slice(16, 32), slice(32, 48), slice(0, 32)):
        q = v[blk]/(np.median(np.abs(v[blk]))+1e-9); q = np.clip(q, -20, 20); u, s, vt = np.linalg.svd(q, full_matrices=False)
        for k in range(2): out["pc"].append((spec(vt[k:k+1])[0].astype(np.float32), float(s[k]**2/(s**2).sum()), vt[k].astype(np.float32)))
    out["dur"] = float(t[-1]-t[0]); return out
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
def table(v, age):
    """-> candidate rates, feature matrix"""
    A, wp = aggs(v); keys = sorted(A); C = []
    for k in keys:
        p = np.convolve(A[k], [.25, .5, .25], "same"); i, _ = find_peaks(p); i = i[np.argsort(-p[i])[:4]] if len(i) else np.array([p.argmax()]); C += list(FB[i])
    C = np.sort(np.array(C)); m = [[C[0]]]
    for c in C[1:]: (m[-1].append(c) if c-np.mean(m[-1]) < 1.5 else m.append([c]))
    cand = np.array([np.mean(x) for x in m]); votes = np.array([len(x) for x in m]); at = lambda p, f: np.interp(f, FB, p, left=0, right=0)
    tiles = FB[nrm(v["S"].astype(float), 2).argmax(1)]; tq = sharp(nrm(v["S"].astype(float), 2)); t1 = FB[nrm(v["S"].astype(float), 1).argmax(1)]; tr = FB[nrm(v["Sraw"].astype(float), 2).argmax(1)]
    X = []
    for c, n in zip(cand, votes):
        r = [c, age, c-(45-0.35*age), n, len(cand)]
        for k in keys: r += [at(A[k], c)]
        for k in ("f1", "f2", "w2", "pc"): r += [at(A[k], c/2), at(A[k], 2*c), at(A[k], c*1.5), at(A[k], c/3)]
        for z, w in ((tiles, tq), (t1, tq), (tr, np.ones_like(tr))): b = np.abs(z-c) < 2.5; r += [b.mean(), w[b].sum()/(w.sum()+N)]
        for ax in range(3): r.append((np.abs(tiles[16*ax:16*ax+16]-c) < 2.5).mean())
        for w in wp: r += [(np.abs(w-c) < 3).mean(), abs(np.median(w)-c)]
        r += [abs(v["ship"]-c), abs(v["best"]-c)]
        X.append(r)
    return cand, np.array(X, float)


def _load():
    global _trees
    if _trees is None:
        z = np.load(MODEL)
        _trees = [TreeEnsemble({k[3:]: z[k] for k in z.files if k.startswith(f"m{i}_")}) for i in range(int(z["n_models"]))]
    return _trees


def estimate(t, names, Y, X, I, age_months):
    """Tile motion of a chest video -> (breaths per minute, score 0-1)."""
    z = dict(t=t, names=names, Y=Y, X=X, I=I)
    tabs = {c: table(_clip(z, c), float(age_months)) for c in CLIPS}
    P = {c: sum(m.predict_proba(x) for m in _load()) / len(_load()) for c, (_, x) in tabs.items()}
    cand = tabs["full"][0]
    agree = np.mean([[max((q for q, r in zip(P[c], tabs[c][0]) if abs(r - k) < 3), default=0.0) for k in cand] for c in ("a", "b", "c")], 0)
    s = P["full"] + agree
    return float(cand[np.argmax(s)]), float(s.max() / 2)


def estimate_video(path, age_months):
    """Chest video file -> (breaths per minute, score) or None. Same tile tracking the model was trained on (4x4 tiles, 480 px wide)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, fr = cap.read()
    if not ok:
        return None
    W, H = 480, int(round(fr.shape[0] * 480 / fr.shape[1]))
    rects = M.grid_regions((int(.08 * W), int(.08 * H), int(.92 * W), int(.92 * H)), 4, 4)
    tr, i = M.MotionTracker((0, 0, W, H), W, H, rects=rects, scale_px=H), 0
    while ok:
        tr.update(cv2.cvtColor(cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), i / fps)
        i += 1
        ok, fr = cap.read()
    cap.release()
    if i / fps < 20:
        return None                                  # trained on ~60 s clips; too short to split into parts
    s = {a: tr.series(a) for a in "yxi"}
    names = sorted(s["y"])
    A = {a: np.stack([s[a][k][1] for k in names]) for a in "yxi"}
    return estimate(s["y"][names[0]][0], names, A["y"], A["x"], A["i"], age_months)


if __name__ == "__main__":
    import sys
    print("breaths/min %.1f  score %.2f" % estimate_video(sys.argv[1], float(sys.argv[2])))
