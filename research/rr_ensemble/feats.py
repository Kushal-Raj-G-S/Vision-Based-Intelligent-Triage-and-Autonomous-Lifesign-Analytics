"""Per-video breathing spectra from cached tile motion (children's videos). Uses core.rr_motion for the shipped maths."""
import os, sys, pickle
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import fullspeed; fullspeed.on()
from scipy import signal as sp
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from core import rr_motion as M
LO, HI, HZ = 0.25, 1.40, 8.0
F = np.arange(LO, HI + 1e-9, 0.005)
def cmr(A): return A - np.median(A, 0, keepdims=True)
def uni(t, A):
    g = np.arange(t[0], t[-1], 1/HZ); fs = 1/np.median(np.diff(t))
    if fs > 2*HZ*0.9: A = sp.sosfiltfilt(sp.butter(4, 0.4*HZ, fs=fs, output="sos"), A, axis=1)
    return g, np.stack([np.interp(g, t, y) for y in A])
def spec(U, win=None):
    w = np.hanning(U.shape[1]); X = np.abs(np.fft.rfft((U - U.mean(1, keepdims=True))*w, 4096, axis=1))**2
    f = np.fft.rfftfreq(4096, 1/HZ); return np.stack([np.interp(F, f, x) for x in X])
CLIPS = {"full": (0, 1), "a": (0, .6), "b": (.2, .8), "c": (.4, 1)}
def video(path, clip="full"):
    z = np.load(path); t = z["t"]; a, b = CLIPS[clip]; m = (t >= t[0]+a*(t[-1]-t[0])) & (t <= t[0]+b*(t[-1]-t[0])); t = t[m]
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
    out["dur"] = float(t[-1]-t[0]); return Path(path).name.replace("_g4.npz", ""), out
def tab(a):
    """candidate table of one clip (small; the raw spectra are not kept)"""
    path, clip, age = a; sys.path.insert(0, str(Path(__file__).parent)); import a5
    n, v = video(path, clip); c, x = a5.table(v, age); return n, clip, c.astype(np.float32), x.astype(np.float32), float(v["ship"]), float(v["best"]), np.array(v["top"])
def tables(src, dst, workers=6):
    import pandas as pd
    t = pd.read_stata(R/"dataset/rr_video/peds_bd/Data Respiratory Rate Counting from Video Recording.dta", columns=["filename", "age"]); AG = dict(zip(t.filename.astype(str), t.age.astype(float)))   # no truth column is read
    J = [(str(p), c, AG[p.name.replace("_g4.npz", "")]) for p in sorted(Path(src).glob("*_g4.npz")) for c in CLIPS]
    with Pool(workers) as p: r = p.map(tab, J, chunksize=8)
    pickle.dump(r, open(dst, "wb")); print(len(r), "clip tables ->", dst)
if __name__ == "__main__": tables(sys.argv[1], sys.argv[2], int(sys.argv[3]))
