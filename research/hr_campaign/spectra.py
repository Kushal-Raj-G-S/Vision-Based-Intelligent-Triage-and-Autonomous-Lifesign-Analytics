"""Face-grid pulse spectra. For each 10 s and 20 s window (1 s hop): one 116-bin spectrum (0.70-3.00 Hz) per signal.
Signals: pooled-RGB POS/CHROM (all skin, forehead, cheeks), and per-cell POS/CHROM/green fused by spectral sharpness. numpy/scipy only."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import fullspeed; fullspeed.on()
from scipy import signal as sp
R = Path(__file__).resolve().parents[2]; FS = 30.0; GRID = np.arange(0.70, 3.0001, 0.02); NF = 2048
SIG = ["pos_all", "chrom_all", "pos_fore", "pos_cheek", "chrom_cheek", "pos_cells", "chrom_cells", "green_cells", "posreg_cells", "pos_cells_mid"]
HP = sp.butter(2, 0.5, "high", fs=FS, output="sos")
def pos_oa(x, L=48):
    """x (C,3[r,g,b],T) -> POS by overlap-add, all channels at once"""
    C, _, T = x.shape; c = np.cumsum(np.concatenate([np.zeros((C, 3, 1)), x], 2), 2); m = (c[:, :, L:]-c[:, :, :-L])/L          # window means
    out = np.zeros((C, T)); han = np.hanning(L); s = np.lib.stride_tricks.sliding_window_view(x, L, axis=2)
    for a in range(0, s.shape[2], 600):
        w = s[:, :, a:a+600]/(m[:, :, a:a+600, None]+1e-6); s1 = w[:, 1]-w[:, 2]; s2 = -2*w[:, 0]+w[:, 1]+w[:, 2]
        h = (s1+(s1.std(-1, keepdims=True)/(s2.std(-1, keepdims=True)+1e-9))*s2); h = (h-h.mean(-1, keepdims=True))*han; k = h.shape[1]
        for j in range(L): out[:, a+j:a+j+k] += h[:, :, j]
    return out
def psd(w):
    n = w.shape[-1]; P = np.abs(np.fft.rfft((w-w.mean(-1, keepdims=True))*np.hanning(n), NF, axis=-1))**2; i = GRID*NF/FS; lo = i.astype(int); a = i-lo
    return P[..., lo]*(1-a)+P[..., lo+1]*a
def chromw(w):
    n = w/(w.mean(-1, keepdims=True)+1e-6); r, g, b = n[..., 0, :], n[..., 1, :], n[..., 2, :]; X = 3*r-2*g; Y = 1.5*r+g-1.5*b
    X = sp.sosfiltfilt(HP, X, axis=-1); Y = sp.sosfiltfilt(HP, Y, axis=-1); return X-(X.std(-1, keepdims=True)/(Y.std(-1, keepdims=True)+1e-9))*Y
def fuse(P, g=2.0):
    P = P/(P.sum(-1, keepdims=True)+1e-20); k = P.argmax(-1); c = np.cumsum(np.concatenate([np.zeros(P.shape[:-1]+(1,)), P], -1), -1); n = P.shape[-1]
    q = np.take_along_axis(c, np.minimum(k+4, n)[..., None], -1)[..., 0]-np.take_along_axis(c, np.maximum(k-3, 0)[..., None], -1)[..., 0]
    f = (q[..., None]**g*P).sum(0); return f/(f.sum()+1e-20), np.sort(q)[-10:].mean()
def signals(cells, box, bg, wins=(300, 600), hop=30):
    """cells (T,10,10,3 BGR) on a uniform 30 Hz grid. -> dict win -> (K, S, 116), quality (K,S)"""
    T = len(cells); x = np.moveaxis(cells[..., ::-1].reshape(T, 100, 3), 0, 2).astype(np.float64)                                          # (100,3,T) rgb
    G = np.arange(100).reshape(10, 10); reg = dict(all=G[1:9, 2:8].ravel(), fore=G[0:3, 2:8].ravel(), cheek=np.r_[G[4:7, 1:4].ravel(), G[4:7, 6:9].ravel()])
    pooled = np.stack([x[reg[k]].mean(0) for k in ("all", "fore", "cheek")]); allx = np.concatenate([x, pooled]); P = pos_oa(allx)
    mid = np.setdiff1d(np.arange(100), G[7:, :].ravel())
    nui = np.vstack([np.gradient(box[:, 0]+box[:, 2]), np.gradient(box[:, 1]+box[:, 3]), sp.sosfiltfilt(HP, bg.mean((1, 2)))]) if box is not None else None
    out = {}
    for W in wins:
        if T < W: continue
        S, Q = [], []
        for a in range(0, T-W+1, hop):
            p = P[:, a:a+W]; Pp = psd(p); c = chromw(allx[:, :, a:a+W]); Pc = psd(c); g = x[:, 1, a:a+W]; g = sp.sosfiltfilt(HP, g/(g.mean(-1, keepdims=True)+1e-6), axis=-1); Pg = psd(g-g.mean(0))
            N = nui[:, a:a+W]; N = N-N.mean(1, keepdims=True); N = N/(N.std(1, keepdims=True)+1e-9); q0 = p[:100]-(p[:100]@N.T/W)@N; Pr = psd(q0)
            row, qr = [], []
            for A in (Pp[100], Pc[100], Pp[101], Pp[102], Pc[102]): f, q = fuse(A[None]); row.append(f); qr.append(q)
            for A in (Pp[:100], Pc[:100], Pg, Pr, Pp[mid]): f, q = fuse(A); row.append(f); qr.append(q)
            S.append(row); Q.append(qr)
        out[W] = (np.array(S, np.float32), np.array(Q, np.float32))
    return out
def uniform(A, fps):
    n = len(A); t = np.arange(n)/fps; g = np.arange(0, t[-1], 1/FS); i = np.minimum((g*fps).astype(int), n-2); a = (g*fps-i).reshape((-1,)+(1,)*(A.ndim-1)); return A[i]*(1-a)+A[i+1]*a
def ffill(A):
    ok = np.isfinite(A.reshape(len(A), -1)).all(1); i = np.where(ok, np.arange(len(A)), -1); i = np.maximum.accumulate(i); i[i < 0] = np.argmax(ok); return A[i]
def one(a):
    sid, key = a; dst = R/f"dataset/cache/grid_spec_{key}/{sid}.npz"
    if dst.exists(): return sid, 0
    import json; t0 = time.time(); z = np.load(R/f"dataset/cache/grid/{sid}.npz"); r = np.load(R/f"dataset/cache/roi/{sid}.npz"); fps = json.loads(str(r["meta"]))["fps"]
    box = z["haar_box"] if key == "haar" else np.load(R/f"dataset/cache/roi_mp/{sid}.npz")["box"][:len(z["mp"])]
    s = signals(uniform(ffill(z[key]), fps), uniform(ffill(box.astype(np.float64)), fps), uniform(z["bg"].astype(np.float64), fps))
    kw = {}
    for W, (S, Q) in s.items():
        tc = (np.arange(len(S))*30+W/2)/FS; kw.update({f"S{W}": S, f"Q{W}": Q, f"gt{W}": np.interp(tc, r["gt_t"], r["gt_hr"])})
    np.savez(dst, **kw); return sid, time.time()-t0
if __name__ == "__main__":
    key = sys.argv[1]; (R/f"dataset/cache/grid_spec_{key}").mkdir(exist_ok=True); L = [(p.stem, key) for p in sorted((R/"dataset/cache/grid").glob("*.npz")) if ".tmp" not in p.name]
    with Pool(int(sys.argv[2])) as p:
        r = list(p.imap_unordered(one, L)); print(len(r), "sessions, max %.0fs" % max(x[1] for x in r))
