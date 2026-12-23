"""Dense face-grid colour traces from raw video -> dataset/cache/grid/<id>.npz
Box A ("haar"): Haar cascade on a half-size grey image every 5th frame, EMA 0.3, held while no face is found (causal, cheap enough for
the live app). Box B ("mp"): the cached landmark box. For each box, mean B,G,R of a 10x10 grid per frame (no debug outline anywhere),
plus one background patch each side of the head."""
import os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import fullspeed; fullspeed.on()
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "scripts"))
OUT = R / "dataset/cache/grid"; G = 10; EVERY = 5; ALPHA = 0.3

def hold(box, valid):
    ok = valid & np.isfinite(box).all(1); i = np.where(ok, np.arange(len(ok)), -1); i = np.maximum.accumulate(i); i[i < 0] = np.argmax(ok)
    return box[i]

def grid(f, box, cv2):
    h, w = f.shape[:2]; x1, y1, x2, y2 = (int(v) for v in box); x1 = max(0, x1); y1 = max(0, y1); x2 = min(w, x2); y2 = min(h, y2)
    if x2 - x1 < G or y2 - y1 < G: return np.nan
    return cv2.resize(f[y1:y2, x1:x2].astype(np.float32), (G, G), interpolation=cv2.INTER_AREA)

def one(job):
    sid, video = job; out = OUT / f"{sid}.npz"
    if out.exists(): return sid, 0, 0
    import cv2; cv2.setNumThreads(1)
    cas = cv2.CascadeClassifier(str(R / "haarcascade_frontalface_default.xml"))
    t0 = time.time(); z = np.load(R / f"dataset/cache/roi_mp/{sid}.npz"); mpb = hold(z["box"], z["valid"]); n = len(mpb)
    H = np.full((n, G, G, 3), np.nan, np.float32); M = H.copy(); bg = np.zeros((n, 2, 3), np.float32); hb = np.full((n, 4), np.nan, np.float32); found = np.zeros(n, bool)
    cap = cv2.VideoCapture(video); k = 0; last = None
    while k < n:
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]
        if k % EVERY == 0:
            g = cv2.cvtColor(f[::2, ::2], cv2.COLOR_BGR2GRAY); ms = max(20, int(0.10 * min(g.shape)))
            fs = cas.detectMultiScale(g, 1.3, 5, minSize=(ms, ms))
            if len(fs):
                x, y, bw, bh = max(fs, key=lambda q: q[2] * q[3]); b = 2.0 * np.array([x, y, x + bw, y + bh], float)
                last = b if last is None else ALPHA * b + (1 - ALPHA) * last; found[k] = True
        if last is not None: H[k] = grid(f, last, cv2); hb[k] = last
        M[k] = grid(f, mpb[k], cv2)
        s = max(8, w // 12); bg[k, 0] = f[: h // 3:2, :s:2].mean((0, 1)); bg[k, 1] = f[: h // 3:2, w - s::2].mean((0, 1)); k += 1
    cap.release(); tmp = str(out)[:-4] + ".tmp.npz"
    np.savez(tmp, haar=H[:k], mp=M[:k], bg=bg[:k], haar_box=hb[:k], found=found[:k]); os.replace(tmp, out)
    return sid, k, time.time() - t0

if __name__ == "__main__":
    import hr_data
    OUT.mkdir(exist_ok=True); jobs = [(s["id"], str(s["video"])) for s in hr_data.discover()]; t0 = time.time()
    with Pool(int(sys.argv[1])) as p:
        for i, (s, k, dt) in enumerate(p.imap_unordered(one, jobs), 1): print(f"[{i}/{len(jobs)}] {s} {k} frames {dt:.0f}s  total {time.time()-t0:.0f}s", flush=True)
