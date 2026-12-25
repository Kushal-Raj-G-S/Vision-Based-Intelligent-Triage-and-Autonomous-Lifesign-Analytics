"""Re-read every HR video with the SAVED production face boxes and store the skin colour without the painted outlines (PREREG_D, D1).
  venv/Scripts/python.exe research/hr_campaign/extract_clean.py 8     -> dataset/cache/roi_clean, roi_steady (same schema as roi, only `rgb` differs)"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R/"scripts"), str(R/"research")]
import fullspeed; fullspeed.on()
FR = ((.25, .05, .50, .20), (.15, .45, .30, .20), (.55, .45, .30, .20)); COL = ((255, 80, 0), (0, 220, 220), (0, 220, 220))
def one(sid):
    outs = [R/f"dataset/cache/roi_{k}/{sid}.npz" for k in ("clean", "steady")]
    if all(o.exists() for o in outs): return sid, 0, 0., 0.
    import cv2; cv2.setNumThreads(1)
    from core.camera import _robust_channel_means as rm, _POOL_WEIGHTS as W
    t0 = time.time(); z = np.load(R/f"dataset/cache/roi/{sid}.npz", allow_pickle=False); m = json.loads(str(z["meta"])); v = z["valid"].astype(bool); box = z["box"]; rgb = z["rgb"]; n = len(v)
    A = np.full((n, 3), np.nan, np.float32); S = A.copy(); cap = cv2.VideoCapture(m["video"]); cx = cy = wh = None; chk = []
    for i in range(n):
        if not v[i]:
            if not cap.grab(): break
            continue
        ok, f = cap.read()
        if not ok: break
        H, Wd = f.shape[:2]; sx, sy, x2, y2 = (int(q) for q in box[i]); sw, sh = x2-sx, y2-sy; P = []
        for ox, oy, ow, oh in FR:
            x1, y1 = max(0, sx+int(sw*ox)), max(0, sy+int(sh*oy)); P.append((x1, y1, min(int(sw*ow), Wd-x1), min(int(sh*oh), H-y1)))
        if any(p[2] <= 0 or p[3] <= 0 for p in P): continue
        A[i] = sum(w*rm(f[y:y+h, x:x+b]) for w, (x, y, b, h) in zip(W, P))[::-1]
        X, Y = sx+sw/2, sy+sh/2                                                       # steady box: smooth sub-pixel centre, held size
        if wh is None or abs(sw-wh) > .08*wh: wh = float(sw)
        cx = X if cx is None or abs(X-cx) > .1*sw else cx+.05*(X-cx); cy = Y if cy is None or abs(Y-cy) > .1*sw else cy+.05*(Y-cy)
        S[i] = sum(w*rm(cv2.getRectSubPix(f, (max(2, int(round(wh*ow))), max(2, int(round(wh*oh)))), (cx+(ox+ow/2-.5)*wh, cy+(oy+oh/2-.5)*wh))) for w, (ox, oy, ow, oh) in zip(W, FR))[::-1]
        if i % 400 == 0:                                                              # alignment check: repaint and compare with the cached colour
            g = f.copy(); cv2.rectangle(g, (sx, sy), (sx+sw, sy+sh), (0, 255, 0), 1)
            for (x, y, b, h), c in zip(P, COL): cv2.rectangle(g, (x, y), (x+b, y+h), c, 2)
            chk.append(np.abs(sum(w*rm(g[y:y+h, x:x+b]) for w, (x, y, b, h) in zip(W, P))[::-1]-rgb[i]).max())
    cap.release(); base = {k: z[k] for k in z.files}
    for o, c in zip(outs, (A, S)):
        o.parent.mkdir(exist_ok=True); d = dict(base); d["rgb"] = c; d["valid"] = v & np.isfinite(c).all(1); tmp = str(o)[:-4]+".tmp.npz"; np.savez_compressed(tmp, **d); os.replace(tmp, o)
    return sid, n, float(np.median(chk)) if chk else np.nan, time.time()-t0
if __name__ == "__main__":
    ids = sorted((p.stem for p in (R/"dataset/cache/roi").glob("*.npz") if ".tmp" not in p.name), key=lambda s: s.startswith("ph_")); t0 = time.time()
    with Pool(int(sys.argv[1])) as p:
        for i, (s, n, e, dt) in enumerate(p.imap_unordered(one, ids), 1): print(f"[{i}/{len(ids)}] {s} {n} frames, repaint check {e:.2f}, {dt:.0f}s, total {time.time()-t0:.0f}s", flush=True)
    print("finished", flush=True)
