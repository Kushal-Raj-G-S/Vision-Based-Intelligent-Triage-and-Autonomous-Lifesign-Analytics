"""Re-run the PRODUCTION face detection on every HR video and store the skin colour without the painted outlines (PREREG_D, D1).
  venv/Scripts/python.exe research/hr_campaign/extract_clean.py 10    -> dataset/cache/roi_paint (today's app), roi_clean, roi_steady (same schema as roi, only `rgb`/`box` differ)
`check` = largest difference from the ORIGINAL cache: not 0 on several UBFC-Phys videos, because the later minimum-face-size speed-up in
core/camera.py changed some detections. So the painted arm is re-read too; all three arms share the same detections."""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R/"scripts"), str(R/"research")]
import fullspeed; fullspeed.on()
FR = ((.25, .05, .50, .20), (.15, .45, .30, .20), (.55, .45, .30, .20))
class Tap:
    """hand the camera its frames and keep an untouched copy of the latest one"""
    def __init__(self, cap): self.cap, self.f = cap, None
    def read(self):
        ok, f = self.cap.read(); self.f = f.copy() if ok else None; return ok, f
    def __getattr__(self, k): return getattr(self.cap, k)
class Steady:
    """smooth sub-pixel box centre, held size (constants fixed in PREREG_D)"""
    def __init__(self): self.cx = self.cy = self.wh = None
    def __call__(self, f, box, rm, W, cv2):
        sx, sy, x2, y2 = box; sw = x2-sx; X, Y = (sx+x2)/2, (sy+y2)/2
        if self.wh is None or abs(sw-self.wh) > .08*self.wh: self.wh = float(sw)
        self.cx = X if self.cx is None or abs(X-self.cx) > .1*sw else self.cx+.05*(X-self.cx); self.cy = Y if self.cy is None or abs(Y-self.cy) > .1*sw else self.cy+.05*(Y-self.cy); q = self.wh
        return sum(w*rm(cv2.getRectSubPix(f, (max(2, int(round(q*ow))), max(2, int(round(q*oh)))), (self.cx+(ox+ow/2-.5)*q, self.cy+(oy+oh/2-.5)*q))) for w, (ox, oy, ow, oh) in zip(W, FR))
def one(sid):
    outs = [R/f"dataset/cache/roi_{k}/{sid}.npz" for k in ("paint", "clean", "steady")]
    if all(o.exists() for o in outs): return sid, 0, 0., 0.
    import cv2; cv2.setNumThreads(1)
    from core.camera import Camera, _robust_channel_means as rm, _POOL_WEIGHTS as W
    t0 = time.time(); z = np.load(R/f"dataset/cache/roi/{sid}.npz", allow_pickle=False); m = json.loads(str(z["meta"])); n = len(z["valid"]); rgb = z["rgb"]
    cam = Camera(source=m["video"]); cam.record_roi_parts = True; cam.video = tap = Tap(cam.video); st = Steady()
    A = np.full((n, 3), np.nan, np.float32); S = A.copy(); Q = A.copy(); B = np.full((n, 4), np.nan, np.float32); chk = 0.
    for i in range(n):
        fb, roi, _, _ = cam.get_frame()
        if fb is None: break
        if roi is None: continue
        p = cam.last_roi_parts; B[i] = p["box"]; A[i] = sum(w*np.asarray(q) for w, q in zip(W, p["clean"]))[::-1]; Q[i] = roi; S[i] = st(tap.f, p["box"], rm, W, cv2)[::-1]; chk = max(chk, float(np.abs(np.array(roi)-rgb[i]).max()))
    base = {k: z[k] for k in z.files}
    for o, c in zip(outs, (Q, A, S)):
        o.parent.mkdir(exist_ok=True); d = dict(base); d["rgb"] = c; d["box"] = B; d["valid"] = np.isfinite(c).all(1); tmp = str(o)[:-4]+".tmp.npz"; np.savez_compressed(tmp, **d); os.replace(tmp, o)
    return sid, n, chk, time.time()-t0
if __name__ == "__main__":
    ids = sorted((p.stem for p in (R/"dataset/cache/roi").glob("*.npz") if ".tmp" not in p.name), key=lambda s: s.startswith("ph_")); t0 = time.time()
    with Pool(int(sys.argv[1])) as p:
        for i, (s, n, e, dt) in enumerate(p.imap_unordered(one, ids), 1): print(f"[{i}/{len(ids)}] {s} {n} frames, check {e:.5f}, {dt:.0f}s, total {time.time()-t0:.0f}s", flush=True)
    print("finished", flush=True)
