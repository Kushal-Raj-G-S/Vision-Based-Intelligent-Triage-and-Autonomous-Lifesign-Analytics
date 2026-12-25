"""Does hair on the forehead cost accuracy? Share of dark (hair) pixels in the forehead patch vs the out-of-fold error of the new version.
  venv/Scripts/python.exe research/hr_trust/forehead.py <contact sheet folder>"""
import sys, io, json, contextlib
from multiprocessing import Pool
from pathlib import Path
with contextlib.redirect_stdout(io.StringIO()): import score as S
import numpy as np
R = S.R; C = R/"dataset/cache"
def look(sid):
    import cv2; cv2.setNumThreads(1); z = np.load(C/f"roi_steady/{sid}.npz"); v = np.flatnonzero(z["valid"]); cap = cv2.VideoCapture(json.loads(str(z["meta"]))["video"]); h, pic = [], None
    for i in v[(np.array([.25, .5, .75])*(len(v)-1)).astype(int)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = cap.read()
        if not ok: continue
        x, y, x2, y2 = (int(q) for q in z["box"][i]); w = x2-x; g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(float); P = lambda a, b, c, d: g[max(0, y+int(b*w)):y+int((b+d)*w), max(0, x+int(a*w)):x+int((a+c)*w)]
        fh, ck = P(.25, .05, .5, .2), np.r_[P(.15, .45, .3, .2).ravel(), P(.55, .45, .3, .2).ravel()]
        if fh.size and ck.size: h.append(100*np.mean(fh < .55*np.median(ck)))
        if pic is None: pic = f[max(0, y-int(.25*w)):y2+int(.05*w), max(0, x):x2].copy(); cv2.rectangle(pic, (int(.25*w), int(.3*w)), (int(.75*w), int(.5*w)), (0, 200, 255), 2); pic = cv2.resize(pic, (150, 195))
    return sid, float(np.median(h)) if h else np.nan, pic
if __name__ == "__main__":
    import cv2
    with Pool(8) as p: L = p.map(look, S.ids, chunksize=2)
    hair = np.array([l[1] for l in L]); A = S.A["steady"][""]; e = np.abs(S.E["steady"]-S.t); old = np.abs(S.E["paint"]-S.t); ag = np.array([S.agree(*A[i]) for i in S.ids]); ok = np.isfinite(hair); from scipy.stats import spearmanr
    print("hair vs error, rank correlation: all %.2f (p=%.2f)" % spearmanr(hair[ok], e[ok]), "| hair vs agreement %.2f (p=%.3f)" % spearmanr(hair[ok], ag[ok]))
    for nm, m in (("all videos", ok), ("at rest / still (UBFC-rPPG)", ok & (S.cond == "rppg")), ("UBFC-Phys", ok & (S.cond != "rppg")), ("reference verified", ok & S.ver)):
        for lab, q in (("clear (<5% hair)", hair < 5), ("some (5-30%)", (hair >= 5) & (hair < 30)), ("covered (>=30%)", hair >= 30)):
            k = m & q; print(f"  {nm:28s} {lab:17s} n={k.sum():3d} people {len(set(S.sub[k])):2d} | error {e[k].mean() if k.any() else np.nan:5.2f} median {np.median(e[k]) if k.any() else np.nan:5.2f} | agreement {ag[k].mean() if k.any() else np.nan:3.0f}%")
    c, h = ok & (hair < 5), ok & (hair >= 30); u = np.unique(S.sub); g = np.random.default_rng(0); B = []
    for _ in range(4000): m = np.concatenate([np.flatnonzero(S.sub == s) for s in g.choice(u, len(u))]); a, b = m[c[m]], m[h[m]]; B.append(e[b].mean()-e[a].mean()) if len(a) and len(b) else None
    print("covered minus clear, error difference %.2f, 95%% range [%.2f, %.2f]" % (e[h].mean()-e[c].mean(), *np.percentile(B, [2.5, 97.5])))
    i5 = S.ids.index("d2_subject5"); print(f"subject5: hair {hair[i5]:.0f}%, unseen-person error {e[i5]:.1f}, agreement {ag[i5]:.0f}%")
    r = [i for i in np.argsort(-ag) if ok[i] and S.cond[i] == "rppg" and hair[i] < 5][:12]; print("clear forehead, steadiest:"); [print(f"   {S.ids[i]:18s} hair {hair[i]:3.0f}% true {S.t[i]:5.1f} unseen-person answer {S.E['steady'][i]:5.1f} error {e[i]:.1f} agreement {ag[i]:.0f}%") for i in r]
    o = [i for i in np.argsort(hair) if S.cond[i] == "rppg" and L[i][2] is not None]; T = []
    for i in o: q = L[i][2].copy(); cv2.rectangle(q, (0, 0), (150, 30), (0, 0, 0), -1); cv2.putText(q, S.ids[i].replace("_subject", " s"), (4, 12), 0, .4, (255, 255, 255), 1); cv2.putText(q, f"hair {hair[i]:.0f}% err {e[i]:.1f}", (4, 26), 0, .4, (0, 255, 255), 1); T.append(q)
    while len(T) % 10: T.append(np.zeros_like(T[0]))
    cv2.imwrite(str(Path(sys.argv[1])/"foreheads.jpg"), np.vstack([np.hstack(T[k:k+10]) for k in range(0, len(T), 10)]))
