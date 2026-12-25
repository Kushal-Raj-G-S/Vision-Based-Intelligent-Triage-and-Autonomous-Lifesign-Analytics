"""NOT SHIPPED. To rerun: git apply research/rr_wall/d3b_not_shipped.patch first.  PREREG_D, D3b: does 'both walls must move together' free good breathing readings without letting camera shake through?
  venv/Scripts/python.exe research/rr_wall/test_wall.py"""
import sys, glob, json
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R/"research")]
import fullspeed; fullspeed.on()
from core.rr_motion import LiveMotionRR, band_wave
def run(t, names, Y, t0, step=1.0):
    """every reading twice: today's rule, and the both-walls rule (only recomputed where today's rule vetoes - elsewhere they are identical)"""
    e = LiveMotionRR(age_years=30); e.t_anchor = t0; ser = {n: (t, y, None) for n, y in zip(names, Y)}; e.tr = NS(series=lambda ax: ser); A, B = [], []
    def one(te, rule): e.WALLS_TOGETHER = rule; rr, c = e._estimate(te); d = e.details; return te, rr, c, np.nan if d.get("lr_diff") is None else d["lr_diff"], bool(d.get("wall_veto"))
    for te in np.arange(t0+10, t[-1], step): A.append(one(te, None)); B.append(one(te, 0.5) if A[-1][4] else A[-1])
    return np.array(A, float).reshape(-1, 5), np.array(B, float).reshape(-1, 5)
def job(a):
    f, kind = a; z = np.load(f, allow_pickle=True); t = z["t"].astype(float); Y = z["Y"].astype(float); names = [str(n) for n in z["names"]]; n = min(len(t), Y.shape[1]); t, Y = t[:n], Y[:, :n]; t0 = float(z["t_anchor"]) if "t_anchor" in z.files else t[0]
    out = {"real": run(t, names, Y, t0, 1.0 if kind == "live" else 2.0)}
    if kind == "mcd":
        body = [names.index(k) for k in ("l_shoulder", "r_shoulder", "chest") if k in names]; s = np.median([np.std(band_wave(t, Y[i], t[-1], t[-1]-t0-5, .1, .75, 8.0)) for i in body])      # typical real breathing movement of this person
        for rate, m in ((12, 1.), (20, 1.), (15, 3.)): out[f"shake {rate}/min, {m:g}x breathing size"] = run(t, names, Y+m*s*np.sqrt(2)*np.sin(2*np.pi*rate/60*t), t0, 4.0)
    return Path(f).stem if kind == "mcd" else f.split("/")[-3], kind, out
if __name__ == "__main__":
    L = [(str(f), "mcd") for f in sorted((R/"dataset/cache/mcd_motion").glob("*.npz"))]+[(f.replace("\\", "/"), "live") for f in glob.glob(str(R/"poc/patients/*/*_live/rr_motion.npz"))]
    with Pool(6) as p: X = list(p.imap_unordered(job, L))
    never = freed = still = 0; an, af = [], []; shake = {}
    for n, k, o in X:
        a, b = o["real"]
        if k == "mcd":
            fr = (a[:, 4] > 0) & (b[:, 4] == 0); nv = a[:, 4] == 0; an += list(a[nv, 3]); af += list(a[fr, 3]); still += int((b[:, 4] > 0).sum())
            for s, (u, v) in o.items():
                if s != "real": q = shake.setdefault(s, [0, 0]); q[0] += int((u[:, 4] > 0).sum()); q[1] += int(((u[:, 4] > 0) & (v[:, 4] > 0)).sum())
        else:
            md = lambda x: "%d shown, median %.1f" % ((x[:, 2] >= 30).sum(), np.median(x[x[:, 2] >= 30, 1])) if (x[:, 2] >= 30).any() else "none"
            line = f"live {n[:28]:28s} now {md(a)} | proposed {md(b)}"
            if n.startswith("Manoj"):                                                     # paced 10 (5.05-50.09 s) then 20
                for nm, x in (("now", a), ("proposed", b)):
                    g = x[(x[:, 2] >= 30)]; tr = np.where(g[:, 0] < 50.1, 10., 20.); ok = ((g[:, 0] > 25) & (g[:, 0] < 50)) | (g[:, 0] > 70.5); line += f" | {nm} error {np.abs(g[ok, 1]-tr[ok]).mean():.2f} on {ok.sum()}"
            print(line)
    an, af = np.array(an), np.array(af); A = lambda x: 100*np.mean(x[np.isfinite(x)] <= 2)
    print(f"MCD: never vetoed {len(an)} readings, shoulders agree {A(an):.0f}% | freed by the both-walls rule {len(af)}, agree {A(af):.0f}% | still vetoed {still}")
    for s, (u, v) in shake.items(): print(f"{s}: vetoed today {u}, still vetoed {v} ({100*v/max(u,1):.1f}%)")
