"""Adult live breathing recordings (tools/breath_studio.py): error of every shown reading and of the number on the live gauge, by confidence,
and whether a stricter confidence gate would help (chosen on the other sessions, judged on the one left out).
  venv/Scripts/python.exe research/rr_adult/analyse.py [figure.png]"""
import sys, json, glob
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R/"tools")]; import breath_studio as B
D = []
for f in sorted(glob.glob(str(R/"dataset/adult_live/*/breath_*/session.json"))):
    s = json.load(open(f)); z = Path(f).with_name("rr_motion.npz")
    if not s["spans"] or not z.exists(): continue
    lg = np.load(z)["log"]; tr = np.array([B.truth(s["spans"], s["taps"], t) for t in lg[:, 0]]); h, g = [], []
    for t, r, c, *_ in lg:                                    # the gauge: median of the last 8 accepted readings
        if c >= 30: h.append(r)
        g.append(np.median(h[-8:]) if h else np.nan)
    span = np.array([next((i for i, p in enumerate(s["spans"]) if p["start"] <= t <= p["stop"]+.5), -1) for t in lg[:, 0]]); D.append(dict(k=s["session"], t=lg[:, 0], r=lg[:, 1], c=lg[:, 2], lr=lg[:, 3], tr=tr, g=np.array(g), sp=span, spans=s["spans"]))
cat = lambda k: np.concatenate([d[k] for d in D]); r, c, tr, g = (cat(k) for k in ("r", "c", "tr", "g")); ok = np.isfinite(tr); sh = ok & (c >= 30); e = np.abs(r-tr); f = lambda x: f"mean {x.mean():.2f} median {np.median(x):.2f} within 2: {100*np.mean(x <= 2):.0f}%"
print(f"{len(D)} sessions, {ok.sum()} readings with a known answer, {sh.sum()} shown ({100*sh.sum()/ok.sum():.0f}%)"); print("shown readings:", f(e[sh])); q = ok & np.isfinite(g); print("number on the gauge (lags more):", f(np.abs(g-tr)[q])); A = np.polyfit(tr[sh], r[sh], 1); print(f"slope of app against truth {A[0]:.2f} (1 = follows perfectly), correlation {np.corrcoef(tr[sh], r[sh])[0, 1]:.2f}")
P = [(d["k"], p, np.abs(d["r"]-d["tr"])[(d["sp"] == i) & np.isfinite(d["tr"]) & (d["c"] >= 30)], d["r"][(d["sp"] == i) & np.isfinite(d["tr"]) & (d["c"] >= 30)], d["tr"][(d["sp"] == i) & np.isfinite(d["tr"]) & (d["c"] >= 30)]) for d in D for i, p in enumerate(d["spans"])]; P = [p for p in P if len(p[2])]
m = np.array([p[2].mean() for p in P]); print(f"{len(P)} parts: mean of part errors {m.mean():.2f}, median {np.median(m):.2f}, parts under 1: {(m < 1).sum()}, worst: {[(p[0], B.say(p[1])[:16], round(x, 1)) for x, p in sorted(zip(m, P), key=lambda a: -a[0])[:4]]}")
steady = [(p[1]["rate"], np.median(p[3])) for p in P if p[1]["kind"] == "paced" and p[1]["rate"] == p[1]["end"]]; a = np.array(steady); print(f"steady parts: {len(a)}, speeds {sorted(set(int(x) for x in a[:, 0]))}, median reading off by {np.median(np.abs(a[:, 0]-a[:, 1])):.2f}, within 1 of the truth in {np.sum(np.abs(a[:, 0]-a[:, 1]) <= 1)}")
print("by confidence:", " | ".join(f"{lo}-{hi}: n={k.sum()} {e[k].mean():.2f}" for lo, hi in ((0, 30), (30, 40), (40, 55), (55, 75), (75, 101)) for k in [ok & (c >= lo) & (c < hi)] if k.any()))
for G in (30, 35, 40, 45, 50, 55): k = ok & (c >= G); print(f"   gate {G}: shows {100*k.sum()/ok.sum():.0f}%, error {e[k].mean():.2f}, over 5: {100*np.mean(e[k] > 5):.1f}%")
if len(sys.argv) > 1:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; fig, ax = plt.subplots(figsize=(6.4, 6), layout="constrained"); ax.plot([5, 35], [5, 35], color="#191919", lw=1.5, label="perfect"); ax.fill_between([5, 35], [3, 33], [7, 37], color="#eeeeee", label="within 2")
    ax.scatter(a[:, 0], a[:, 1], s=70, color="#f26b1d", zorder=3, label="one 45 s part (median reading)"); ax.set(xlabel="true breaths per minute (the circle)", ylabel="app, live webcam", xlim=(5, 35), ylim=(5, 35), title=f"One adult, {len(a)} steady parts"); ax.legend(loc="upper left"); ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25); fig.savefig(sys.argv[1], dpi=130)
