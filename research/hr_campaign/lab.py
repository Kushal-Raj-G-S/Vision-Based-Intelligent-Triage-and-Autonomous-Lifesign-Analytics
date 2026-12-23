"""HR campaign lab: rule baselines per signal and the learned candidate selector, dev sessions only unless told otherwise."""
import os, sys, json, csv, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R/"scripts"), str(R/"research"), str(Path(__file__).parent)]
import fullspeed; fullspeed.on()
from campaign_metrics import *; from spectra import SIG, GRID
B = GRID*60; f = lambda r, k: float(r[k]) if r.get(k) else np.nan
RS = {r["session"]: r for r in csv.DictReader(open(R/"dataset/cache/results_sessions.csv"))}; D4 = {r["session"]: r for r in csv.DictReader(open(R/"dataset/cache/results_deep4_sessions.csv"))}
AU = {r["session"]: r for r in csv.DictReader(open(R/"research/campaign/label_audit_phys.csv"))}
def info(ids):
    t = np.array([f(RS[i], "truth_cleaned") for i in ids]); ship = np.array([(f(RS[i], "selector_argmax")+f(D4[i], "oof"))/2 for i in ids]); sub = np.array([RS[i]["subject"] for i in ids])
    ver = np.array([abs(f(AU[i], "repo_truth")-f(AU[i], "spectral")) <= 5 if i in AU else RS[i]["reference_unreliable"] == "0" for i in ids]); cond = np.array([RS[i]["condition"] if i in AU else "rppg" for i in ids])
    return t, ship, sub, ver, cond
def load(i, key="haar"):
    z = np.load(R/f"dataset/cache/grid_spec_{key}/{i}.npz"); return {k: z[k] for k in z.files}
def iqm(x):
    x = np.asarray(x, float); a, b = np.percentile(x, [25, 75]); return np.median(x[(x >= a-1.5*(b-a)) & (x <= b+1.5*(b-a))])
def rules(z):
    o = {}
    for W in (300, 600):
        if f"S{W}" not in z: continue
        S = z[f"S{W}"]/(z[f"S{W}"].max(-1, keepdims=True)+1e-12); Q = z[f"Q{W}"]
        for j, s in enumerate(SIG): o[f"{s} W{W//30} med"] = iqm(B[S[:, j].argmax(-1)]); o[f"{s} W{W//30} avg"] = B[(Q[:, j, None]**2*S[:, j]).mean(0).argmax()]
        L = np.log(S+0.02).mean(1); o[f"geo W{W//30} med"] = iqm(B[L.argmax(-1)]); o[f"geo W{W//30} avg"] = B[L.mean(0).argmax()]
    return o
def report(n, e, ids, extra=True):
    t, ship, sub, ver, cond = info(ids); e = np.asarray(e); s = f"{n:26s} {fmt(metrics(e, t, 5, 20))}" + " vs ship %+.2f [%+.2f,%+.2f]" % paired(e, ship, t, sub, 2000)
    if extra: s += " | verif %.2f sp %.1f ar %.1f rest %.1f rppg %.1f" % ((abs(e-t)[ver].mean(),)+tuple(abs(e-t)[cond == c].mean() if (cond == c).any() else np.nan for c in ("speech", "arithmetic", "rest", "rppg")))
    print(s, flush=True)
def dev(key="haar"): return [i for i in json.load(open(R/"research/campaign/splits.json"))["hr_dev_sessions"] if (R/f"dataset/cache/grid_spec_{key}/{i}.npz").exists()]
if __name__ == "__main__":
    ids = dev(sys.argv[1] if len(sys.argv) > 1 else "haar"); O = [rules(load(i, sys.argv[1] if len(sys.argv) > 1 else "haar")) for i in ids]; print(len(ids), "dev sessions"); t, ship, *_ = info(ids); report("SHIPPED", ship, ids); report("classical", [f(RS[i], "classical") for i in ids], ids); report("constant", np.full(len(ids), np.median(t)), ids)
    ks = [k for k in O[0] if all(k in o for o in O)]
    for k in sorted(ks, key=lambda k: np.mean(np.abs(np.array([o[k] for o in O])-t)))[:14]: report(k, [o[k] for o in O], ids)
