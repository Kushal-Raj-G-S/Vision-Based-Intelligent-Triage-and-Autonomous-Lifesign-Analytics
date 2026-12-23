"""Shared metrics + subject bootstrap for the opus56 campaign."""
import numpy as np
def metrics(est, tru, within, gross):
    e = np.asarray(est, float); t = np.asarray(tru, float); d = np.abs(e - t)
    return dict(n=len(t), MAE=d.mean(), RMSE=np.sqrt((d**2).mean()), median=np.median(d), within=100*np.mean(d <= within), gross=int((d > gross).sum()),
                slope=float(np.polyfit(t, e, 1)[0]) if np.std(t) > 0 else np.nan)
def fmt(m): return f"n={m['n']:3d} MAE {m['MAE']:5.2f} RMSE {m['RMSE']:5.2f} med {m['median']:5.2f} in {m['within']:4.0f}% gross {m['gross']:3d} slope {m['slope']:5.2f}"
def paired(new, old, tru, subj, B=5000, seed=0):
    """mean subject-level change in absolute error (new - old) and 95% CI, resampling subjects"""
    d = np.abs(np.asarray(new) - tru) - np.abs(np.asarray(old) - tru); subj = np.asarray(subj); u = np.unique(subj)
    S = np.array([d[subj == s].sum() for s in u]); N = np.array([(subj == s).sum() for s in u]); r = np.random.default_rng(seed)
    i = r.integers(0, len(u), (B, len(u))); b = S[i].sum(1) / N[i].sum(1); return d.mean(), *np.percentile(b, [2.5, 97.5])
def ci(est, tru, subj, B=5000, seed=0): return paired(est, tru, tru, subj, B, seed)
