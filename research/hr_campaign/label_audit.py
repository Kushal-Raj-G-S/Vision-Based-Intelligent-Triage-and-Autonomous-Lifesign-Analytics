"""Reference-ONLY audit of UBFC-Phys truth (E4 wristband BVP, 64 Hz). Uses no camera estimate.
repo truth = median beat interval. Second opinion = median over 20 s windows of the spectral fundamental (peak of P(f)+P(2f)).
quality = median share of 0.7-3 Hz power within +-6 BPM of that peak or its double."""
import json, sys, csv
from pathlib import Path
import numpy as np
from scipy import signal as sp
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R/"scripts")); import hr_data
def audit(path, fs=64.0):
    x = np.array([float(v) for v in open(path).read().split()]); sos = sp.butter(3, [0.6, 6], "band", fs=fs, output="sos"); y = sp.sosfiltfilt(sos, x)
    W = int(20*fs); f = np.fft.rfftfreq(8192*2, 1/fs); g = np.arange(0.7, 3.0, 0.005); out = []; q = []
    for a in range(0, len(y)-W+1, int(5*fs)):
        P = np.abs(np.fft.rfft(y[a:a+W]*np.hanning(W), 8192*2))**2; p1 = np.interp(g, f, P); p2 = np.interp(2*g, f, P); s = p1 + 0.5*p2; k = np.argmax(s); out.append(60*g[k])
        band = p1.sum(); q.append((p1[np.abs(g-g[k]) <= 0.1].sum())/band)
    return np.median(out), np.percentile(out, 75)-np.percentile(out, 25), np.median(q)
if __name__ == "__main__":
    rows = []
    for s in hr_data.discover():
        if s["gt_kind"] != "phys": continue
        sp_hr, iqr, q = audit(s["gt_path"]); rows.append(dict(session=s["id"], repo_truth=round(hr_data.session_gt(s), 2), spectral=round(sp_hr, 2), iqr=round(iqr, 1), quality=round(q, 3)))
    with open(R/"research/campaign/label_audit_phys.csv", "w", newline="") as fh: w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    d = np.array([abs(r["repo_truth"]-r["spectral"]) for r in rows]); print("n", len(d), "| repo vs spectral: mean diff %.2f median %.2f  >5: %d  >10: %d" % (d.mean(), np.median(d), (d>5).sum(), (d>10).sum()))
    for r in sorted(rows, key=lambda r: -abs(r["repo_truth"]-r["spectral"]))[:16]: print(r)
    print("lowest quality:"); [print(r) for r in sorted(rows, key=lambda r: r["quality"])[:8]]
