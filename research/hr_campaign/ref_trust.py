"""Per-second trust of the TRAINING label (reference signals only): UBFC-Phys = the wristband's 20 s spectral reading agrees within 6 BPM with the
label at that moment; UBFC-rPPG = label within 40-180 and not an oximeter dropout. -> dataset/cache/ref_trust.npz (session -> 0/1 per second)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import *; import hr_data; from scipy import signal as sp
def phys(s, T):
    fs = 64.; x = np.array([float(v) for v in open(s["gt_path"]).read().split()]); y = sp.sosfiltfilt(sp.butter(3, [.6, 6], "band", fs=fs, output="sos"), x); W = int(20*fs); g = np.arange(.7, 3, .01); fr = np.fft.rfftfreq(16384, 1/fs); r = np.load(R/f"dataset/cache/roi/{s['id']}.npz"); out = np.zeros(T)
    for k in range(T):
        a = int(np.clip((k+.5)*fs-W/2, 0, len(y)-W)); P = np.abs(np.fft.rfft(y[a:a+W]*np.hanning(W), 16384))**2; gt = np.interp(k, r["gt_t"], r["gt_hr"])
        p = np.interp(g, fr, P)+.5*np.interp(2*g, fr, P); out[k] = abs(60*g[p.argmax()]-gt) <= 6
    return out
if __name__ == "__main__":
    o = {}
    for s in hr_data.discover():
        r = np.load(R/f"dataset/cache/roi/{s['id']}.npz"); T = int(json.loads(str(r["meta"]))["duration_s"])+1
        if s["gt_kind"] == "phys": o[s["id"]] = phys(s, T)
        else: h = np.interp(np.arange(T), r["gt_t"], r["gt_hr"]); m = np.median(h[(h > 40) & (h < 180)]); o[s["id"]] = ((h > 40) & (h < 180) & (np.abs(h-m) < 35)).astype(float)
    np.savez(R/"dataset/cache/ref_trust.npz", **o); ph = [k for k in o if k.startswith("ph")]
    for c, n in (("T1", "rest"), ("T2", "speech"), ("T3", "arithmetic")): print(n, "trusted seconds %.0f%%" % (100*np.mean([o[k].mean() for k in ph if k.endswith(c)])))
