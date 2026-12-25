"""PREREG_D: SpecTracker with the shipped recipe (hr_deep4.finetune, 8 epochs), 8 folds by person, 2 seeds, every pick kept. Needs the GPU venv:
  tools/gpu_lab/venv/Scripts/python.exe research/hr_trust/cv_tracker.py feat_old feat_clean feat_steady   -> dataset/cache/trust_trk_<feat>.npz"""
import argparse, subprocess, sys, time
while subprocess.run([sys.executable, "-c", "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"]).returncode: print("waiting for the graphics card", flush=True); time.sleep(20)
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R/"scripts"), str(R/"research")]
import fullspeed; fullspeed.on()
import hr_deep4 as H4, hr_deep2 as D2
from hr_deep import CACHE, load_truth
dev = torch.device("cuda"); torch.set_num_threads(2); truth = load_truth(); SEEDS = 2
def folds(sub): u = np.unique(sub); return dict(zip(u, np.random.default_rng(11).permutation(len(u)) % 8))
def real(feat, roi): return H4.load_real(argparse.Namespace(feat=str(CACHE/feat), roi=str(CACHE/roi)), truth)
@torch.no_grad()
def picks(nets, s):
    ks = np.arange(150, len(s["X"]), 15)                                                   # every 15 cycles, as the app does
    if not len(ks): return np.zeros((3, 0), np.float32)
    P = sum(F.softmax(n(torch.from_numpy(s["X"][H4.seq_index(ks, len(s["X"]))]).to(dev)), 1) for n in nets).cpu().numpy()/len(nets); return np.stack([D2.GBPM[P.argmax(1)], P.max(1), ks]).astype(np.float32)
net0 = H4.SpecTracker().to(dev); net0.load_state_dict(torch.load(R/"dataset/models/hr_tracker_pretrained.pt", map_location=dev)); net0.eval()
W = real("feat_wall", "roi_wall") if (CACHE/"feat_wall").exists() else []; t0 = time.time()
for feat in sys.argv[1:]:
    S = real(feat, "roi"); fo = folds(np.array([s["subject"] for s in sorted(S, key=lambda s: s["id"])])); out = {}
    for k in range(8):
        nets = [H4.finetune(net0, [s for s in S if fo[s["subject"]] != k], 8, dev, seed=10*k+r) for r in range(SEEDS)]
        for pre, L in (("", S), ("wall:", W)): out.update({pre+s["id"]: picks(nets, s) for s in L if fo.get(s["subject"]) == k})
        print(f"{feat} fold {k+1}/8 {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(CACHE/f"trust_trk_{feat}.npz", **out)
print("finished", flush=True)
