"""Round 2: fine-tune the simulator-pretrained SpecTracker on whole-face spectra. 8 folds by person, scored only on unseen people.
  tools/gpu_lab/venv/Scripts/python.exe research/hr_campaign/tracker2.py            (needs CUDA; --cpu-smoke = 1-minute plumbing test)"""
import copy, csv, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R/"scripts"), str(R/"research")]
import fullspeed; fullspeed.on()
import hr_deep3 as H3, hr_deep4 as H4
SM = "--cpu-smoke" in sys.argv; dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type == "cpu" and not SM: sys.exit("CUDA not available - restart the laptop first")
C = R/"dataset/cache"; L = 11; BP = np.arange(.7, 3.0001, .02)*60; RS = {r["session"]: r for r in csv.DictReader(open(C/"results_sessions.csv"))}; ids = sorted(RS)[:: 12 if SM else 1]
nz = lambda x: x/(x.max(-1, keepdims=True)+1e-9)
def sess(i):
    v = {}
    for k in ("haar", "mp"): z = np.load(C/f"grid_spec_{k}/{i}.npz"); v[k] = nz(z["S300"][:, [1, 0]]).astype(np.float32); gt = z["gt300"]
    q = np.load(C/f"feat/{i}.npz"); T = len(gt); j = np.clip(np.searchsorted(q["t"], np.arange(T)+10.0), 0, len(q["t"])-1); v["old"] = nz(np.stack([q["chrom_spec"][j], q["pos_spec"][j]], 1)).astype(np.float32); return v, gt.astype(np.float32)
D = {i: sess(i) for i in ids}; seq = lambda T: np.clip(np.arange(T)[:, None]-(L-1)+np.arange(L)[None], 0, T-1)
def tune(tr, views, seed, epochs):
    torch.manual_seed(seed); net = H4.SpecTracker().to(dev); net.load_state_dict(torch.load(R/"dataset/models/hr_tracker_pretrained.pt", map_location=dev)); net.train(); X, I, Y, o = [], [], [], 0
    for i in tr:
        v, gt = D[i]; ok = np.where(np.isfinite(gt))[0]
        for k in views: X.append(v[k]); I.append(seq(len(gt))[ok]+o); Y.append(gt[ok]/60); o += len(gt)
    X = torch.from_numpy(np.concatenate(X)).to(dev); I = torch.from_numpy(np.concatenate(I)).to(dev); Y = torch.from_numpy(np.concatenate(Y)).to(dev); n, b = len(I), 128; st = max(1, epochs*n//b)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-4, total_steps=st)
    for _ in range(st):
        j = torch.randint(0, n, (b,), device=dev); a = torch.where(torch.rand(b, device=dev) < .8, torch.exp(torch.empty(b, device=dev).uniform_(np.log(.85), np.log(1.2))), torch.ones(b, device=dev))
        x = H3.stretch_t(X[I[j]].reshape(b, 2*L, 116), a).reshape(b, L, 2, 116); h = Y[j]*a; ok = (h >= .7) & (h <= 3.0); loss = -(H3.target_t(h, dev)[ok]*F.log_softmax(net(x[ok]), 1)).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()
@torch.no_grad()
def post(nets, i, views):
    v, gt = D[i]; return sum(F.softmax(m(torch.from_numpy(v[k][seq(len(gt))]).to(dev)), 1) for m in nets for k in views).cpu().numpy()/len(nets)/len(views)
def iqm(x): a, b = np.percentile(x, [25, 75]); return float(np.median(x[(x >= a-1.5*(b-a)) & (x <= b+1.5*(b-a))]))
sub = np.array([RS[i]["subject"] for i in ids]); u = np.unique(sub); fo = dict(zip(u, np.random.default_rng(11).permutation(len(u)) % (2 if SM else 8))); out = {i: {} for i in ids}; t0 = time.time()
for k in range(1 if SM else 8):
    tr = [i for i, s in zip(ids, sub) if fo[s] != k]; te = [i for i, s in zip(ids, sub) if fo[s] == k]
    for nm, tv, ev in (("C2", ("haar",), ("haar",)), ("C2b", ("haar", "mp", "old"), ("haar", "old"))):
        nets = [tune(tr, tv, 100*k+s, .1 if SM else (8 if nm == "C2" else 4)) for s in range(1 if SM else 3)]
        for i in te: P = post(nets, i, ev); out[i][nm] = iqm(BP[P.argmax(1)]); out[i][nm+"_conf"] = float(P.max(1).mean())
    print(f"fold {k+1} done {time.time()-t0:.0f}s on {dev}", flush=True)
if SM: print("smoke ok", {i: round(v["C2b"]) for i, v in out.items() if v})
else: json.dump(out, open(C/"hr_tracker2_oof.json", "w")); print("saved", len(out))
