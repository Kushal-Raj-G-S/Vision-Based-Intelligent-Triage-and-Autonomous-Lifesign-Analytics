import pickle, sys, json
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R/"scripts")); sys.path.insert(0, str(Path(__file__).parent))
from campaign_metrics import *; from rules import *
t = pd.read_stata(R/"dataset/rr_video/peds_bd/Data Respiratory Rate Counting from Video Recording.dta"); T = dict(zip(t.filename.astype(str), t.respiratory_rate.astype(float)))
V = pickle.load(open(R/"dataset/cache/rr_feats_dev.pkl", "rb")); ids = [i for i in json.load(open(R/"research/campaign/splits.json"))["peds_dev"] if i in V]
tr = np.array([T[i] for i in ids]); ship = np.array([V[i]["ship"] for i in ids]); print("constant".ljust(18), fmt(metrics(np.full(len(tr), np.median(tr)), tr, 2, 5)))
for n, f in RULES.items():
    e = np.array([f(V[i]) for i in ids]); d = paired(e, ship, tr, ids, 2000); print(n.ljust(18), fmt(metrics(e, tr, 2, 5)), " vs shipped %+.2f [%+.2f,%+.2f]" % d)
e = np.abs(ship-tr); o = np.argsort(-e)[:14]; print("worst", [(ids[i], round(tr[i], 1), round(ship[i], 1), "x%.2f" % (ship[i]/tr[i])) for i in o]); print("top10%% share %.0f%%" % (100*np.sort(e)[::-1][:25].sum()/e.sum()))
rt = ship/tr; print("half-rate %d double %d of %d errors>5" % (((rt > .42) & (rt < .58)).sum(), ((rt > 1.8) & (rt < 2.2)).sum(), (e > 5).sum()))
S = np.stack([1]) ; near = [min(abs(x[0]-T[i]) for x in V[i]["top"]) for i in ids]; print("oracle over top-12 tiles: MAE %.2f  <=2: %.0f%%" % (np.mean(near), 100*np.mean(np.array(near) <= 2)))
