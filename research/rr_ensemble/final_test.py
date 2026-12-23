"""ONE-SHOT final test on the 77 never-processed children. Uses the shipped module core/rr_judge.py. Refuses to run twice."""
import os; os.environ["OMP_NUM_THREADS"] = "1"
from cv_clips import *; sys.path.insert(0, str(R)); from core import rr_judge as J; import feats, a5; from rules import nrm, sharp
OUT = R/"research/campaign/FINAL_B.json"
def one(a):
    n, age = a; z = np.load(R/f"dataset/cache/peds_motion_test/{n}_g4.npz"); _, v = feats.video(R/f"dataset/cache/peds_motion_test/{n}_g4.npz"); t5 = [x[0] for x in v["top"][:5]]
    return n, J.estimate(z["t"], z["names"], z["Y"], z["X"], z["I"], age)[0], v["ship"], v["best"], np.mean(t5), np.median(t5)
if __name__ == "__main__":
    if OUT.exists(): sys.exit("final test already used")
    sp = json.load(open(R/"research/campaign/splits.json")); t = pd.read_stata(R/"dataset/rr_video/peds_bd/Data Respiratory Rate Counting from Video Recording.dta"); AG = dict(zip(t.filename.astype(str), t.age.astype(float))); T = truth(); ids = sp["peds_test"]
    with Pool(8) as p: r = {x[0]: x[1:] for x in p.imap_unordered(one, [(i, AG[i]) for i in ids])}
    tr = np.array([T[i] for i in ids]); E = np.array([r[i] for i in ids], float); const = np.median([T[i] for i in sp["peds_dev"]]); M = {"judge A5": E[:, 0], "SHIPPED": E[:, 1], "best tile": E[:, 2], "mean top5": E[:, 3], "median top5": E[:, 4], "constant (dev median)": np.full(len(tr), const)}
    q = np.quantile(tr, [1/3, 2/3]); res = {}
    for k, e in M.items():
        m = metrics(e, tr, 2, 5); d = paired(e, E[:, 1], tr, ids, 10000); c = ci(e, tr, ids, 10000); lo, hi = np.abs(e-tr)[tr <= q[0]].mean(), np.abs(e-tr)[tr >= q[1]].mean(); res[k] = dict(m, ci=c, vs_shipped=d, low_tertile=lo, high_tertile=hi)
        print(k.ljust(22), fmt(m), "CI [%.2f,%.2f] vs shipped %+.2f [%+.2f,%+.2f] low %.1f high %.1f" % (c[1], c[2], *d, lo, hi))
    json.dump(dict(res=res, per_video={i: dict(truth=T[i], judge=r[i][0], shipped=r[i][1]) for i in ids}), open(OUT, "w"), default=float, indent=1)
