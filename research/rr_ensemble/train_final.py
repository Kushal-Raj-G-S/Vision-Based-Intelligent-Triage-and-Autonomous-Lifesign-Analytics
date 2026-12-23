"""Train the frozen A5 configuration on all dev children, export numpy trees, check parity with sklearn and with the CV tables."""
import os; os.environ["OMP_NUM_THREADS"] = "4"
from cv_clips import *; sys.path.insert(0, str(R)); from export_hr_selector import export_trees
from core import rr_judge as J; from core.hr_ensemble import TreeEnsemble
if __name__ == "__main__":
    D = data(str(R/"dataset/cache/rr_tabs_dev.pkl")); T = truth(); ids = sorted(D); assert set(ids) == set(json.load(open(R/"research/campaign/splits.json"))["peds_dev"])
    ms = [fit(D, T, ids, ("full", "a", "b", "c"), "c", s) for s in (100, 101)]; A = {"n_models": len(ms)}
    for i, m in enumerate(ms):
        e = export_trees(m); A.update({f"m{i}_{k}": v for k, v in e.items()}); X = np.concatenate([D[j]["full"][1] for j in ids]); print("parity %.1e" % np.abs(TreeEnsemble(e).predict_proba(X)-m.predict_proba(X)[:, 1]).max())
    np.savez_compressed(R/"models/rr_judge.npz", **A)
    for j in ids[:3]:
        z = np.load(R/f"dataset/cache/peds_motion/{j}_g4.npz"); c, x = J.table(J._clip(z, "b"), D[j]["b"][1][0, 1]); print(j, "core table == research table:", np.allclose(c, D[j]["b"][0], atol=1e-3) and np.allclose(x, D[j]["b"][1], rtol=1e-3, atol=1e-3), J.estimate(z["t"], z["names"], z["Y"], z["X"], z["I"], D[j]["b"][1][0, 1]), "truth", T[j])
