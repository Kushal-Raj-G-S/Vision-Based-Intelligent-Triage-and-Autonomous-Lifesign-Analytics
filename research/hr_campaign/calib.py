import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import *; from sklearn.isotonic import IsotonicRegression; from sklearn.linear_model import HuberRegressor
ids = sorted(RS); t, ship, sub, ver, cond = info(ids); report("SHIPPED", ship, ids)
sel = np.array([f(RS[i], "selector_argmax") for i in ids]); trk = np.array([f(D4[i], "oof") for i in ids])
for n, F in (("offset", lambda x, y: (lambda b: lambda z: z+b)(np.median(y-x))), ("linear (robust)", lambda x, y: (lambda m: lambda z: m.predict(z[:, None]))(HuberRegressor().fit(x[:, None], y))), ("isotonic", lambda x, y: IsotonicRegression(out_of_bounds="clip").fit(x, y).predict)):
    e = np.zeros(len(t))
    for u in np.unique(sub): m = sub != u; e[~m] = F(ship[m], t[m])(ship[~m])
    report("C1 "+n, e, ids)
print("disagreement |sel-trk| vs error corr %.2f" % np.corrcoef(abs(sel-trk), abs(ship-t))[0, 1])
