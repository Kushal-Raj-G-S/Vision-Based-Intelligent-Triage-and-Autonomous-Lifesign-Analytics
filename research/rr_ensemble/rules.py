"""Rule-based candidates A1-A4 and baselines. est(name -> function(video dict) -> rate per minute)."""
import numpy as np
F = np.arange(0.25, 1.40 + 1e-9, 0.005); N = 1e-12
def pk(P):
    k = int(np.argmax(P))
    if 0 < k < len(P)-1:
        a, b, c = P[k-1], P[k], P[k+1]; d = 0.5*(a-c)/(a-2*b+c+N); return 60*(F[k]+0.005*np.clip(d, -.5, .5))
    return 60*F[k]
def nrm(S, e): P = S*F**(2*0+e); return P/(P.sum(-1, keepdims=True)+N)
def sharp(P):                                          # share of power within +-3/min of the peak
    k = P.argmax(-1); return np.array([p[max(0, i-10):i+11].sum() for p, i in zip(P, k)])
def fuse(S, e=2, g=2): P = nrm(S, e); q = sharp(P); return (q[:, None]**g*P).sum(0)
def vote(v, tol=2.0):
    r = np.array([x[0] for x in v["top"]]); c = [(np.abs(r-x) <= tol).sum() for x in r]; m = np.abs(r-r[int(np.argmax(c))]) <= tol; return np.median(r[m])
def quality(v, e=2):                                   # A2: concentration over time: a tile is good if its windowed peaks repeat
    Pw = nrm(v["Sw"], e); r = 60*F[Pw.argmax(-1)]; med = np.median(r, 0); st = np.mean(np.abs(r-med) <= 3, 0); P = nrm(v["S"], e); return pk((st[:, None]**2*sharp(P)[:, None]**2*P).sum(0))
def merge(v, e=1): P = np.stack([p for p, s, _ in v["pc"]]); return pk(fuse(P, e-1 if e else 0))     # pcs are already velocity
def winavg(v, e=2, g=2): Pw = nrm(v["Sw"], e); q = np.stack([sharp(p) for p in Pw]); L = (q[..., None]**g*Pw).sum(1); L /= L.sum(1, keepdims=True); return pk(L.mean(0))
def viterbi(v, e=2, pen=0.15):                         # A4
    Pw = nrm(v["Sw"], e); L = np.stack([(sharp(p)[:, None]**2*p).sum(0) for p in Pw]); L = np.log(L/L.sum(1, keepdims=True)+1e-5); J = -pen*np.abs(np.subtract.outer(np.arange(len(F)), np.arange(len(F))))*0.5
    d = L[0]; back = []
    for l in L[1:]: m = d[:, None]+J; b = m.argmax(0); back.append(b); d = m.max(0)+l
    k = int(d.argmax()); path = [k]
    for b in back[::-1]: k = int(b[k]); path.append(k)
    return 60*np.median(F[path])
RULES = {"SHIPPED fuse_all": lambda v: v["ship"], "best tile": lambda v: v["best"], "mean top5": lambda v: np.mean([x[0] for x in v["top"][:5]]),
 "median top5": lambda v: np.median([x[0] for x in v["top"][:5]]), "A1 vote": vote, "A2 quality e2": quality, "A2 quality e3": lambda v: quality(v, 3),
 "A3 merge pc e1": lambda v: merge(v, 1), "A3 merge pc e2": lambda v: merge(v, 2), "A4 viterbi": viterbi, "A4 viterbi e3": lambda v: viterbi(v, 3),
 "winavg e2": winavg, "winavg e3": lambda v: winavg(v, 3), "fuse e3": lambda v: pk(fuse(v["S"], 3)), "fuse e2 g4": lambda v: pk(fuse(v["S"], 2, 4)), "fuse raw+cmr": lambda v: pk(fuse(np.concatenate([v["S"], v["Sraw"]]), 2)),
 "fuse+winavg+pc": lambda v: np.median([v["ship"], winavg(v), merge(v, 2)])}
