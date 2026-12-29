import numpy as np
from rig import I, NAMES
from solver import rigid
BODY = [i for i, n in enumerate(NAMES) if n[:2] not in ("ix", "pk")]
ANG = [(a+s, b+s, c+s) for s in "LR" for a, b, c in [("sh", "el", "wr"), ("hip", "kn", "an"), ("el", "sh", "hip"), ("sh", "hip", "kn")]]


def angles(X):
    o = []
    for a, b, c in ANG:
        u, v = X[:, I[a]]-X[:, I[b]], X[:, I[c]]-X[:, I[b]]
        o.append(np.degrees(np.arccos(np.clip((u*v).sum(1)/np.linalg.norm(u, axis=1)/np.linalg.norm(v, axis=1), -1, 1))))
    return np.stack(o, 1)


def score(X, G, occ=None):
    """One rigid alignment for the whole clip: drift and wrong scale still count as error."""
    Rm, t, _ = rigid(X[:, BODY].reshape(-1, 3), G[:, BODY].reshape(-1, 3)); Y = X@Rm.T+t
    e = np.linalg.norm(Y-G, axis=-1)*100
    r = dict(joint=e[:, BODY].mean(), p95=np.percentile(e[:, BODY], 95), wrist=e[:, [I["wrL"], I["wrR"]]].mean(),
             ankle=e[:, [I["anL"], I["anR"]]].mean(), angle=np.abs(angles(X)-angles(G)).mean(),
             jitter=np.linalg.norm(np.diff(Y, 2, axis=0)-np.diff(G, 2, axis=0), axis=-1).mean()*100)
    if occ is not None: r["hidden"] = e[occ].mean() if occ.any() else np.nan
    return r, Y
