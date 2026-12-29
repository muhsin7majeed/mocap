import time, numpy as np
from rig import *; from sim import *; from solver import solve; from metrics import score
rig = Rig(); G = rig.keypoints(rig.sequence(["Interact", "Sitting_Enter", "Driving_Loop"]))
print("clip", G.shape, "extent", G.min((0, 1)), G.max((0, 1)))
print({n: G[0, i].round(2).tolist() for i, n in enumerate(NAMES)})
ln = lambda a, b: np.linalg.norm(G[0, I[a]]-G[0, I[b]])
bl = np.mean([ln("hip"+s, "kn"+s)+ln("kn"+s, "an"+s) for s in "LR"])
for az in ([20], [20, 100], [20, 100, -60]):
    cams = [camera(a) for a in az]; rng = np.random.default_rng(0)
    vs = [track(G, c, rng, dt=0 if i == 0 else .3) for i, c in enumerate(cams)]
    t = time.time(); X, cm, L = solve(vs, bl, verbose=True); r, _ = score(X, G, vs[0]["occ"])
    print(az, "occl", [v["occ"].mean().round(2) for v in vs], {k: round(float(v), 2) for k, v in r.items()}, "dt", [c[7].round(2) for c in cm], round(time.time()-t, 1), "s")
