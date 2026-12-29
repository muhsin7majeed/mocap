import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
import json, numpy as np
from multiprocessing import Pool
from rig import *; from sim import *; from solver import solve; from metrics import score, angles
from takes import warp_to
G = np.load("out/render/main.npy"); cams = [{k: np.array(v) for k, v in c.items()} for c in json.load(open("out/render/cams.json"))]
def load(t, c, f=1.05):   # focal guess deliberately 5% wrong
    d = np.load(f"out/render/{t}_{c}.npz"); return dict(uv=d["uv"], conf=np.clip(d["conf"], .05, 1), m3d=d["m3d"], f0=1400*f)
ln = lambda a, b: np.linalg.norm(G[0, I[a]]-G[0, I[b]])
bl = np.mean([ln("hip"+s, "kn"+s)+ln("kn"+s, "an"+s) for s in "LR"])
m = [load("main", c, [1.05, .96, 1.04][c]) for c in range(3)]
def ex(t, c): return warp_to(m[0], load(t, c))
def cases(px=10, o=25): return {
 "1 camera": (m[:1], None), "2 cameras together (80 deg)": (m[:2], None), "2 cameras together (0+2)": ([m[0], m[2]], None), "3 cameras together": (m, None),
 "1 camera, 2 takes": ([m[0], ex("take2", 1)], [px, o]), "1 camera, 3 takes": ([m[0], ex("take2", 1), ex("take3", 2)], [px, o, o]),
 "2 cameras, 3 takes": (m[:2]+[ex(t, c) for t in ("take2", "take3") for c in (0, 1)], [px, px]+[o]*4)}
def job(k):
    v, p = cases()[k]; X, c, L = solve(v, bl, px=10, pxs=p, iters=20); np.save(f"out/real_{k.replace(' ', '_').replace(',', '')}.npy", X)
    r, _ = score(X, G); return k, r, [round(float(np.exp(q[6])/1400), 3) for q in c]
if __name__ == "__main__":
    occ = [occluded(G, c["c"]) for c in cams]
    for i in range(3):
        e = np.linalg.norm(m[i]["uv"]-project(cams[i], G), axis=-1); print(f"cam{i} 2D error px: median {np.median(e):.1f} p90 {np.percentile(e, 90):.1f} hidden {np.median(e[occ[i]]) if occ[i].any() else 0:.1f} ({occ[i].mean():.0%} hidden)")
        if i < 2: print("   by joint", {n: round(float(np.median(e[:, j]))) for j, n in enumerate(NAMES)})
    r, _ = score(m[0]["m3d"], G); print(f"{'raw MediaPipe, 1 camera':32}"+"".join(f"{k}={v:.2f} " for k, v in r.items()))
    with Pool(7) as p:
        for k, r, f in p.imap(job, cases()): print(f"{k:32}"+"".join(f"{a}={b:.2f} " for a, b in r.items()), "focal ratio", f)
