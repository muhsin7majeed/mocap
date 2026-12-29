"""Simultaneous cameras vs repeated takes. usage: python takes.py [seeds]"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
import sys, time, json, numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d
from rig import *; from sim import *; from solver import solve; from metrics import score

CLIPS = {"open+sit+drive": ["Interact", "Sitting_Enter", "Driving_Loop"], "kneel": ["Fixing_Kneeling"], "sit+stand": ["Idle_Loop", "Sitting_Enter", "Sitting_Exit"]}
AZ = [30, 110, -50]
LEVEL = {"careful": (3, 2, .10), "normal": (6, 4, .20), "loose": (10, 7, .30)}   # joint deg, cm, tempo: ASSUMED, not measured
FEAT = [(I[a], I[b]) for a, b in [("wrL", "shL"), ("wrR", "shR"), ("wrL", "hipL"), ("wrR", "hipR"), ("anL", "hipL"), ("anR", "hipR"), ("knL", "shL"),
        ("knR", "shR"), ("anL", "anR"), ("knL", "knR"), ("wrL", "wrR"), ("wrL", "knL"), ("wrR", "knR"), ("nose", "knL"), ("nose", "knR")]]


def warp_to(ref, v):
    """Align a take in time with the reference using view-independent joint distances (dynamic time warping)."""
    ft = lambda m: gaussian_filter1d(np.stack([np.linalg.norm(m[:, a]-m[:, b], axis=1) for a, b in FEAT], 1), 2, axis=0)
    A, B = ft(ref["m3d"]), ft(v["m3d"]); T = len(A)
    C = np.linalg.norm(A[:, None]-B[None], axis=-1); D = np.full((T+1, T+1), np.inf); D[0, 0] = 0
    for i in range(T):
        for j in range(max(0, i-40), min(T, i+41)): D[i+1, j+1] = C[i, j]+min(D[i, j], D[i, j+1]+.02, D[i+1, j]+.02)
    i = j = T; path = []
    while i and j:
        path.append((i-1, j-1)); s = np.argmin([D[i-1, j-1], D[i-1, j], D[i, j-1]])
        i, j = (i-1, j-1) if s == 0 else (i-1, j) if s == 1 else (i, j-1)
    p = np.array(path); u = np.array([p[p[:, 0] == t, 1].mean() for t in range(T)]); u = np.maximum.accumulate(gaussian_filter1d(u, 4))
    lo = np.clip(np.floor(u).astype(int), 0, T-2); a = u-lo
    f = lambda x: x[lo]*(1-a.reshape((-1,)+(1,)*(x.ndim-1)))+x[lo+1]*a.reshape((-1,)+(1,)*(x.ndim-1))
    return dict(v, uv=f(v["uv"]), conf=f(v["conf"]), m3d=f(v["m3d"]))


def job(a):
    clip, seed = a; rig = Rig(); rng = np.random.default_rng(seed); pose = rig.sequence(CLIPS[clip]); G = rig.keypoints(pose)
    ln = lambda a, b: np.linalg.norm(G[0, I[a]]-G[0, I[b]])
    bl = np.mean([ln("hip"+s, "kn"+s)+ln("kn"+s, "an"+s) for s in "LR"])*(1+.01*rng.standard_normal())
    cams = [camera(z+rng.uniform(-8, 8), dist=rng.uniform(3.2, 4), height=rng.uniform(.9, 1.5)) for z in AZ]
    main = [track(G, c, rng, dt=0 if i == 0 else rng.uniform(-.5, .5)) for i, c in enumerate(cams)]; occ = main[0]["occ"]; res = []
    def go(name, vs, pxs=None):
        r, _ = score(solve(vs, bl, pxs=pxs, iters=22)[0], G, occ); res.append(dict(cond=name, clip=clip, seed=seed, **{k: float(v) for k, v in r.items()}))
    go("1 camera", main[:1]); go("2 cameras together", main[:2]); go("3 cameras together", main)
    for lv, (deg, cm, wp) in LEVEL.items():
        G2, G3 = (rig.keypoints(rig.perform_again(pose, rng, deg, cm, wp)[0]) for _ in range(2))
        px = {"careful": 14, "normal": 22, "loose": 35}[lv]
        t2, t3 = (warp_to(main[0], track(g, c, rng)) for g, c in ((G2, cams[1]), (G3, cams[2])))
        go(f"1 camera, 3 takes ({lv})", [main[0], t2, t3], [6, px, px])
        if lv == "normal":
            ex = [warp_to(main[0], track(g, c, rng)) for g in (G2, G3) for c in cams[:2]]
            go("2 cameras, 3 takes (normal)", main[:2]+ex, [6, 6]+[px]*4)
    return res


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3; t = time.time(); os.makedirs("out", exist_ok=True)
    with Pool(8) as p: R_ = [r for x in p.imap_unordered(job, [(c, s) for s in range(n) for c in CLIPS]) for r in x]
    json.dump(R_, open("out/takes.json", "w")); M = ["joint", "p95", "wrist", "ankle", "angle", "jitter", "hidden"]
    print(f"{'condition':32}"+"".join(f"{m:>8}" for m in M)+"   per clip (joint)")
    for c in dict.fromkeys(r["cond"] for r in R_):
        S = [r for r in R_ if r["cond"] == c]
        print(f"{c:32}"+"".join(f"{np.nanmean([r[m] for r in S]):8.2f}" for m in M)+"   "+" ".join(f"{np.mean([r['joint'] for r in S if r['clip']==k]):.1f}" for k in CLIPS), f" sd {np.std([r['joint'] for r in S]):.2f}")
    print("hidden joints in cam 1:", "n/a" if not R_ else "", round(time.time()-t), "s")
