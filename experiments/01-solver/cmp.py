import json, numpy as np, real; from real import *
J = np.array(json.load(open("../../app/tests/out/two-joints.json" if 0 else "/dev/null") or "{}")) if 0 else None
v = dict(a=m[0], b=load("take2", 1), c=load("take3", 2))
print("python 3 takes: body %.2f" % score(np.load("out/real_1_camera_3_takes.npy"), G)[0]["joint"], "all joints", end=" ")
def allj(X): 
    from solver import rigid
    a, b, _ = rigid(X.reshape(-1, 3), G.reshape(-1, 3)); return round(float(np.linalg.norm(X@a.T+b-G, axis=-1).mean()*100), 2)
print(allj(np.load("out/real_1_camera_3_takes.npy")), "| two cams all joints", allj(np.load("out/real_2_cameras_together_(80_deg).npy")))
def go(a):
    n, w, px, f = a; vs = [m[0]]+[warp_to(m[0], v[k]) if w else v[k] for k in "bc"]; vs = [dict(x, f0=1400*g) for x, g in zip(vs, f)]
    X = solve(vs, bl, px=10, pxs=[10, px, px], iters=20)[0]; return n, allj(X), score(X, G)[0]["joint"]
if __name__ == "__main__":
    e = [1.05]*3; q = [1.014]*3
    with Pool(6) as p:
        for r in p.imap(go, [("as before", 1, 25, e), ("f=1420", 1, 25, q), ("f=1420, no warp", 0, 25, q), ("f=1420 px15", 1, 15, q), ("f=1420 px40", 1, 40, q)]): print(*r)
