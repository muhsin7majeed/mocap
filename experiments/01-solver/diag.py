import real; from real import *
def go(a):
    n, tc, src = a; idx = [0, 1] if n == 2 else [0, 1, 2]; v = [m[i] for i in idx]
    if src == "perfect 2D": v = [dict(x, uv=project(cams[i], G), conf=np.full_like(x["conf"], .95)) for i, x in zip(idx, v)]
    X, c, _ = solve(v, bl, px=10, iters=20, true_cams=[cams[i] for i in idx] if tc else None); return a, score(X, G)[0]
if __name__ == "__main__":
    with Pool(8) as p:
        for a, r in p.imap(go, [(n, t, s) for s in ("real tracker", "perfect 2D") for t in (False, True) for n in (2, 3)]): print(f"{a[0]} cams, {a[2]}, {'TRUE' if a[1] else 'self-calibrated'} cameras: "+" ".join(f"{k}={v:.2f}" for k, v in r.items()))
