"""Learn landmark->joint offsets on one motion (kneeling), test on another (open/sit/drive)."""
import real; from real import *
from solver import rigid
CORE = [I[a+s] for a in ("el", "wr", "kn", "an") for s in "LR"]
def frame(x, up):
    x = x/np.linalg.norm(x, axis=-1, keepdims=True); z = np.cross(x, up); z /= np.linalg.norm(z, axis=-1, keepdims=True); return np.stack([x, np.cross(z, x), z], -1)
def frames(X):
    p = lambda n: X[:, I[n]]; F = {}; ms, mh, me = [(p(a+"L")+p(a+"R"))/2 for a in ("sh", "hip", "ear")]
    th, pe, he = frame(p("shL")-p("shR"), ms-mh), frame(p("hipL")-p("hipR"), ms-mh), frame(p("earL")-p("earR"), p("nose")-me)
    for n in ("nose", "earL", "earR"): F[n] = he
    for s in "LR":
        F["sh"+s] = th; F["hip"+s] = pe; fo = frame(p("toe"+s)-p("heel"+s), p("an"+s)-p("heel"+s)); ha = frame((p("ix"+s)+p("pk"+s))/2-p("wr"+s), p("ix"+s)-p("pk"+s))
        F["toe"+s] = F["heel"+s] = fo; F["ix"+s] = F["pk"+s] = ha
    return F
def learn(X, G):
    Rm, t, _ = rigid(X[:, CORE].reshape(-1, 3), G[:, CORE].reshape(-1, 3)); Y = X@Rm.T+t
    o = {n: np.median(np.einsum("tji,tj->ti", F, G[:, I[n]]-Y[:, I[n]]), 0) for n, F in frames(Y).items()}
    for n in list(o):   # left and right share one mirrored offset, so it is not overfit to one pose
        if n[-1] == "L" and n[:-1] in ("sh", "hip"): a, b = o[n], o[n[:-1]+"R"]*[-1, 1, 1]; m = (a+b)/2; o[n], o[n[:-1]+"R"] = m, m*[-1, 1, 1]
    return o
def apply(X, o):
    Y = X.copy()
    for n, F in frames(X).items(): Y[:, I[n]] += F@o[n]
    return Y
def calsolve(_):
    G = np.load("out/render/cal.npy"); vs = [load("cal", 3, 1.03), load("cal", 4, .97)]; l = lambda a, b: np.linalg.norm(G[0, I[a]]-G[0, I[b]])
    X = solve(vs, real.bl, px=10, iters=20)[0]; o = learn(X, G); return o, score(X, G)[0], score(apply(X, o), G)[0]
def run(a): return calsolve(0) if a == "cal" else job(a)
if __name__ == "__main__":
    with Pool(8) as p: out = p.map(run, ["cal"]+list(cases()), chunksize=1)
    o, a, b = out[0]; print("offsets cm", {n: (v*100).round(1).tolist() for n, v in o.items()})
    s = lambda r: "".join(f"{k}={v:.2f} " for k, v in r.items())
    print("calibration clip before", s(a)); print("calibration clip after ", s(b)); print("--- held-out clip: before | after")
    for k, r, f in out[1:]:
        X = apply(np.load(f"out/real_{k.replace(' ', '_').replace(',', '')}.npy"), o); q, Y = score(X, G)
        np.save(f"out/cal_{k.replace(' ', '_').replace(',', '')}.npy", Y); print(f"{k:30} joint {r['joint']:.2f} | "+s(q), "f", f)
    print("per joint, 3 cams, after", {n: round(float(np.linalg.norm(Y3[:, j]-G[:, j], axis=1).mean()*100), 1) for Y3 in [np.load('out/cal_3_cameras_together.npy')] for j, n in enumerate(NAMES)})
