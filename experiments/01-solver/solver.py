"""Whole-clip solver: joint 3D trajectories + camera poses + focal lengths + bone lengths + sub-frame sync.
Sparse Gauss-Newton/LM with robust reweighting. No calibration board is used."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation as R
from rig import BONES, SOFT, I
W, H = 1920, 1080
NP = 8   # camera params: rotvec 3, t 3, log f, dt


def rigid(A, B, w=None, scale=False):
    """R,t(,s) minimising |R*A+t-B|"""
    w = np.ones(len(A)) if w is None else w; w = w/w.sum()
    ma, mb = w@A, w@B; S = ((B-mb)*w[:, None]).T@(A-ma); U, D, Vt = np.linalg.svd(S)
    d = np.sign(np.linalg.det(U@Vt)); Rm = U@np.diag([1, 1, d])@Vt
    s = (D*[1, 1, d]).sum()/(w@((A-ma)**2).sum(1)) if scale else 1.
    return Rm, mb-s*Rm@ma, s


def place(v, f):
    """Per-frame translation that makes the monocular 3D guess match the 2D points."""
    n = (v["uv"]-[W/2, H/2])/f; M = v["m3d"]; out = []
    for t in range(len(n)):
        w = v["conf"][t]; A = np.zeros((2*len(w), 3)); b = np.zeros(2*len(w))
        for d in range(2):
            A[d::2, d] = w; A[d::2, 2] = -w*n[t, :, d]; b[d::2] = w*(n[t, :, d]*M[t, :, 2]-M[t, :, d])
        out.append(np.linalg.lstsq(A, b, rcond=None)[0])
    return M+np.array(out)[:, None]


def solve(views, body_len, iters=30, smooth=.004, px=6., mono=(.05, .05, .12), pxs=None, tol=1e-3, verbose=False, true_cams=None):
    """views: list of track() dicts. body_len: known thigh+shin length (measured, or estimated from height)."""
    # the tracker's 3D guess has a generic body size: rescale it to this performer
    leg = lambda M: np.median(sum(np.linalg.norm(M[:, I[a+s]]-M[:, I[b+s]], axis=1) for s in "LR" for a, b in (("hip", "kn"), ("kn", "an")))/2)
    views = [dict(v, m3d=v["m3d"]*body_len/leg(v["m3d"])) for v in views]
    if len(views) > 1: mono = tuple(2.5*m for m in mono)   # geometry should decide once there is parallax
    V = len(views); T, K = views[0]["conf"].shape; pxs = pxs or [px]*V
    PX = [place(v, v["f0"]) for v in views]
    cams = []; w0 = (views[0]["conf"]).ravel()
    for i, v in enumerate(views):
        Rm, t, _ = (np.eye(3), np.zeros(3), 1) if i == 0 else rigid(PX[0].reshape(-1, 3), PX[i].reshape(-1, 3), w0*v["conf"].ravel())
        cams.append(np.concatenate([R.from_matrix(Rm).as_rotvec(), t, [np.log(v["f0"]), 0]]))
    if true_cams is not None: cams = [np.concatenate([R.from_matrix(c['R']).as_rotvec(), c['t'], [np.log(float(c['f'])), 0]]) for c in true_cams]
    num = sum(v["conf"][..., None]*((P-c[3:6])@R.from_rotvec(c[:3]).as_matrix()) for v, P, c in zip(views, PX, cams))
    X = num/sum(v["conf"] for v in views)[..., None]
    B = BONES+SOFT; bi, bj = np.array(B).T; nb = len(B)
    sb = np.array([.004]*len(BONES)+[.03]*len(SOFT))
    L = np.log(np.median(np.linalg.norm(X[:, bi]-X[:, bj], axis=-1), 0))
    chain = [B.index((I["hip"+s], I["kn"+s])) for s in "LR"]+[B.index((I["kn"+s], I["an"+s])) for s in "LR"]
    nx = T*K*3; ix = np.arange(nx).reshape(T, K, 3); oc = nx; ol = nx+V*NP; n = ol+nb
    C0 = np.array(cams); lam = 1e-3; mono = np.array(mono)

    def view_pts(X, c):
        vel = np.gradient(X, axis=0); return (X+c[7]*vel)@R.from_rotvec(c[:3]).as_matrix().T+c[3:6]
    def reproj(X, c, v):
        p = view_pts(X, c); z = np.maximum(p[..., 2:], .2); return np.exp(c[6])*p[..., :2]/z+[W/2, H/2]-v["uv"], p

    def build(X, cams, L, jac):
        rs, ws, tr = [], [], []; row = 0
        def add(r, w, blocks):
            nonlocal row
            m = r.size; rs.append(r.ravel()); ws.append(np.broadcast_to(w, r.shape).ravel())
            if jac:
                for col, val in blocks:   # col/val broadcast to r.shape+(k,)
                    k = val.shape[-1]; rr = np.repeat(np.arange(row, row+m), k)
                    tr.append((rr, np.broadcast_to(col, r.shape+(k,)).ravel(), np.broadcast_to(val, r.shape+(k,)).ravel()))
            row += m
        for i, v in enumerate(views):
            e, p = reproj(X, cams[i], v); s = pxs[i]/np.maximum(v["conf"], .05)[..., None]**1.5
            q = (e/s); rob = 1/(1+(q**2).sum(-1, keepdims=True)/9)
            bl = []
            if jac:
                Rm = R.from_rotvec(cams[i][:3]).as_matrix(); z = np.maximum(p[..., 2], .2); f = np.exp(cams[i][6])
                J = np.zeros((T, K, 2, 3)); J[..., 0, 0] = J[..., 1, 1] = f/z; J[..., 0, 2] = -f*p[..., 0]/z**2; J[..., 1, 2] = -f*p[..., 1]/z**2
                bl.append((ix[:, :, None, :], J@Rm))
                Jc = np.zeros((T, K, 2, NP))
                for d in range(NP):
                    h = 1e-5; c2 = cams[i].copy(); c2[d] += h; Jc[..., d] = (reproj(X, c2, v)[0]-e)/h
                bl.append((oc+i*NP+np.arange(NP), Jc))
            add(e, np.sqrt(rob)/s, bl)
            # monocular prior, relative to mid-hip
            Rm = R.from_rotvec(cams[i][:3]).as_matrix(); h = [I["hipL"], I["hipR"]]
            e = (X-X[:, h].mean(1, keepdims=True))@Rm.T-v["m3d"]; s = mono*(1.5-.5*v["conf"][..., None])*np.sqrt(8)  # correlated over ~8 frames
            rob = 1/(1+(e/s)**2/9)
            Jr = np.broadcast_to(Rm, (T, K, 3, 3))
            add(e, np.sqrt(rob)/s, [(ix[:, :, None, :], Jr), (ix[:, None, h[:1], :], -Jr/2), (ix[:, None, h[1:], :], -Jr/2)])
        d = X[:, bi]-X[:, bj]; l = np.linalg.norm(d, axis=-1); u = (d/np.maximum(l, 1e-6)[..., None])[:, :, None, :]
        add((l-np.exp(L))[..., None], (1/sb)[None, :, None], [(ix[:, bi][:, :, None], u), (ix[:, bj][:, :, None], -u),
            ((ol+np.arange(nb))[None, :, None, None], -np.exp(L)[None, :, None, None])])
        a = X[2:]-2*X[1:-1]+X[:-2]; one = np.ones((1, 1, 1, 1))
        sm = smooth*(1+0*a); rob = 1/(1+(a/sm)**2/16)
        add(a, np.sqrt(rob)/sm, [(ix[2:, ..., None], one), (ix[1:-1, ..., None], -2*one), (ix[:-2, ..., None], one)])
        add(np.array([np.exp(L[chain]).sum()/2-body_len]), 1/.0005, [((ol+np.array(chain))[None], np.exp(L[chain])[None]/2)])
        cs = np.array([1e-6]*6+[.04, 1e-6]); cn = np.array([1e3]*6+[.04, .5])   # first camera defines the world
        S = np.array([cs]+[cn]*(V-1)) if true_cams is None else np.full((V, NP), 1e-6); add(np.array(cams)-C0, 1/S, [((oc+np.arange(V*NP)).reshape(V, NP, 1), np.ones((1, 1, 1)))])
        r = np.concatenate(rs); w = np.concatenate(ws)
        if not jac: return r*w
        rr, cc, vv = (np.concatenate([t[k] for t in tr]) for k in range(3))
        return r*w, sp.csr_matrix((vv*w[rr], (rr, cc)), (row, n))

    prev = None
    for it in range(iters):
        r, J = build(X, cams, L, True); A = (J.T@J).tocsc(); g = J.T@r; c0 = robust_cost(r)
        for _ in range(6):
            dx = -splu(A+sp.diags(lam*A.diagonal()+1e-9), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.).solve(g)
            X2 = X+dx[:nx].reshape(X.shape); cm2 = [c+dx[oc+i*NP:oc+(i+1)*NP] for i, c in enumerate(cams)]; L2 = L+dx[ol:]
            c1 = robust_cost(build(X2, cm2, L2, False))
            if c1 < c0*1.0005: X, cams, L = X2, cm2, L2; lam = max(lam/5, 1e-7); break
            lam *= 8
        if verbose: print(it, c0, c1, lam)
        if prev is not None and abs(prev-c1) < tol*c1: break
        prev = c1
    return X, cams, np.exp(L)


def robust_cost(r): return float((r**2).sum())
