"""Virtual cameras and a simulated 2D/3D pose tracker with realistic failure modes."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from rig import I, NAMES

W, H = 1920, 1080
CAPS = [(a+s, b+s, r) for s in "LR" for a, b, r in [("sh", "el", .045), ("el", "wr", .035), ("hip", "kn", .07), ("kn", "an", .05)]]


def camera(az, dist=3.6, height=1.2, target=(0, .85, 0), f=1400.):
    a = np.radians(az); tg = np.array(target, float)
    c = tg+np.array([np.sin(a)*dist, height-tg[1], np.cos(a)*dist])
    z = tg-c; z /= np.linalg.norm(z); x = np.cross(z, [0, 1, 0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    Rm = np.stack([x, y, z]); return dict(R=Rm, t=-Rm@c, f=f, c=c)


def project(cam, X):
    p = X@cam["R"].T+cam["t"]; return cam["f"]*p[..., :2]/p[..., 2:]+[W/2, H/2]


def occluded(X, c):
    """Is the segment camera->keypoint blocked by the torso or another limb?"""
    T, K, _ = X.shape; occ = np.zeros((T, K), bool)
    mid = lambda a, b: (X[:, I[a]]+X[:, I[b]])/2
    caps = [(X[:, I[a]], X[:, I[b]], r, {a, b}) for a, b, r in CAPS]
    caps.append((mid("shL", "shR"), mid("hipL", "hipR"), .12, {"shL", "shR", "hipL", "hipR"}))
    s = np.linspace(0, 1, 24)
    for A, B, r, own in caps:
        P = A[:, None]*(1-s[None, :, None])+B[:, None]*s[None, :, None]
        for k in range(K):
            if NAMES[k] in own or NAMES[k][-1:] in "LR" and any(o[-1] == NAMES[k][-1] and
                  (NAMES[k][:-1], o[:-1]) in {("ix", "wr"), ("pk", "wr"), ("toe", "an"), ("heel", "an")} for o in own): continue
            d = X[:, k]-c; L = np.linalg.norm(d, axis=1, keepdims=True); d = d/L
            v = P-c; along = (v*d[:, None]).sum(-1); perp = np.linalg.norm(v-along[..., None]*d[:, None], axis=-1)
            occ[:, k] |= ((perp < r) & (along < L-.06-r)).any(1)
    return occ


def smooth_noise(rng, shape, s):
    n = gaussian_filter1d(rng.standard_normal((shape[0]+6*s,)+shape[1:]), s, axis=0)[3*s:-3*s]
    return n*np.sqrt(2*np.sqrt(np.pi)*s)


def track(X, cam, rng, white=2.5, drift=5., bias=4., occ_px=28., dt=0.):
    """-> 2D pixels, confidence, root-relative monocular 3D guess in camera axes"""
    T, K, _ = X.shape
    if dt:
        ti = np.arange(T); X = np.stack([[np.interp(ti+dt, ti, X[:, k, d]) for d in range(3)] for k in range(K)]).transpose(2, 0, 1)
    occ = occluded(X, cam["c"])
    uv = project(cam, X)
    uv = uv+white*rng.standard_normal(uv.shape)+drift*smooth_noise(rng, uv.shape, 6)+bias*rng.standard_normal((1, K, 2))
    uv = uv+occ[..., None]*occ_px*smooth_noise(rng, uv.shape, 8)
    out = rng.random((T, K)) < .004; uv = uv+out[..., None]*rng.normal(0, 120, uv.shape)
    conf = np.clip(np.where(occ, .35, .9)+.12*rng.standard_normal((T, K)), .05, 1)
    hip = X[:, [I["hipL"], I["hipR"]]].mean(1, keepdims=True)
    M = (X-hip)@cam["R"].T
    n = smooth_noise(rng, M.shape, 8)*[.025, .025, .06]+rng.standard_normal((1, K, 3))*[.015, .015, .04]
    M = (M+n*(1+occ[..., None]))*(1+.04*rng.standard_normal())
    return dict(uv=uv, conf=conf, m3d=M, occ=occ, f0=cam["f"]*(1+.08*rng.uniform(-1, 1)))
