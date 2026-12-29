"""Finger ground truth: a seated clip whose fingers move through known poses, plus the angle definitions the app uses."""
import json, numpy as np, os
from rig import *; from sim import camera
FING = ["thumb", "f_index", "f_middle", "f_ring", "f_pinky"]
# degrees: spread, knuckle, middle joint, end joint (four fingers); thumb is posed by its last two joints only
P = dict(open=([4, 1, -2, -6], 5, 8, 5), fist=([0, 0, 0, 0], 80, 95, 55), point=([0, 0, 0, 0], 75, 90, 50), grip=([2, 0, -1, -3], 50, 60, 35))
SEQ = ["open", "fist", "open", "point", "grip", "open"]

def hand_axes(p, hand, idx, pky, side):
    f = (p(idx)+p(pky))/2-p(hand); f /= np.linalg.norm(f, axis=-1, keepdims=True); s = p(idx)-p(pky); s -= f*(s*f).sum(-1, keepdims=True); s /= np.linalg.norm(s, axis=-1, keepdims=True)
    return f, s, np.cross(s, f)*(1 if side == "R" else -1)

def angles21(L, side):
    """[T,21,3] y-up points -> [T,5,4] degrees; same definition as app/src/hands.ts"""
    n = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9); d = lambda a, b: (a*b).sum(-1)
    f = n((L[:, 5]+L[:, 17])/2-L[:, 0]); s = L[:, 5]-L[:, 17]; s = n(s-f*d(s, f)[:, None]); m = np.cross(s, f)*(1 if side == "R" else -1); out = np.zeros((len(L), 5, 4))
    for i in range(5):
        b = 1+4*i; a1, a2, a3 = n(L[:, b+1]-L[:, b]), n(L[:, b+2]-L[:, b+1]), n(L[:, b+3]-L[:, b+2]); bend = lambda u, v: np.arccos(np.clip(d(u, v), -1, 1))
        out[:, i] = np.degrees(np.stack([np.arcsin(np.clip(d(a1, s), -1, 1)), np.arcsin(np.clip(d(a1, m), -1, 1)) if i == 0 else np.arctan2(d(a1, m), d(a1, f)), bend(a1, a2), bend(a2, a3)], 1))
    return out

if __name__ == "__main__":
    from bake_util import bake
    import sys; name = sys.argv[1] if len(sys.argv) > 1 else "hands"; r = Rig(); base = r.sample("Driving_Loop"); T = 150; k = np.arange(T) % len(base[0][0]); pose = {i: [t[k].copy(), q[k].copy()] for i, (t, q) in base.items()}; tp = r.sample("A_TPose", 1); W0 = r.fk(tp)
    rot = lambda ax, a: R.from_rotvec(np.asarray(a)[:, None]*np.eye(3)["xyz".index(ax)])
    if name == "wave":  # hands raised beside the shoulders, palms towards the camera
        for sd_, g in (("L", 1), ("R", -1)):
            wob = np.radians(8)*np.sin(np.arange(T)/9+g); par = lambda b: r.parent[r.id[b]]
            cur = {}
            for b, d in ((f"DEF-upper_arm.{sd_}", rot("z", np.full(T, -g*np.radians(65)))), (f"DEF-forearm.{sd_}", rot("y", -g*np.radians(65)+wob)*rot("z", np.full(T, g*np.radians(62))))):
                i_ = r.id[b]; Wr = R.from_matrix(W0[i_][0, :3, :3]); world = d*Wr; cur[i_] = world
                W_ = r.fk(pose); pw = R.from_matrix(W_[r.parent[i_]][:, :3, :3]); pose[i_][1] = (pw.inv()*world).as_quat()
            h_ = r.id[f"DEF-hand.{sd_}"]; pose[h_][1] = np.repeat(tp[h_][1][:1], T, 0)
    key = np.linspace(0, T-1, len(SEQ)+0); blend = lambda f: np.stack([np.interp(np.arange(T), np.repeat(key, 2)[1:-1]+np.tile([-6, 6], len(SEQ))[1:-1]*0, np.repeat(f, 2)[1:-1])], 0)[0]
    for s in "LR":
        pos = lambda b: W0[r.id[b]][0, :3, 3]; f, sd, m = hand_axes(pos, f"DEF-hand.{s}", f"DEF-f_index.01.{s}", f"DEF-f_pinky.01.{s}", s)
        for i, fg in enumerate(FING):
            for j in range(3):
                b = r.id[f"DEF-{fg}.0{j+1}.{s}"]; par = r.parent[b]; Wp = R.from_matrix(W0[par][0, :3, :3]); rest = R.from_quat(tp[b][1][0])
                val = lambda n: (P[n][1+j] if i else [0, {"open": 5, "fist": 45, "point": 45, "grip": 25}[n], {"open": 5, "fist": 50, "point": 45, "grip": 25}[n]][j]) if not (n == "point" and i == 1) else 4
                a = np.interp(np.arange(T), key, [val(n) for n in SEQ]); a = gaussian_filter1d(a, 2)
                if i: ax = np.cross(f, m)
                else: u = pos(f"DEF-thumb.02.{s}")-pos(f"DEF-thumb.01.{s}"); ax = np.cross(u/np.linalg.norm(u), (-sd+.4*m)/np.linalg.norm(-sd+.4*m)); ax /= np.linalg.norm(ax)
                q = R.from_rotvec(np.radians(a)[:, None]*Wp.inv().apply(ax)[None])*rest
                if i and j == 0: q = R.from_rotvec(np.radians(np.interp(np.arange(T), key, [P[n][0][i-1] for n in SEQ]))[:, None]*Wp.inv().apply(np.cross(f, sd))[None])*q
                pose[b][1] = q.as_quat()
    W = r.fk(pose); L = {}
    for s in "LR":
        g = lambda b: W[r.id[b]][:, :3, 3]; pts = [g(f"DEF-hand.{s}")]
        for fg in FING:
            j = [g(f"DEF-{fg}.0{x}.{s}") for x in (1, 2, 3)]; M = W[r.id[f"DEF-{fg}.03.{s}"]]; pts += j+[j[2]+M[:, :3, 1]*np.linalg.norm(j[2]-j[1], axis=1)[:, None]*.85]
        L[s] = np.stack(pts, 1)
    os.makedirs("out/render", exist_ok=True); bake(r, pose, f"out/render/{name}.glb"); np.savez(f"out/render/{name}_truth.npz", **L, kp=r.keypoints(pose)); hc = (L["L"][:, 0].mean(0)+L["R"][:, 0].mean(0))/2; print("hands at", hc.round(2))
    if name != "hands": print("done"); sys.exit()
    c = json.load(open("out/render/cams.json"))[:5]; c += [{k: np.asarray(v).tolist() for k, v in camera(a, 1.0, 1.3, (0, 1.0, .1), 1300).items()} for a in (0, 50)]; json.dump(c, open("out/render/cams.json", "w"))
    A = {s: angles21(L[s], s) for s in "LR"}; print("truth at fist, index/thumb:", A["R"][30, 1].round(), A["R"][30, 0].round(), "| left", A["L"][30, 1].round()); json.dump({s: A[s].ravel().tolist() for s in "LR"}, open("out/hands_truth.json", "w"))
