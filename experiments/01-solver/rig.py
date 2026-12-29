"""Ground truth: sample animation clips from a GLB and expose tracked keypoints."""
import json, os, struct
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from scipy.ndimage import gaussian_filter1d

GLB = os.environ.get("MOCAP_GLB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "models/AnimationLibrary_Godot_Standard.glb"))
FPS = 30

# name, bone, offset in rest-pose world axes (y up, z forward, metres)
KP = [("nose", "DEF-head", (0, .07, .11)), ("earL", "DEF-head", (.075, .08, 0)), ("earR", "DEF-head", (-.075, .08, 0))]
for s in "LR":
    KP += [("sh"+s, f"DEF-upper_arm.{s}", None), ("el"+s, f"DEF-forearm.{s}", None), ("wr"+s, f"DEF-hand.{s}", None),
           ("ix"+s, f"DEF-f_index.01.{s}", None), ("pk"+s, f"DEF-f_pinky.01.{s}", None),
           ("hip"+s, f"DEF-thigh.{s}", None), ("kn"+s, f"DEF-shin.{s}", None), ("an"+s, f"DEF-foot.{s}", None),
           ("toe"+s, f"DEF-toe.{s}", None), ("heel"+s, f"DEF-foot.{s}", (0, -.07, -.05))]
NAMES = [k[0] for k in KP]
I = {n: i for i, n in enumerate(NAMES)}
BONES = [(I[a+s], I[b+s]) for s in "LR" for a, b in [("sh", "el"), ("el", "wr"), ("wr", "ix"), ("wr", "pk"), ("ix", "pk"),
         ("hip", "kn"), ("kn", "an"), ("an", "toe"), ("an", "heel"), ("heel", "toe")]]
BONES += [(I["hipL"], I["hipR"]), (I["earL"], I["earR"]), (I["nose"], I["earL"]), (I["nose"], I["earR"])]
# torso flexes, so these are soft
SOFT = [(I["shL"], I["shR"]), (I["shL"], I["hipL"]), (I["shR"], I["hipR"]), (I["shL"], I["hipR"]), (I["shR"], I["hipL"])]


class Rig:
    def __init__(self, path=GLB):
        with open(path, "rb") as f:
            f.read(12)
            n, _ = struct.unpack("<II", f.read(8)); self.g = g = json.loads(f.read(n))
            n, _ = struct.unpack("<II", f.read(8)); self.bin = f.read(n)
        self.nodes = g["nodes"]
        self.parent = {c: i for i, x in enumerate(self.nodes) for c in x.get("children", [])}
        self.id = {x.get("name"): i for i, x in enumerate(self.nodes)}
        self.order, seen = [], set()
        def visit(i):
            if i in seen: return
            if i in self.parent: visit(self.parent[i])
            seen.add(i); self.order.append(i)
        for i in range(len(self.nodes)): visit(i)
        self.clips = {a["name"]: a for a in g["animations"]}
        rest = self.fk(self.sample("A_TPose", 1))
        self.offs = []
        for _, b, o in KP:
            M = rest[self.id[b]][0]
            self.offs.append(np.zeros(3) if o is None else np.linalg.solve(M[:3, :3], np.array(o)))

    def acc(self, i):
        a = self.g["accessors"][i]; v = self.g["bufferViews"][a["bufferView"]]
        assert a["componentType"] == 5126 and "byteStride" not in v
        n = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        o = v.get("byteOffset", 0)+a.get("byteOffset", 0)
        return np.frombuffer(self.bin, "<f4", a["count"]*n, o).reshape(-1, n).astype(float)

    def sample(self, name, T=None):
        """-> local pose {node: (t[T,3], q[T,4])}"""
        a = self.clips[name]; dur = max(self.acc(s["input"]).max() for s in a["samplers"])
        ts = np.linspace(0, dur, T or int(round(dur*FPS))+1); T = len(ts)
        pose = {i: [np.tile(x.get("translation", [0, 0, 0.]), (T, 1)), np.tile(x.get("rotation", [0, 0, 0, 1.]), (T, 1))]
                for i, x in enumerate(self.nodes)}
        for c in a["channels"]:
            s = a["samplers"][c["sampler"]]; k = self.acc(s["input"])[:, 0]; v = self.acc(s["output"]); n = c["target"]["node"]
            t = np.clip(ts, k[0], k[-1])
            if c["target"]["path"] == "translation": pose[n][0] = np.stack([np.interp(t, k, v[:, d]) for d in range(3)], 1)
            elif c["target"]["path"] == "rotation":
                pose[n][1] = Slerp(k, R.from_quat(v))(t).as_quat() if len(k) > 1 else np.tile(v[0], (T, 1))
        return pose

    def fk(self, pose):
        W = {}
        for i in self.order:
            t, q = pose[i]; M = np.tile(np.eye(4), (len(t), 1, 1))
            M[:, :3, :3] = R.from_quat(q).as_matrix(); M[:, :3, 3] = t   # scales are 1 to 1e-6
            W[i] = W[self.parent[i]] @ M if i in self.parent else M
        return W

    def keypoints(self, pose):
        W = self.fk(pose)
        return np.stack([W[self.id[b]][:, :3, 3] + W[self.id[b]][:, :3, :3] @ o for (_, b, _), o in zip(KP, self.offs)], 1)

    def sequence(self, names, fade=8):
        out = self.sample(names[0])
        for n in names[1:]:
            b = self.sample(n); w = (np.arange(fade)+1)/(fade+1); w = w*w*(3-2*w)
            for i in out:
                t0, q0 = out[i]; t1, q1 = b[i]
                tm = t0[-fade:]*(1-w[:, None])+t1[:fade]*w[:, None]
                ra, rb = R.from_quat(q0[-fade:]), R.from_quat(q1[:fade])
                qm = (ra*R.from_rotvec((ra.inv()*rb).as_rotvec()*w[:, None])).as_quat()
                out[i] = [np.concatenate([t0[:-fade], tm, t1[fade:]]), np.concatenate([q0[:-fade], qm, q1[fade:]])]
        return out

    def perform_again(self, pose, rng, deg, cm, warp):
        """The same action performed again by a human: smoothly different joints, position and timing."""
        T = len(pose[0][0]); out = {}
        def smooth(shape, s=12):
            x = gaussian_filter1d(rng.standard_normal((T+6*s,)+shape), s, axis=0)[3*s:-3*s]
            return x/np.sqrt(1/(2*np.sqrt(np.pi)*s))
        v = np.exp(smooth((), 15)*warp); u = np.concatenate([[0], np.cumsum(v[1:])]); u *= (T-1)/u[-1]
        skip = ("f_", "thumb")
        for i, (t, q) in pose.items():
            nm = self.nodes[i].get("name", "")
            if nm.startswith("DEF-") and not any(s in nm for s in skip):
                k = deg*(.4 if "spine" in nm or "hips" in nm else 1)
                q = (R.from_quat(q)*R.from_rotvec(np.radians(k)*(smooth((3,))*.8+rng.standard_normal(3)*.6)/np.sqrt(3))).as_quat()
            if nm == "DEF-hips": t = t+cm/100*(smooth((3,))*.8+rng.standard_normal(3)*.6)*np.array([1, 1, .3])
            ti = np.arange(T)
            out[i] = [np.stack([np.interp(u, ti, t[:, d]) for d in range(3)], 1), Slerp(ti, R.from_quat(q))(u).as_quat()]
        return out, u
