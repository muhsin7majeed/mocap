"""Reads a GLB exported by the app with independent code and compares its joint angles with the true motion."""
import sys, numpy as np, rig
from metrics import angles, ANG
from rig import I
G = np.load("out/render/main.npy"); r = rig.Rig.__new__(rig.Rig); offs = rig.KP; clip = sys.argv[2] if len(sys.argv) > 2 else "Take 1"
class E(rig.Rig):
    def __init__(s, p):
        s_kp, rig.KP = rig.KP, []; base = rig.Rig.sample; rig.Rig.sample = lambda q, n, T=None: base(q, clip, T) ; super().__init__(p); rig.Rig.sample = base; rig.KP = s_kp
e = E(sys.argv[1]); W = e.fk(e.sample(clip)); nm = dict(sh="upperarm", el="lowerarm", wr="hand", hip="thigh", kn="calf", an="foot")
X = np.zeros((len(W[0]), 23, 3))
for a, b in nm.items():
    for s in "LR": X[:, I[a+s]] = W[e.id[f"{b}_{s.lower()}"]][:, :3, 3]
n = min(len(X), len(G)); d = np.abs(angles(X[:n])-angles(G[:n])); print("frames", len(X), "| exported joint angle error, degrees: mean %.1f" % d.mean(), {f"{b}": round(float(d[:, i].mean()), 1) for i, (a, b, c) in enumerate(ANG)})
f = X[:, [I["anL"], I["anR"]]]; print("lowest/highest left ankle while planted (cm)", (f[:, 0, 1].min()*100).round(1), (f[:, 0, 1].max()*100).round(1), "| left foot slide over clip (cm)", (np.linalg.norm(np.ptp(f[:, 0, [0, 2]], 0))*100).round(1))
