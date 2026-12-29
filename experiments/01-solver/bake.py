"""Write GLBs with one baked clip each (main performance + repeated takes) plus cameras and ground truth."""
import json, os, struct, numpy as np
from rig import *; from sim import camera
os.makedirs("out/render", exist_ok=True)
rig = Rig(); rng = np.random.default_rng(5); main = rig.sequence(["Interact", "Sitting_Enter", "Driving_Loop"])
takes = {"main": main, "take2": rig.perform_again(main, rng, 6, 4, .2)[0], "take3": rig.perform_again(main, rng, 6, 4, .2)[0]}
def bake(pose, path):
    g = json.loads(json.dumps(rig.g)); b = bytearray(rig.bin); b += b"\0"*(-len(b) % 4); g["animations"] = [dict(name="clip", channels=[], samplers=[])]; an = g["animations"][0]
    def acc(a, ty):
        a = np.asarray(a, "<f4"); g["bufferViews"].append(dict(buffer=0, byteOffset=len(b), byteLength=a.nbytes)); b.extend(a.tobytes())
        d = dict(bufferView=len(g["bufferViews"])-1, componentType=5126, count=len(a), type=ty)
        if ty == "SCALAR": d.update(min=[float(a.min())], max=[float(a.max())])
        g["accessors"].append(d); return len(g["accessors"])-1
    T = len(pose[0][0]); ti = acc(np.arange(T)/FPS, "SCALAR")
    for i in g["skins"][0]["joints"]:
        for k, ty, v in (("translation", "VEC3", pose[i][0]), ("rotation", "VEC4", pose[i][1])):
            an["samplers"].append(dict(input=ti, output=acc(v, ty), interpolation="LINEAR")); an["channels"].append(dict(sampler=len(an["samplers"])-1, target=dict(node=i, path=k)))
    g["buffers"][0]["byteLength"] = len(b); j = json.dumps(g).encode(); j += b" "*(-len(j) % 4)
    open(path, "wb").write(struct.pack("<4sII", b"glTF", 2, 28+len(j)+len(b))+struct.pack("<I4s", len(j), b"JSON")+j+struct.pack("<I4s", len(b), b"BIN\0")+bytes(b))
cams = [camera(30, 3.6, 1.3), camera(110, 3.4, 1.1), camera(-50, 3.8, 1.4)]
for n, p in takes.items(): bake(p, f"out/render/{n}.glb"); np.save(f"out/render/{n}.npy", rig.keypoints(p))
json.dump([{k: np.asarray(v).tolist() for k, v in c.items()} for c in cams], open("out/render/cams.json", "w"))
print("frames", len(main[0][0]))
