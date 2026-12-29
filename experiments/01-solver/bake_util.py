import json, struct, numpy as np
from rig import FPS

def bake(rig, pose, path):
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
