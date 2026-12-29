import re; src = open("bake.py").read().split("cams = [")[0].replace("takes = {", "takes_unused = {"); exec(src)
p = rig.sequence(["Fixing_Kneeling"]); bake(p, "out/render/cal.glb"); np.save("out/render/cal.npy", rig.keypoints(p))
c = json.load(open("out/render/cams.json"))[:3]+[{k: np.asarray(v).tolist() for k, v in camera(a, 3.5, h).items()} for a, h in ((5, 1.0), (75, 1.4))]
json.dump(c, open("out/render/cams.json", "w")); print(len(p[0][0]))
