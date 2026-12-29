"""How far off (in frames) is each repeated take's estimated timing? True timing is known from the bake."""
import json, numpy as np, real; from real import *; from rig import *
rig = Rig(); rng = np.random.default_rng(5); main = rig.sequence(["Interact", "Sitting_Enter", "Driving_Loop"]); us = [rig.perform_again(main, rng, 6, 4, .2)[1] for _ in range(2)]
f = np.arange(len(G)); true = [np.interp(f, u, f) for u in us]; app = json.load(open("../../app/tests/out/repeat-joints.json"))["maps"][1:] if __import__("os").path.exists("../../app/tests/out/repeat-joints.json") else []
for i, (t, c) in enumerate((("take2", 1), ("take3", 2))):
    v = load(t, c); w = warp_to(m[0], dict(v, conf=np.repeat(f[:, None], 23, 1).astype(float)))["conf"][:, 0]
    print(t, "python mean abs err %.1f frames" % np.abs(w-true[i]).mean(), "| app %.1f" % np.abs(np.array(app[i])[:len(f)]-true[i]).mean() if app else "")
    if app: print("  true", true[i][::15].round(0), "\n  py  ", w[::15].round(0), "\n  app ", np.array(app[i])[::15].round(0))
json.dump([t.tolist() for t in true], open("out/true_maps.json", "w"))
