"""Is the palm's direction better from the hand model than from the body model? Degrees from the truth, in camera axes."""
import json, glob, numpy as np
from hands import angles21
from scipy.ndimage import median_filter, gaussian_filter1d
cams = json.load(open("out/render/cams.json")); n = lambda v: v/np.linalg.norm(v, axis=-1, keepdims=True)
def frame(w, i, p): f = n((i+p)/2-w); s = i-p; s = n(s-f*(s*f).sum(-1, keepdims=True)); return np.stack([f, s, np.cross(f, s)], -1)
def ang(A, B): return np.degrees(np.arccos(np.clip((np.einsum("tij,tij->t", A, B)-1)/2, -1, 1)))
for f in sorted(glob.glob("out/ht_*")):
    o = json.load(open(f)); nm, c = f[7:].split("_")[:2]; z = np.load(f"out/render/{nm}_truth.npz"); Rc = np.array(cams[int(c)]["R"]); r = []
    for s in "LR":
        ok = [t for t in range(150) if o[s][t]]
        if len(ok) < 8: continue
        T = frame(*[(z[s][ok][:, k])@Rc.T for k in (0, 5, 17)]); H = np.array([o[s][t]["p"] for t in ok]); B = np.array([o["body"][s][t] for t in ok])
        eh, eb = ang(frame(H[:, 0], H[:, 5], H[:, 17]), T), ang(frame(B[:, 0], B[:, 1], B[:, 2]), T); A = angles21(H, s); S = gaussian_filter1d(median_filter(A, (7, 1, 1), mode="nearest"), 1.5, axis=0); t = angles21(z[s][ok], s)
        r.append(f"{s}: hand {np.median(eh):3.0f} body {np.median(eb):3.0f} | finger err raw {np.abs(A-t)[:,1:,1:].mean():.0f} smoothed {np.abs(S-t)[:,1:,1:].mean():.0f}")
    print(f[7:14], "  ".join(r))
