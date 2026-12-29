import json, sys, glob, numpy as np
from hands import angles21

for f in sorted(glob.glob("out/ht_*.json")):
    o = json.load(open(f)); z = np.load(f"out/render/{f[7:].split('_')[0]}_truth.npz"); clip = 0; row = []
    for s in "LR":
        ok = np.array([x is not None for x in o[s]]); T = angles21(z[s], s)
        if ok.sum() < 5: row.append(f"{s}: found {ok.mean():.0%}"); continue
        P = np.array([x["p"] for x in o[s] if x]); A = angles21(P, s); E = np.abs(A-T[ok]); lab = np.mean([x["lab"][0] == s for x in o[s] if x]); curl = np.abs(A[:, 1:, 1:].sum(-1)-T[ok][:, 1:, 1:].sum(-1))
        row.append(f"{s}: found {ok.mean():4.0%} label {lab:4.0%} | knuckle {E[:,1:,1].mean():3.0f} mid {E[:,1:,2].mean():3.0f} end {E[:,1:,3].mean():3.0f} spread {E[:,1:,0].mean():3.0f} thumb {E[:,0].mean():3.0f} curl {curl.mean():3.0f}/265 corr {np.corrcoef(A[:,1:,1:].sum(-1).ravel(), T[ok][:,1:,1:].sum(-1).ravel())[0,1]:.2f}")
    print(f[7:-5], f"{o['ms']:.0f} ms/frame"); [print("   ", r) for r in row]
