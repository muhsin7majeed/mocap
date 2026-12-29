import cv2, json, numpy as np
from rig import BONES, I; from metrics import score; G = np.load("out/render/main.npy"); c = json.load(open("out/render/cams.json"))
P = [("webcam only", "real_1_camera"), ("1 camera, 3 takes", "real_1_camera_3_takes"), ("2 cameras together", "real_2_cameras_together_(80_deg)")]
links = [b for b in BONES]+[(I["shL"], I["shR"]), (I["shL"], I["hipL"]), (I["shR"], I["hipR"])]; w = None
S = {n: score(np.load(f"out/{n}.npy"), G)[1] for _, n in P}
for f in range(len(G)):
    row = []
    for t, n in P:
        X = S[n]; q = c[1]; im = cv2.imread(f"out/render/main_1/{f:04d}.jpg"); p = X[f]@np.array(q["R"]).T+q["t"]; u = (q["f"]*p[:, :2]/p[:, 2:]+[960, 540])/1.5
        for a, b in links: cv2.line(im, tuple(int(z) for z in u[a]), tuple(int(z) for z in u[b]), (80, 255, 80), 3, cv2.LINE_AA)
        im = im[60:700, 390:890].copy(); cv2.putText(im, t, (14, 34), 0, .8, (20, 20, 20), 2, cv2.LINE_AA); row.append(im)
    fr = np.hstack(row); cv2.imwrite(f"out/v_{f:04d}.png", fr)
    if f in (30, 100): row0 = fr if f == 30 else np.vstack([row0, fr])
cv2.imwrite("out/compare.jpg", row0)
