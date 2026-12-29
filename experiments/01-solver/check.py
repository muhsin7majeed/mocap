import cv2, json, numpy as np, sys
from importlib import import_module
sys.path.insert(0, "."); G = np.load("out/render/main.npy"); cams = json.load(open("out/render/cams.json")); ims = []
for f in (20, 90):
  for ci in range(3):
    im = cv2.imread(f"out/render/main_{ci}/{f:04d}.jpg")
    if im is None: continue
    c = cams[ci]; p = G[f]@np.array(c["R"]).T+c["t"]; uv = (c["f"]*p[:, :2]/p[:, 2:]+[960, 540])*(1280/1920)
    for u in uv: cv2.circle(im, (int(u[0]), int(u[1])), 4, (0, 0, 255), -1)
    ims.append(im[60:700, 340:940])
n = len(ims)//2; cv2.imwrite("out/check.jpg", np.vstack([np.hstack(ims[:n]), np.hstack(ims[n:])]))
