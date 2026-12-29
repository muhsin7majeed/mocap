import sys, glob, numpy as np, cv2, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
# order must match rig.KP; MediaPipe left/right are the subject's own
S = lambda l: [l, l+1]
MP = [0, 7, 8, 11, 13, 15, 19, 17, 23, 25, 27, 31, 29, 12, 14, 16, 20, 18, 24, 26, 28, 32, 30]
name = sys.argv[1]
lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path="models/pose_landmarker_heavy.task"), running_mode=vision.RunningMode.VIDEO))
uv, conf, m3 = [], [], []; miss = 0
for i, f in enumerate(sorted(glob.glob(f"out/render/{name}/*.jpg"))):
    im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=im), int(i*1000/30))
    if not r.pose_landmarks: miss += 1; uv.append(np.full((23, 2), 960.)); conf.append(np.full(23, .05)); m3.append(m3[-1] if m3 else np.zeros((23, 3))); continue
    P = [r.pose_landmarks[0][k] for k in MP]; Q = [r.pose_world_landmarks[0][k] for k in MP]
    uv.append([[p.x*1920, p.y*1080] for p in P]); conf.append([p.visibility for p in P]); m3.append([[q.x, q.y, q.z] for q in Q])
np.savez(f"out/render/{name}.npz", uv=uv, conf=conf, m3d=m3); print(name, len(uv), "missed", miss)
