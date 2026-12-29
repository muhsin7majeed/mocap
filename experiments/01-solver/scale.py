import real; from real import *
from solver import rigid
from metrics import BODY
ll=lambda X:[round(float(np.median(np.linalg.norm(X[:,I[a+s]]-X[:,I[b+s]],axis=1))),3) for a,b in (("hip","kn"),("kn","an"),("sh","hip"),("sh","el"),("el","wr")) for s in "LR"]
print("bl",bl); print("truth  ",ll(G))
for i in range(3): print("mp cam",i,ll(m[i]["m3d"]))
for k in ("1_camera","2_cameras_together_(80_deg)","3_cameras_together"):
    X=np.load(f"out/real_{k}.npy"); print(k,ll(X),"best scale",round(rigid(X[:,BODY].reshape(-1,3),G[:,BODY].reshape(-1,3),scale=True)[2],3))
