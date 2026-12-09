"""Prepare non-image evidence for offline verification."""
from common9 import *
import math,gzip,io,shutil
import audit9
locked()
inputs=read(D.parent/"exp_stage6_decoupled/outputs/sites.json")
truth=[]
for p in inputs:
    for tag in ("-5m","+5m","-10m","+10m","s10m"):
        s=10 if tag=="s10m" else 0
        z=-10*math.tan(math.radians(p["slope_deg"])) if s else float(tag[:-1])
        truth.append(dict(parent=p["center_id"],scenario=tag,z=z,s=s,group="s10" if s else str(int(abs(z)))))
table("truth.csv",truth)
rr=rows(S8/"candidate_dod_overlay_8.csv");fields=("center_id","e","n","ground_n","valid_DoD_n","DoD_median_m","DoD_event","optical_median")
table("comparators.csv",[{k:q[k] for k in fields} for q in rr])
for name in ("cal_losses.csv","test_losses.csv"):
    path=D/name
    with open(path,"rb") as src,open(str(path)+".gz","wb") as dst:
        with gzip.GzipFile(filename="",fileobj=dst,mode="wb",mtime=0) as f:shutil.copyfileobj(src,f)
m,dd=audit9.calculate()
save("metrics_9.json",m)
table("center_decisions.csv",dd)
for k in ("injection","stable","landslide"):
    print(k,[(q["arm"],q.get("group",q.get("motion")),q.get("planned"),q.get("pre_positive",q.get("pre_detected")),q.get("post_positive",q.get("post_detected")),q.get("post_valid"),q.get("post_z_noise",q.get("z_error",{})).get("RMSE")) for q in m[k]])
