"""Diagnostic three-view prediction, after the locked acceptance decision; never reselect points."""
from common9 import *
from camera8 import Scene,KEYS
from bundle8 import tri
import numpy as np
sc=Scene();sc.coeff=np.array(read(D/"camera9.json")["coeff"])
out=[]
for group,src in [("archive",S8/"collar_tracks.csv"),("fresh",D/"fresh_observations.csv")]:
    rr=rows(src)
    obs=np.array([[[float(q[k+"_col"]),float(q[k+"_row"])] for k in KEYS] for q in rr])
    start=np.array([[float(q[k]) for k in ("e","n","seed_height")] for q in rr])
    for omit in range(4):
        x,r=tri(sc,start,obs,tuple(j for j in range(4) if j!=omit),"adjusted")
        pred=np.linalg.norm(sc.uv(omit,*x.T,"adjusted")-obs[:,omit],axis=1)
        for i,q in enumerate(rr):out.append(dict(pool=group,id=q["id"],block=q["block"],omitted=KEYS[omit],three_view_rms_px=r[i],omitted_error_px=pred[i]))
table("three_view_closure.csv",out)
print([q for q in out if q["pool"]=="fresh" and q["id"]=="14"])
