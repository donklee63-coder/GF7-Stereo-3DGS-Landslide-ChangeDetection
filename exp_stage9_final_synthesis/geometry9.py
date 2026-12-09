from common9 import *
import bundle8 as ba
from camera8 import Scene,KEYS
import numpy as np

def audit(sc,records,known=None):
    obs=np.array([[[float(q[k+"_col"]),float(q[k+"_row"])] for k in KEYS] for q in records])
    start=np.array([[float(q[k]) for k in ("e","n","seed_height")] for q in records])
    x2,r2=ba.tri(sc,start,obs,(2,3),"base")
    prior=np.array(read(S8/"physical_camera_fit.json")["optimizer"]["coeff"])
    sc.coeff=prior
    x1,r1=ba.tri(sc,x2,obs,(0,1),"adjusted")
    good=(r1<=3)&(r2<=3)&np.isfinite(x1).all(1)&np.isfinite(x2).all(1)
    if known is None:
        fit=good&np.array([q["role"]=="fit" for q in records])
        assert fit.sum()>=5
        opt=ba.fit(sc,x2[fit],obs[fit]);assert np.isfinite(sc.coeff).all()
        save("camera9.json",opt)
    else:sc.coeff=np.array(known)
    post,rp=ba.tri(sc,x2,obs,(0,1),"adjusted")
    return [dict(id=q["id"],role=q["role"],block=q["block"],pre_T1_px=r1[i],pre_T2_px=r2[i],kept=bool(good[i]),post_T1_px=rp[i],prior_dz_m=(x1-x2)[i,2],post_dz_m=(post-x2)[i,2],post_de_m=(post-x2)[i,0],post_dn_m=(post-x2)[i,1]) for i,q in enumerate(records)]
if __name__=="__main__":
    locked()
    fresh=len(sys.argv)>1
    rr=rows(D/"fresh_observations.csv" if fresh else S8/"collar_tracks.csv")
    if rr:out=audit(Scene(),rr,read(D/"camera9.json")["coeff"] if fresh else None)
    else:out=[]
    table("fresh_qc.csv" if fresh else "archive_qc.csv",out,list(out[0]) if out else ["id","role","kept"])
    for role in set(q["role"] for q in out):
        qq=[q for q in out if q["role"]==role and q["kept"]]
        print(role,len(qq),np.sqrt(np.mean([q["post_dz_m"]**2 for q in qq])))
