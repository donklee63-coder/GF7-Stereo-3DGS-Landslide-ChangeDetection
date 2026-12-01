import os
import json
from pathlib import Path
import cv2
import numpy as np
from pyproj import Transformer
from scipy import ndimage

cv2.setNumThreads(5)
ROOT=Path(os.environ.get("GF7_STAGE1A_OUT", Path.cwd()))
data=np.load(ROOT/"orthos.npz")
cam=json.loads((ROOT/"camera_ortho.json").read_text(encoding="utf-8"))
bounds=cam["bounds"]
rows,cols=np.mgrid[:1000,:1000]
lon,lat=Transformer.from_crs(32648,4326,always_xy=True).transform(bounds[0]+cols+.5,bounds[3]-rows-.5)
legacy=Path(os.environ.get("GF7_REPRO_ROOT", ROOT.parents[1]))/"inputs/mini/shadow_feasibility"
shadow=json.loads((legacy/"shadow_feasibility_2026-11-02.json").read_text(encoding="utf-8"))
b=shadow["bbox"]
rscale=111320
cscale=rscale*np.cos(np.radians((b["lat_min"]+b["lat_max"])/2))
res=shadow["dem"]["res_m"][0]
ridx=np.floor((b["lat_max"]-lat)*rscale/res).astype(int)
cidx=np.floor((lon-b["lon_min"])*cscale/res).astype(int)
def prior(stem):
    a=np.load(legacy/f"{stem}.npy")
    return a[ridx,cidx].astype(bool)
lit=prior("lit_T1")&prior("lit_T2")
snow=prior("snow_T1")|prior("snow_T2")
clear=lit&~ndimage.binary_dilation(snow,iterations=10)
# Target reference footprint. Known slide POI is near grid centre. Take a conservative
# 150 m circular exclusion plus river and low-light exclusions via radiometry.
slide=(rows-501.5)**2+(cols-498.5)**2<150**2
hold=((rows//200+cols//200)%2==1)
guard=((rows%200)>=15)&((rows%200)<185)&((cols%200)>=15)&((cols%200)<185)
candidate=clear&~slide&guard
print("areas",clear.mean(),candidate.mean(),flush=True)

def norm(de):
    valid=np.isfinite(de)
    qlo,qhi=np.percentile(de[valid],[2,98])
    u=np.uint8(np.clip(np.nan_to_num(de,nan=qlo)-qlo,0,qhi-qlo)*255/(qhi-qlo))
    return cv2.createCLAHE(2.5,(10,10)).apply(u)

def rootsift(a):
    return np.sqrt(a/np.maximum(a.sum(1,keepdims=True),1e-12)).astype("float32")

def details(k1,k2, a,b):
    h=18
    p=cv2.getRectSubPix(a,(h*2+1,h*2+1),tuple(k1)).astype("float32")
    q=cv2.getRectSubPix(b,(h*2+1,h*2+1),tuple(k2)).astype("float32")
    p-=cv2.GaussianBlur(p,(0,0),3)
    q-=cv2.GaussianBlur(q,(0,0),3)
    return float((p*q).sum()/max(np.linalg.norm(p)*np.linalg.norm(q),1))

def compute(view,projection):
    suffix="_pinhole" if projection=="pinhole" else ""
    raw1=data[f"T1_{view}PAN{suffix}"]
    raw2=data[f"T2_{view}PAN{suffix}"]
    a,b=norm(raw1),norm(raw2)
    min1={"FWD":245,"BWD":260}[view]
    min2={"FWD":115,"BWD":78}[view]
    mask1=np.isfinite(raw1)&(raw1>min1)&(raw1<1700)
    mask2=np.isfinite(raw2)&(raw2>min2)&(raw2<1550)&candidate
    if suffix:
        mask1 &= data[f"T1_{view}PAN_crop_mask"]
        mask2 &= data[f"T2_{view}PAN_crop_mask"]
    mask1=ndimage.minimum_filter(mask1,size=5)
    mask2=ndimage.minimum_filter(mask2,size=5)
    sift=cv2.SIFT_create(nfeatures=10000,contrastThreshold=.019)
    k1,d1=sift.detectAndCompute(a,np.uint8(mask1)*255)
    k2,d2=sift.detectAndCompute(b,np.uint8(mask2)*255)
    d1,d2=rootsift(d1),rootsift(d2)
    bf=cv2.BFMatcher()
    m12=bf.knnMatch(d1,d2,k=2)
    m21=bf.knnMatch(d2,d1,k=2)
    rec=[]
    for m,n in m12:
        mr,nr=m21[m.trainIdx]
        ratio=max(m.distance/n.distance,mr.distance/nr.distance)
        if mr.trainIdx!=m.queryIdx or ratio>.88:
            continue
        x1,y1=k1[m.queryIdx].pt
        x2,y2=k2[m.trainIdx].pt
        cc=details((x1,y1),(x2,y2),a,b)
        rec.append(dict(x1=x1,y1=y1,x2=x2,y2=y2,ratio=ratio,ncc=cc,dx=x2-x1,dy=y2-y1,
                         block=f"{int(y2)//200}{int(x2)//200}",hold=bool(hold[int(y2),int(x2)])))
    print(view,projection,len(k1),len(k2),"matches",len(rec),"fit/hold",sum(not v["hold"] for v in rec),sum(v["hold"] for v in rec),flush=True)
    f=[v for v in rec if not v["hold"] and v["ratio"]<.82]
    for vs in [f,[v for v in f if v["ncc"]>.25], [v for v in rec if v["ncc"]>.35 and not v["hold"]]]:
        if not vs: continue
        xy=np.array([[v["dx"],v["dy"]] for v in vs])
        h=((np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=-1))<=18).sum(axis=1)
        v=xy[h.argmax()]
        print("fit peak",np.round(v,2),h.max(), "n",len(vs),flush=True)
    (ROOT/f"candidates_{view}_{projection}.json").write_text(json.dumps(rec,indent=2),encoding="utf-8")

if __name__=="__main__":
    for projection in ["pinhole","rpc"]:
        for view in ["BWD","FWD"]:
            compute(view,projection)
