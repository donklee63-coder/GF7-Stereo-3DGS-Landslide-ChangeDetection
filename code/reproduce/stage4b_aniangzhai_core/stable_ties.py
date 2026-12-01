import sys,json
from pathlib import Path
import numpy as np,cv2,rasterio
from PIL import Image,ImageDraw
from scipy import ndimage
o=Path(sys.argv[1]); data=np.load(o/"window_data.npz")
cv2.setNumThreads(4)
clean=data["clear"]
rms=data["reactivated_fig7"]|data["toe_fig7"]|data["river_reach_approximation"]
outside=ndimage.distance_transform_edt(~rms,sampling=1000/512)>30
coarse=clean&outside&(data["slope"]<=32)
def normalized(raw):
    lo,hi=np.percentile(raw[np.isfinite(raw)],[2,98])
    s=np.uint8(np.clip((raw-lo)/(hi-lo),0,1)*255)
    return cv2.createCLAHE(2.2,(10,10)).apply(s)
def sift(img,mask):
    f=cv2.SIFT_create(nfeatures=7500,contrastThreshold=.023)
    kk,dd=f.detectAndCompute(img,mask.astype("uint8")*255)
    xy=np.array([k.pt for k in kk])
    return xy,np.sqrt(dd/np.maximum(dd.sum(1,keepdims=True),1e-12))
def gr(x,y,shape=512):
    return np.clip((y*shape/1000).astype(int),0,shape-1),np.clip((x*shape/1000).astype(int),0,shape-1)
def patch_ncc(a,b,pa,pb):
    v=cv2.getRectSubPix(a,(35,35),tuple(pa)).astype(np.float32)
    w=cv2.getRectSubPix(b,(35,35),tuple(pb)).astype(np.float32)
    v-=cv2.GaussianBlur(v,(0,0),3);w-=cv2.GaussianBlur(w,(0,0),3)
    return float((v*w).sum()/max(1,np.linalg.norm(v)*np.linalg.norm(w)))
cand={}
for tag in ["FWD","BWD"]:
    imgs=[]
    for t in (1,2):
        with rasterio.open(o/f"aligned_orthos/T{t}_{tag}PAN.tif") as f: imgs.append(normalized(f.read(1)))
    aa,bb=imgs
    ok=cv2.resize(coarse.astype("uint8"),(1000,1000),interpolation=cv2.INTER_NEAREST)>0
    look=cv2.dilate(ok.astype(np.uint8),np.ones((101,101),np.uint8))>0
    a,da=sift(aa,look);b,db=sift(bb,ok)
    bf=cv2.BFMatcher()
    # Top matches are searched in a broad 75 m neighbourhood; threshold chosen
    # before patch review and no displacement model is fitted.
    from scipy.spatial import cKDTree
    region=cKDTree(a).query_ball_point(b,75)
    score=[]
    for iy,(xy,ids) in enumerate(zip(b,region,strict=True)):
        if len(ids)<2:continue
        ds=np.linalg.norm(da[ids]-db[iy],axis=1)
        ix=np.argsort(ds)[:2]
        ratio=ds[ix[0]]/max(ds[ix[1]],1e-12)
        if ratio>.78:continue
        pi=a[ids[ix[0]]]
        cc=patch_ncc(aa,bb,pi,xy)
        if cc<.38:continue
        score.append((float(ratio)-cc,dict(source_xy=pi.tolist(),target_xy=xy.tolist(),ncc=cc,ratio=float(ratio))))
    points=[]
    for _,v in sorted(score,key=lambda r:r[0]):
        if any(np.linalg.norm(np.array(v["target_xy"])-p["target_xy"])<42 or np.linalg.norm(np.array(v["source_xy"])-p["source_xy"])<27 for p in points):continue
        points.append(v)
        if len(points)>=36:break
    cand[tag]=points
    for start in range(0,len(points),24):
        rows=points[start:start+24]
        im=Image.new("RGB",(6*208,((len(rows)+5)//6)*120),"#193037"); d=ImageDraw.Draw(im)
        for j,v in enumerate(rows):
            x=j%6*208;y=j//6*120
            for k,(img,key) in enumerate(zip(imgs,["source_xy","target_xy"])):
                p=cv2.getRectSubPix(img,(89,89),tuple(v[key]))
                xx=x+k*100
                im.paste(Image.fromarray(p),(xx,y))
                d.ellipse((xx+40,y+40,xx+47,y+47),outline="#58efc2",width=1)
            d.text((x,y+93),str(start+j),fill="white")
        im.save(o/f"stable_review_{tag}_{start//24}.png")
    print(tag,len(points),flush=True)
(o/"stable_matching_candidates.json").write_text(json.dumps(cand,indent=2),encoding="utf-8")

