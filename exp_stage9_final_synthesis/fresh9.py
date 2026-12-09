from common9 import D,S8,locked
from camera8 import *
from scipy.spatial import cKDTree
from shapely.geometry import shape,mapping
from shapely.ops import transform,unary_union
from rasterio.features import rasterize
from rasterio.transform import from_bounds
import warnings
from collections import defaultdict
def make_ortho(sc,j):
    axis=np.arange(3000,dtype=float)+.5
    a=np.zeros((3000,3000),np.float32)
    for y in range(0,3000,80):
        e,n=np.meshgrid(axis-1500,1500-axis[y:y+80]);h=sc.terrain(e,n)
        uv=sc.uv(j,e,n,h,"adjusted")
        img=np.nan_to_num(uv,nan=-4000.).astype("f4")
        a[y:y+len(e)]=cv2.remap(sc.images[j],img[:,:,0],img[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    return a
def features(im,mask):
    valid=mask&np.isfinite(im)&(im>0)
    lo,hi=np.percentile(im[valid],[1,99.6])
    gray=np.clip((im-lo)*255/max(1.,hi-lo),0,255).astype("u1")
    enhanced=cv2.createCLAHE(2.,(32,32)).apply(gray)
    det=cv2.SIFT_create(nfeatures=42000,contrastThreshold=.012,edgeThreshold=12)
    kp,desc=det.detectAndCompute(enhanced,(valid*255).astype("u1"))
    xy=np.array([q.pt for q in kp]);desc=desc/np.maximum(1e-10,desc.sum(1,keepdims=True))
    return xy,np.sqrt(desc)
def pair(aa,bb,radius):
    ax,ad=aa;bx,bd=bb
    def best(x,d,y,yd):
        near=cKDTree(y).query_ball_point(x,radius)
        out={}
        for i,inds in enumerate(near):
            if len(inds)<2:continue
            # RootSIFT descriptors have unit L2 norm; use exact local distances.
            ids=np.asarray(inds);dd=np.sum((yd[ids]-d[i])**2,axis=1)
            ix=np.argpartition(dd,1)[:2];v0,v1=sorted(ix,key=lambda q:dd[q])
            if dd[v0]<.82**2*dd[v1]:out[i]=(int(ids[v0]),float(np.sqrt(dd[v0]/max(1e-10,dd[v1]))))
        return out
    fw=best(ax,ad,bx,bd);bw=best(bx,bd,ax,ad)
    return {i:(j,max(r,bw[j][1])) for i,(j,r) in fw.items() if j in bw and bw[j][0]==i}
def blockrole(block):
    code=int(hashlib.sha256(("S8-250m:"+str(block)).encode()).hexdigest()[:8],16)
    return "holdout" if code%3==0 else "fit"
def main():
    locked();cv2.setNumThreads(4);sc=Scene(True);sc.rpc_test()
    sc.coeff=np.array(read(S8/"physical_camera_fit.json")["optimizer"]["coeff"])
    old={int(q["block"]) for q in rows(S8/"collar_tracks.csv")}
    rr,cc=np.ogrid[:3000,:3000]
    mask=np.load(S8/"collar_selection.npz")["stable"] & ~np.isin((rr//250)*12+cc//250,list(old))
    print(stamp(),"outside stable proxy m2",mask.sum(),flush=True)
    features_by_view=[]
    for j,k in enumerate(KEYS):
        im=make_ortho(sc,j);aa=features(im,mask);features_by_view.append(aa);print(stamp(),k,len(aa[0]),flush=True)
    edges={};logs={}
    for j,k in [(2,3),(2,0),(3,1),(0,1),(2,1),(3,0)]:
        tree=pair(features_by_view[j],features_by_view[k],65 if (j<2)==(k<2) else 110)
        edges[j,k]=tree;edges[k,j]={b:(a,c) for a,(b,c) in tree.items()}
        logs[f"{j}-{k}"]=len(tree);print(stamp(),"edge",j,k,len(tree),flush=True)
    tracks=[]
    for t2f,(t2b,score0) in edges[2,3].items():
        idx={2:t2f,3:t2b};scores=[score0];ambig=False
        for _ in range(2):
            for dest in (0,1):
                guesses=[edges[src,dest][i] for src,i in list(idx.items()) if src!=dest and i in edges[src,dest]]
                if not guesses:continue
                ids={v[0] for v in guesses}
                if len(ids)>1 or (dest in idx and idx[dest] not in ids):ambig=True
                idx[dest]=guesses[0][0];scores.extend([v[1] for v in guesses])
        if ambig or len(idx)<4:continue
        q=np.array([features_by_view[j][0][idx[j]] for j in range(4)]);loc=np.stack((q[:,0]+.5-1500,1500-q[:,1]-.5),axis=1)
        anchor=loc[2];col,row=np.floor((anchor+[1500,0])/[250,1]).astype(int)[0],int((1500-anchor[1])//250)
        block=row*12+col
        bs=((1500-loc[:,1])//250)*12+((loc[:,0]+1500)//250)
        if block in old or not (bs==block).all():continue
        z=sc.terrain(*loc.T)
        uv=np.array([sc.uv(j,*loc[j],z[j],"adjusted") for j in range(4)])
        tracks.append(dict(anchor=anchor,uv=uv,score=max(scores),block=int(block)))
    chosen=[];by=defaultdict(list)
    for a in sorted(tracks,key=lambda x:(x["score"],x["anchor"][0],x["anchor"][1])):
        ss=by[a["block"]]
        if len(ss)<4 and all(np.linalg.norm(a["anchor"]-x["anchor"])>=30 for x in ss):ss.append(a);chosen.append(a)
    cols=["id","role","block","e","n","seed_height","worst_ratio"]+[f"{key}_{v}" for key in KEYS for v in ("col","row")]
    out=[]
    for i,q in enumerate(chosen):
        e,n=q["anchor"];flat=[i,"fresh",q["block"],e,n,float(sc.terrain(e,n)),q["score"],*q["uv"].reshape(-1)]
        out.append(dict(zip(cols,flat)))
    from common9 import table as write9,save as save9
    write9("fresh_observations.csv",out,cols)
    save9("fresh_receipt.json",dict(time=stamp(),stable_proxy_area_m2=int(mask.sum()),features=[len(q[0]) for q in features_by_view],edges=logs,consistent_four_before_thinning=len(tracks),n=len(out),fit=sum(q["role"]=="fit" for q in out),fresh_holdout=sum(q["role"]=="fresh" for q in out)))
    print(stamp(),"four-track finish",len(tracks),len(out),flush=True)
if __name__=="__main__":main()
