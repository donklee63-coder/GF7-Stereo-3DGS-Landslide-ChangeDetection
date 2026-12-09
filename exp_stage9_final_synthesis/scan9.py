"""S9 200k static Gaussian replay. Geometry, ownership and candidate states stay fixed."""
from common9 import *
import numpy as np, torch, cv2, math
from scipy import ndimage
from camera8 import Scene
from patch8 import Images
from inject8 import stamp_native
import io7
sys.path.extend(map(str,[io7.S5,io7.S6,io7.S6B]))
from renderer import Experiment, camera_sample, transferred_colour
from objectives import census_loss
from geometry7 import site,Sensitivity
from collections import defaultdict

def cases(p,raw):
    """Reconstruct exact archived S6 and 6B real T2 chips and their donor masks."""
    import numpy as np
    for s,z in [(0.,-5.),(0.,5.),(0.,-10.),(0.,10.),(10.,-10*math.tan(math.radians(p["slope_deg"])))]:
        tag="s10m" if s else f"{z:+.0f}m"
        name=f"T2_{p['center_id']}_{tag}.npz"
        typ=abs(z)==5 and not s
        path=io7.S6/"outputs/injections"/name if typ else io7.S6B/"injections"/name
        tar=[a.copy() for a in raw];valid=[np.ones_like(a,bool) for a in raw]
        with np.load(path) as ds:
            for j,k in enumerate(io7.LOOKS):
                if typ:tar[j]=ds[k+"_real_T2_warped"];valid[j]=ds[k+"_valid"]
                else:
                    y,x=ds[k+"_offset"];im=ds[k+"_pixels"];h,w=im.shape
                    tar[j][y:y+h,x:x+w]=im;valid[j][y:y+h,x:x+w]=ds[k+"_valid"]
        yield tag,s,z,tar,valid

class Engine:
    def __init__(self):
        self.m=m=Experiment();g=m.ground;self.g=g
        sc=Scene(True);sc.coeff=np.array(read(D/"camera9.json")["coeff"]);self.sc=sc
        im=Images(sc);self.im=im
        self.xyz=m.xyz.cpu().numpy()
        h=self.xyz[:,2].astype(float)+m.bundle.scene["aoi"]["height_origin_m"]
        self.color=[];self.valid=[];self.zero=[];self.radiometry=read(io7.B4/"radiometry.json")
        self.native=[];self.archive=[];self.common=[]
        for j,k in enumerate(io7.LOOKS):
            uv=sc.uv(j,self.xyz[:,0],self.xyz[:,1],h,"adjusted")
            dn=im.sample(j,uv,"low384")
            col,bad=transferred_colour(dn,self.radiometry[k],np.zeros_like(dn))
            col=m.tensor(col)[:,None].expand(-1,3).contiguous()
            self.color.append(col);self.zero.append(m.render(m.xyz,col,j,m.bg)[0][0].cpu().numpy())
            ok=m.tensor((~bad).astype("float32"))[:,None].expand(-1,3).contiguous()
            value,alpha=m.render(m.xyz,ok,j,m.black)
            mask=m.legacy_masks[j] & (value[0]>=.999*alpha) & (alpha>=.6)
            self.valid.append(mask.cpu().numpy())
            raw=m.bundle.targets[j][0].cpu().numpy()
            with np.load(io7.S6/"outputs/injections/unaltered_T2.npz") as ds:np.testing.assert_array_equal(raw,ds[k])
            self.archive.append(raw)
            a,ok=im.coarse[j+2];self.native.append(a);self.common.append(ok.astype(bool))
        self.base={"archive":self.archive,"native":self.native}
        self.sens=Sensitivity()
        self.sites=read(S7/"centers_7.json");self.owner=np.load(S7/"block_ownership.npy")
        self.auxdisk={}
        for p in self.sites["heldout"]:
            b=p["stable_block"]
            if p["role"]=="new_stable":
                m.stable[b]=m.tensor(camera_sample((self.owner==b).astype("f4"),m.step,m.xy))
        # Frozen stage-7 per-camera disjoint pixel ownership, independent of the new test scores.
        with np.load(S7/"new_block_camera_ownership.npz") as f:
            self.ownership=[f[k] for k in io7.LOOKS]
        self.grad=np.gradient(ndimage.gaussian_filter(g["dem"],4),m.step,m.step)
        self.inj=read(io7.S6/"outputs/sites.json")
        self.scenarios={}
        for p in self.inj:
            variants={"observed":self.base}
            masks={b:[v.copy() for v in self.common] for b in self.base}
            for tag,s,z,tar,valid in cases(p,self.archive):
                native=[];good=[]
                for j in range(2):
                    patch,box,_=stamp_native(sc,j+2,p,s,z)
                    v,ok=im.low(j+2,(patch,box));native.append(v);good.append(ok.astype(bool))
                variants[tag]={"native":native,"archive":tar}
                for j in range(2):
                    masks["archive"][j]&=valid[j];masks["native"][j]&=good[j]
            self.scenarios[p["center_id"]]=(variants,masks)
    def in_domain(self,p,e,n):
        if max(abs(e),abs(n))>=500:return False
        i,j=int((500-n)*.512),int((500+e)*.512);b=p["stable_block"]
        if p["role"]=="slide":return bool(self.g["reactivated_fig7"][i,j])
        if p["role"]=="new_stable":return (e-p["e"])**2+(n-p["n"])**2<=p["radius"]**2
        if b>=0:return self.g["block"][i,j]==b
        return not self.g["visual_risk"][i,j]
    def sample(self,p,parent,tag,scenarios,donor):
        m=self.m; weights=m.weights(p);nG=int((weights>=.5).sum())
        block=p["stable_block"];vfield=weights*(m.stable[block] if block>=0 else m.base_clear)
        rgb=vfield[:,None].expand(-1,3).contiguous()
        layout={};minimum=25 if p["role"] in ("injection","slide") else 80
        for arm in self.base:
            views=[]
            for j in range(2):
                good=self.valid[j]&donor[arm][j]
                mask=(m.render(m.xyz,rgb,j,m.black)[0][0].cpu().numpy()>=.15)&good
                if p["role"]=="new_stable":mask&=self.ownership[j]==block
                mask&=ndimage.convolve(good.astype("i2"),np.ones((5,5),"i2"),mode="constant")>=5
                mask&=ndimage.convolve(good.astype("i2"),np.ones((7,7),"i2"),mode="constant")>=9
                rr,cc=np.where(mask);cut=(slice(max(0,rr.min()-3),rr.max()+4),slice(max(0,cc.min()-3),cc.max()+4)) if len(rr) else np.s_[:0,:0]
                views.append((int(mask.sum()),cut,mask[cut],good[cut]))
            layout[arm]=views
        modes={"vertical":[(0.,z) for z in (0,-2,2,-5,5,-10,10)],"downslope":[(s,-s*math.tan(math.radians(p["slope_deg"]))) for s in (0.,5.,10.,15.)]}
        ledger=[];out=[]
        for arm,v in layout.items():
            ledger.append(dict(parent=parent,role=p["role"],block=block,neighbor=tag,arm=arm,e=p["e"],n=p["n"],n_F=v[0][0],n_B=v[1][0],gaussians=nG,eligible=min(x[0] for x in v)>=minimum and nG>=100))
        for mode,states in modes.items():
            zero={}
            for s,z in states:
                de,dn=s*p["downhill_E"],s*p["downhill_N"]
                null=not s and not z
                if not any(a["eligible"] for a in ledger):continue
                if null:pred=self.zero
                else:
                    xyz=m.xyz+weights[:,None]*m.xyz.new_tensor([de,dn,z])
                    pred=[m.render(xyz,self.color[j],j,m.bg)[0][0].cpu().numpy() for j in range(2)]
                shifts=self.sens.displacements(p,de,dn,z)
                for arm,views in layout.items():
                    if min(v[0] for v in views)<minimum or nG<100:continue
                    for scenario,targets in scenarios.items():
                        if scenario!="observed" and (mode=="downslope")!=(scenario=="s10m"):continue
                        ls=[]
                        for j,(_,cut,mask,good) in enumerate(views):
                            a=pred[j][cut].astype(float);b=targets[arm][j][cut].astype(float)
                            ls.append(float(census_loss(a,b,good)[mask].mean()))
                        key=arm,scenario
                        if null:zero[key]=ls
                        out.append(dict(parent=parent,role=p["role"],block=block,neighbor=tag,arm=arm,scenario=scenario,motion=mode,s_m=s,dz_m=z,F_shift=shifts[0],B_shift=shifts[1],F_loss=ls[0],B_loss=ls[1],F_zero=zero[key][0],B_zero=zero[key][1]))
        return out,ledger
    def group(self,p,cal=False):
        i=p["center_id"];scenarios,donor=self.scenarios.get(i,({"observed":self.base},{a:self.common for a in self.base}))
        raw=[];ledger=[]
        for tag,(de,dn) in enumerate([(0,0),(1,0),(-1,0),(0,1),(0,-1)]):
            if cal and tag:continue
            e=p["e"]+de*1000/61;n=p["n"]+dn*1000/61
            if tag and not self.in_domain(p,e,n):continue
            q=p if not tag else site(self.g,e,n,i,p["stable_block"],p["role"],gradients=self.grad)
            a,b=self.sample(q,i,tag,scenarios,donor);raw+=a;ledger+=b
        return raw,ledger
def run():
    locked();cv2.setNumThreads(3);e=Engine()
    from audit9 import thresholds
    for name,sites in [("cal",e.sites["calibration"]),("test",e.inj+e.sites["heldout"]+e.sites["targets"])]:
        out=[];ledger=[]
        for j,p in enumerate(sites):
            a,b=e.group(p,cal=name=="cal");out+=a;ledger+=b
            if j%15==0:print(name,j,len(sites),len(out),flush=True)
        table(name+"_losses.csv",out);table(name+"_support.csv",ledger)
        if name=="cal":save("thresholds9.json",thresholds(rows(D/"cal_losses.csv")))
if __name__=="__main__":
    with torch.inference_mode():run()
