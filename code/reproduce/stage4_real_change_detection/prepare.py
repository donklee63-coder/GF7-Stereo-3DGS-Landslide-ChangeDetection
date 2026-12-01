import csv,json,sys
from pathlib import Path
import numpy as np,rasterio
from scipy import ndimage
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import reproject,Resampling
from pyproj import CRS,Transformer
G=Path(sys.argv[1]); O=Path(sys.argv[2])
S=G/"outputs/stage2_single_epoch_audit_2026-11-29"
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
B=read(S/"camera_bundle_aligned.json")
p=1000/512
tr=from_bounds(*B["bounds_utm"],512,512)
origin=np.array(B["local_utm_ellipsoid_origin_e_n_h"][:2])
x=np.arange(512)*p+p/2-500
e,n=np.meshgrid(x,-x)
def grid(path, method=Resampling.bilinear):
    val=np.full((512,512),np.nan,np.float32)
    with rasterio.open(path) as r:
        reproject(rasterio.band(r,1),val,dst_crs=B["crs"],dst_transform=tr,dst_nodata=np.nan,resampling=method)
    return val
def geo_grid(path,v):
    with rasterio.open(path,"w",driver="GTiff",height=512,width=512,count=1,dtype="float32",
                       transform=tr,crs=B["crs"],nodata=np.nan,compress="deflate",tiled=True) as d:d.write(v.astype("float32"),1)
def disk(xx,yy,r):return (e-xx)**2+(n-yy)**2<=r**2
rdir=G/"outputs/observability_gf7_v2_2026-11-26/masks"
def binary(tag):
    a=grid(rdir/f"{tag}.tif",Resampling.nearest)
    return np.isfinite(a)&(a>0)
obs=binary("common_high_observability")
dark=binary("T1_cast_shadow")|binary("T2_cast_shadow")
snow=binary("T1_spectral_exclusion")|binary("T2_spectral_exclusion")
clear=obs&~dark&~snow&binary("T1_sunlit")&binary("T2_sunlit")
raw={}
for k in ["T1_FWDPAN","T1_BWDPAN","T2_FWDPAN","T2_BWDPAN"]:
    im=grid(S/"aligned_orthos"/f"{k}.tif",Resampling.average)
    raw[k]=im
    clear &= np.isfinite(im)&(im>dict(T1_FWDPAN=245,T1_BWDPAN=260,T2_FWDPAN=115,T2_BWDPAN=78)[k])&(im<1950)
dem=grid(Path(B["reference_dem"]))
gy,gx=np.gradient(ndimage.gaussian_filter(dem,4),p,p)
slope=np.degrees(np.arctan(np.hypot(gx,gy)))
mini=Path(B["views"]["T1_FWDPAN"]["image"]).parent.parent
labelp=mini/"asp_validation/audit/human_reviewed_labels_2026-11-02.json"
label=read(labelp)
label_masks={}
changed=np.zeros_like(clear)
risk=changed.copy()
for q in label["annotations"]:
    cls=q["className"]
    if cls!="stable" and cls not in {"change_unspecified","shadow_or_error","shadow","uncertain","no_data"}:continue
    coords=[(t["east"],t["north"]) for t in q["points"]]
    if len(coords)<3:continue
    ref=q.get("coordinateReference",label["coordinateReference"])
    if ref=="local stereographic WGS84 metres":
        ref=label["coordinateReference"]
    crs=CRS.from_user_input(ref)
    f=Transformer.from_crs(crs,B["crs"],always_xy=True)
    xy=list(zip(*f.transform(*zip(*coords))))
    geom={"type":"Polygon","coordinates":[xy if xy[0]==xy[-1] else xy+[xy[0]]]}
    ma=rasterize([(geom,1)],out_shape=clear.shape,transform=tr).astype(bool)
    if cls=="stable":label_masks[q["id"]]=ma
    elif cls=="change_unspecified":changed|=ma
    else:risk|=ma
base_stable=np.logical_or.reduce(list(label_masks.values()))
valid_area=clear&~(changed&base_stable)&~(risk&base_stable)
ties_path=S/"aligned_holdout_tiepoints.csv"
ties=list(csv.DictReader(ties_path.open(encoding="utf-8")))
fit=np.zeros_like(clear)
hold=fit.copy()
for t in ties:
    d=disk(float(t["e2"])-origin[0],float(t["n2"])-origin[1],20)
    if t["split"]=="fit":fit|=d
    else:hold|=d
refuse=disk(0,0,150)|changed|risk
known=(base_stable|hold)&~fit&~refuse
print("area",[(k,float(v.mean())) for k,v in dict(obs=obs,clear=clear,stable_mask=base_stable,hold=hold,fit=fit,change=changed,risk=risk).items()])
for ang in [15,20,25,30]:
    print(ang,"control total",int((clear&known&(slope<=ang)).sum()),"manual",int((clear&base_stable&~refuse&~fit&(slope<=ang)).sum()),
          "hold pts",int((clear&hold&~refuse&~fit&(slope<=ang)).sum()))
for t in ties:
    xx,yy=np.array([float(t["e2"]),float(t["n2"])])-origin
    dd=disk(xx,yy,40)
    vals=(dd&clear&known&(slope<=25)).sum()
    print(t['view'],t['id'],t['split'],round(xx),round(yy),int(vals),round(float(dd[clear].sum()/dd.sum()),2),
          round(float(np.median(slope[dd])),1))
for name,geom in label_masks.items():
    bb=clear&geom&~refuse&~fit
    print("label",name,int(bb.sum()),int((bb&(slope<=25)).sum()))
np.savez_compressed(O/"prepared_ground.npz",e=e,n=n,obs=obs,clear=clear,shadow=dark,snow=snow,dem=dem,slope=slope,
                    stable_manual=base_stable,stable_held_points=hold,stable_fit_points=fit,known=known,
                    suspected=changed,visual_risk=risk,**raw)
write(O/"source_locations.json",{"manual_labels":str(labelp),"stable_tiepoints":str(ties_path),"mini":str(mini)})

