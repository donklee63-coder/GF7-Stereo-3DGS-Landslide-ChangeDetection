import json,sys,copy,hashlib
from pathlib import Path
import numpy as np,cv2,rasterio
from rasterio.transform import from_bounds,array_bounds
from rasterio.warp import reproject,Resampling
from rasterio.features import rasterize
from shapely.geometry import Polygon,Point,box,mapping
from shapely.ops import transform
from scipy import ndimage
from pyproj import Transformer

repo=Path(sys.argv[1]);o=Path(sys.argv[2]);sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from satellite_3dgs_reconstruct import load_rpc_model,ViewSpec,geo3d
import satellite_3dgs_reconstruct as core
import satellite_observability as ob
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1_alignment_repair"))
from geometry import fit_one,pinhole_stats,AffineRPC,read_json as read,save_json as save,sha
s2=repo/"outputs/stage2_single_epoch_audit_2026-11-29"
b=read(s2/"camera_bundle_aligned.json")
bm=read(s2/"stage1_planimetric_freeze_manifest.json")
assert sha(s2/"camera_bundle_aligned.json")==bm["files"]["camera_bundle_aligned.json"]
crs=b["crs"]
tow=Transformer.from_crs(4326,crs,always_xy=True)
tog=Transformer.from_crs(crs,4326,always_xy=True)
def fig7(c,r):return (102.025+(c-244)*.008/228,30.983-(r-95)*.008/265)
def digit(pts):return transform(tow.transform,Polygon([fig7(*p) for p in pts]).buffer(0))
slide=digit([(210,120),(250,110),(310,128),(366,153),(440,198),(426,239),(400,274),(372,323),(342,371),(310,395),(266,410),(230,414),(199,376),(153,350),(119,316),(127,278),(149,251),(181,224),(202,196),(211,175)])
toe=digit([(205,116),(235,105),(246,149),(238,221),(213,270),(167,314),(135,346),(111,322),(130,272),(148,246),(173,227),(194,208),(199,166)])
# River segments are search-context areas digitized from the blue river in Fig. 7;
# they are not a published flood-deposit polygon.
river=transform(tow.transform,__import__("shapely").geometry.LineString([fig7(*xy) for xy in [(65,324),(99,286),(127,252),(153,232),(176,205),(188,170),(193,111),(199,73)]]))
channel=river.buffer(35)
P=Point(*tow.transform(102.024,30.979))
best=None
for e in np.arange(slide.centroid.x-300,slide.centroid.x+300,10):
 for n in np.arange(slide.centroid.y-300,slide.centroid.y+300,10):
    a=box(e-500,n-500,e+500,n+500)
    if not a.contains(P):continue
    z=[x.intersection(a).area/x.area for x in (slide,toe,channel)]
    val=4*z[0]+2*z[1]+.65*z[2]-.001*np.linalg.norm([e-slide.centroid.x,n-slide.centroid.y])/500
    if best is None or val>best[0]:best=(val,e,n,a,z)
_,E,N,a,covers=best
bounds=list(a.bounds)
lon0,lat0=tog.transform(E,N)
old=np.array(b["local_utm_ellipsoid_origin_e_n_h"])
def sample(path,size=1000,shift=(0,0),resampling=Resampling.bilinear):
    x,y=shift
    ar=np.full((size,size),np.nan,np.float32)
    with rasterio.open(path) as ds:
        reproject(rasterio.band(ds,1),ar,dst_transform=from_bounds(bounds[0]+x,bounds[1]+y,bounds[2]+x,bounds[3]+y,size,size),dst_crs=crs,
                  dst_nodata=np.nan,resampling=resampling)
    return ar
def wr(path,a):
    with rasterio.open(path,"w",driver="GTiff",height=a.shape[0],width=a.shape[1],count=1,
            dtype="float32",crs=crs,transform=from_bounds(*bounds,a.shape[1],a.shape[0]),nodata=np.nan,compress="deflate",tiled=True) as ds:
        ds.write(a.astype("float32"),1)
tok=o/"aligned_orthos";tok.mkdir(exist_ok=False)
ref=Path(b["reference_dem"])
dem=sample(ref)
h0=float(np.median(dem));origin=np.array([E,N,h0])
r,c=np.indices(dem.shape)
X=c+.5-500;Y=500-r-.5
outb=copy.deepcopy(b)
outb["bounds_utm"]=bounds;outb["local_utm_ellipsoid_origin_e_n_h"]=origin.tolist()
outb["center_lon_lat"]=[lon0,lat0];outb["migrated_from_sha256"]=sha(s2/"camera_bundle_aligned.json")
outb["published_representative_px_ground_lon_lat"]=[102.024,30.979]
cov={}; uv_models={}; real={}
for k,v in outb["views"].items():
    img,rpc=Path(v["image"]),Path(v["source_rpc"])
    assert sha(img)==v["image_sha256"] and sha(rpc)==v["rpc_sha256"]
    raw,_=load_rpc_model(ViewSpec(k,img,rpc,v["format"],1,k[:2]))
    if v["post_rpc_affine_6000px_col_row"] is not None:
        raw=AffineRPC(raw,v["post_rpc_affine_6000px_col_row"])
    lookup=np.asarray(v["ground_shift_to_source_utm_m"])[:2]
    shift=np.asarray(v["terrain_lookup_shift_to_source_utm_m"])
    hp=sample(ref,shift=shift)
    xyz=np.stack([X,Y,hp-h0],axis=-1)
    class Fit:
        core=__import__("satellite_3dgs_reconstruct")
        sample_xyz=xyz[4::10,4::10].reshape(-1,3)
        def rpc_uv(self,model,pts):
            lon,lat=tog.transform(pts[:,0]+E+lookup[0],pts[:,1]+N+lookup[1])
            row,col=model.forward(lon,lat,pts[:,2]+h0)
            return np.c_[col,row]
        def fit_points(self):
            U=np.linspace(np.min(hp)-h0-30,np.max(hp)-h0+30,7)
            a=np.linspace(-500,500,13)
            return np.stack(np.meshgrid(a,a,U,indexing="ij"),axis=-1).reshape(-1,3)
    fr=Fit()
    oldp=np.array(v["pinhole_full_source_params"])
    oldp[7:10]+=geo3d.rodrigues(oldp[4:7])@(origin-old)
    pin,di=fit_one(fr,raw,oldp)
    v["pinhole_full_source_params"]=pin.tolist()
    v["comparison_to_composed_rpc"]=pinhole_stats(fr,raw,pin)
    assert v["comparison_to_composed_rpc"]["p95_px"]<1.5
    points=xyz.reshape(-1,3)
    uv=fr.rpc_uv(raw,points).reshape(1000,1000,2)
    with rasterio.open(img) as ds:
        dn=ds.read(1,masked=True).astype("float32").filled(np.nan)
        coverage=(uv[...,0]>=0)&(uv[...,0]<ds.width-1)&(uv[...,1]>=0)&(uv[...,1]<ds.height-1)
    ortho=cv2.remap(dn,uv[:,:,0].astype("float32"),uv[:,:,1].astype("float32"),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=float("nan"))
    wr(tok/f"{k}.tif",ortho);real[k]=ortho;cov[k]=coverage
    print(k,v["comparison_to_composed_rpc"],"coverage",coverage.mean(),flush=True)
save(o/"camera_bundle_4b.json",outb)
regs={k:geometry for k,geometry in [("reactivated_fig7",slide),("toe_fig7",toe),("river_reach_approximation",channel)]}
features=[]
for k,v in {**regs,"analysis_window":a}.items():
    features.append(dict(type="Feature",geometry=mapping(transform(tog.transform,v)),properties={"name":k}))
save(o/"window_and_literature_context.geojson",dict(type="FeatureCollection",features=features))
tt=from_bounds(*bounds,1000,1000)
rm={k:rasterize([(mapping(v),1)],out_shape=dem.shape,transform=tt).astype(bool) for k,v in regs.items()}
covall=np.logical_and.reduce(list(cov.values()))
coverage_summary={"window_utm":bounds,"center_lon_lat":[lon0,lat0],"pixel_m":1000/512,
                  "literature_proxy_area_or_reference_reach_inside":dict(zip(regs,covers)),
                  "published_fig7_proxy_bounds_utm":list(slide.bounds),
                  "published_point_inside":a.contains(P),"all_four_source_inside_in_window":float(covall.mean()),
                  "region_four_view_valid_fraction_in_window":{k:float(covall[mask].mean()) for k,mask in rm.items()},
                  "reference_point_distance_to_window_edges_m":float(a.boundary.distance(P)),
                  "proxy_status":"Approximate digitization of published Fig. 7 with 2 longitude/latitude ticks, no surveyed deposit boundary"}
save(o/"window_coverage.json",coverage_summary)
np.savez_compressed(o/"context_masks_1m.npz",**rm,all_four_inside=covall)
wr(o/"reference_dem.tif",dem)
# New view observability. Terrain shadows follow the existing solar/time convention
# on the migrated window; outside-window rays are evaluated against a padded DEM.
c0=read(repo/"examples/gf7_observability_v2.json")
p=1000/512
oTr=from_bounds(*bounds,512,512)
x,y=np.meshgrid(np.arange(512)*p+E-500+p/2,N+500-p/2-np.arange(512)*p)
slon,slat=tog.transform(x,y)
D=sample(ref,512)
north,east=np.gradient(ndimage.gaussian_filter(D,4),p,p)
sl=np.degrees(np.arctan(np.hypot(north,east)))
prevsol=read(repo/"outputs/observability_gf7_v2_2026-11-26/observability_report.json")["solar"]
def clear_sun(look,lookup):
    sun=prevsol[look]
    az=np.radians(sun["azimuth_deg"]); alt=np.radians(sun["elevation_deg"])
    direction=np.array([np.sin(az),np.cos(az)])
    yy=np.gradient(D,axis=0)/p; xx=np.gradient(D,axis=1)/p
    incidence=(np.sin(alt)-np.cos(alt)*(direction[0]*xx-direction[1]*yy))/np.sqrt(1+xx**2+yy**2)
    pad=1050; res=4
    tall=int(3000/res); pad=1000
    sx,sy=lookup
    arr=np.full((tall,tall),np.nan,dtype=np.float32)
    with rasterio.open(ref) as src:
        reproject(rasterio.band(src,1),arr,dst_transform=from_bounds(E-1500+sx,N-1500+sy,E+1500+sx,N+1500+sy,tall,tall),
                 dst_crs=crs,dst_nodata=np.nan,resampling=Resampling.bilinear)
    px0=(x-E+1500)/res-.5;py0=(N+1500-y)/res-.5
    under=ndimage.map_coordinates(arr,[py0,px0],order=1,cval=np.nan)
    shadow=np.zeros((512,512),bool)
    for j in np.arange(20,1001,20):
        hh=ndimage.map_coordinates(arr,[py0-direction[1]*j/res,px0+direction[0]*j/res],order=1,cval=np.nan)
        shadow|=np.isfinite(hh)&(hh>under+np.tan(alt)*j+2)
    return (incidence>=.08)&~shadow,shadow
spectral=[]
sunlit=[]
raw512={}
shadow=np.zeros(D.shape,bool)
color_valid=np.ones(D.shape,bool)
texture=np.ones(D.shape,bool)
for epoch in ["T1","T2"]:
    vv=outb["views"][f"{epoch}_FWDPAN"]; sh=vv["terrain_lookup_shift_to_source_utm_m"]
    aa,bb=clear_sun(epoch,sh);shadow|=bb;sunlit.append(aa)
    specs=next(m for m in c0["multispectral"] if m["epoch"]==epoch)
    specs["image"]=str((repo/"examples"/specs["image"]).resolve())
    specs["rpc"]=str((repo/"examples"/specs["rpc"]).resolve())
    specs["metadata"]=str((repo/"examples"/specs["metadata"]).resolve())
    import inspect
    fields=ob.Grid.__dataclass_fields__
    lens,_lats=tog.transform(x+sh[0],y+sh[1])
    group={"bounds":tuple(bounds),"crs":crs,"size":512,"transform":oTr,
           "x":x,"y":y,"lon":lens,"lat":_lats,"pixel_size_m":p}
    missing=set(fields)-set(group)
    if missing:group.update({k:{"longitude":lens,"latitude":_lats,"xs":x[0],"ys":y[:,0],"size":512}.get(k) for k in missing})
    grid=ob.Grid(**{k:group[k] for k in fields})
    inval,qual,detail=ob.evaluate_multispectral(specs,sample(ref,512,sh),grid,c0["multispectral_quality"])
    spectral.append(inval|~qual)
    save(o/f"{epoch}_spectral_provenance.json",detail)
    for look in ["FWD","BWD"]:
        key=f"{epoch}_{look}PAN";im=sample(tok/f"{key}.tif",512,resampling=Resampling.average)
        raw512[key]=im
        val=np.isfinite(im)&(im>dict(T1_FWDPAN=245,T1_BWDPAN=260,T2_FWDPAN=115,T2_BWDPAN=78)[key])&(im<1950)
        color_valid&=val
        gray=np.nan_to_num(im,nan=0)
        mu=ndimage.uniform_filter(gray,5);std=np.sqrt(np.maximum(0,ndimage.uniform_filter(gray*gray,5)-mu*mu))
        texture &= std/(mu+32)>.02
snow=np.logical_or.reduce(spectral)
obs=np.logical_and.reduce([np.isfinite(v) for v in raw512.values()])&texture
clear=obs&~snow&np.logical_and.reduce(sunlit)&color_valid
reg512={k:rasterize([(mapping(v),1)],out_shape=D.shape,transform=oTr).astype(bool) for k,v in regs.items()}
np.savez_compressed(o/"window_data.npz",e=x-E,n=y-N,dem=D,slope=sl,clear=clear,obs=obs,shadow=shadow,
                    snow=snow,**reg512,**raw512)
save(o/"mask_coverage.json",{"all_views_textured_valid":float(obs.mean()),"clear":float(clear.mean()),
  "shadow_fraction":float(shadow.mean()),"snow_or_invalid_MUX":float(snow.mean()),"clear_pixels":int(clear.sum()),
  "region_clear_in_window":{k:float(clear[v].mean()) for k,v in reg512.items()}})
print("window:",coverage_summary,"clear",int(clear.sum()),flush=True)

