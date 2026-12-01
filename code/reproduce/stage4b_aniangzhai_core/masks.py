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
tok=o/"aligned_orthos"
ref=Path(b["reference_dem"])
outb=read(o/"camera_bundle_4b.json")
regs={"reactivated_fig7":slide,"toe_fig7":toe,"river_reach_approximation":channel}
coverage_summary=read(o/"window_coverage.json")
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
    elevation=sample(ref,512,lookup)
    yy=np.gradient(elevation,axis=0)/p; xx=np.gradient(elevation,axis=1)/p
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


