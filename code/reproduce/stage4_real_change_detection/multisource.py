import csv,json,sys
from pathlib import Path
import numpy as np,rasterio
from scipy import ndimage
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.transform import from_bounds
from rasterio.windows import from_bounds as window_for_bounds,Window
from pyproj import CRS,Transformer

repo=Path(sys.argv[1]); out=Path(sys.argv[2])
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
s2root=repo/"outputs/stage2_single_epoch_audit_2026-11-29"
b=read(s2root/"camera_bundle_aligned.json")
crs=b["crs"]; bounds=b["bounds_utm"]; tr=from_bounds(*bounds,512,512)
mini=Path(read(out/"source_locations.json")["mini"])
target_extent=bounds
p=1000/512
ground=np.load(out/"prepared_ground.npz")
x,y=(ground[k] for k in ("e","n"))
rawkeys=["T1_FWDPAN","T1_BWDPAN","T2_FWDPAN","T2_BWDPAN"]
def rast(q):
    a=np.full((512,512),np.nan,np.float32)
    with rasterio.open(q) as s:
        reproject(rasterio.band(s,1),a,dst_transform=tr,dst_crs=crs,dst_nodata=np.nan,resampling=Resampling.bilinear)
    return a
def output(path,a):
    with rasterio.open(path,"w",driver="GTiff",width=a.shape[1],height=a.shape[0],count=1,dtype="float32",crs=crs,
                       transform=from_bounds(*bounds,a.shape[1],a.shape[0]),nodata=np.nan,compress="deflate") as f:
        f.write(a.astype("float32"),1)
t2=repo/"outputs/gf7_t2_tieba_dsm_laz_v3_2026-11-24/T2_tieba_v3_s4net_dsm.tif"
asp=mini/"core_asp/dsm/T2-DEM.tif"
dsm,asp2,dem=rast(t2),rast(asp),ground["dem"]
dh=dsm-dem
ah=asp2-dem
output(out/"T2_S4Net_minus_reference_DEM.tif",dh)
output(out/"T2_ASP_minus_reference_DEM.tif",ah)
SOURCES=[("pre","S2A_47RQQ_20200414_1_L2A",2020,4),("post","S2B_47RQQ_20200827_1_L2A",2020,8)]
base="https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/47/R/QQ"
remote={}
def fetch():
    pack={}
    n=100
    sTr=from_bounds(*bounds,n,n)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="8",
                      GDAL_HTTP_CONNECTTIMEOUT="5",GDAL_HTTP_MAX_RETRY="0"):
        for date,sid,yy,mo in SOURCES:
            for band in ("B04","B08","SCL"):
                url=f"{base}/{yy}/{mo}/{sid}/{band}.tif"
                a=np.full((n,n),np.nan,np.float32)
                with rasterio.open(url) as s:
                    if s.crs is None:raise RuntimeError(url)
                    ext=transform_bounds(crs,s.crs,*bounds)
                    window=window_for_bounds(*ext,s.transform)
                    ints=[np.floor(window.col_off)-2,np.floor(window.row_off)-2,
                          np.ceil(window.col_off+window.width)+2,np.ceil(window.row_off+window.height)+2]
                    win=Window(ints[0],ints[1],ints[2]-ints[0],ints[3]-ints[1])
                    chunk=s.read(1,window=win,masked=True).astype("float32").filled(np.nan)
                    reproject(chunk,a,src_transform=s.window_transform(win),src_crs=s.crs,src_nodata=np.nan,
                              dst_transform=sTr,dst_crs=crs,dst_nodata=np.nan,
                              resampling=Resampling.nearest if band=="SCL" else Resampling.bilinear)
                    remote[date+"_"+band]={"url":url,"native_resolution":list(s.res)}
                pack[date+"_"+band]=a
    if not all(np.isfinite(a).mean()>.8 for a in pack.values()):raise RuntimeError("insufficient COG overlap")
    np.savez_compressed(out/"sentinel2_native_source_chips.npz",**pack)
    nd=[]
    for epoch in ("pre","post"):
        r,k,q=[pack[epoch+"_"+s] for s in ("B04","B08","SCL")]
        nd.append(np.where(np.isin(q,[4,5])&(r+k>0),(k-r)/np.maximum(k+r,1),np.nan))
    return (nd[1]-nd[0],sTr,"native_10m_window_with_SCL")
try:
    dd,sTr,source=fetch()
except Exception as e:
    cache=mini/"s2_check"
    # Fallback keeps archive geometry and its actual overview resolution visible.
    pre,post=[np.load(cache/f"ndvi10_{k}.npy") for k in ("pre","post")]
    rp,rq=[np.load(cache/f"red10_{k}.npy") for k in ("pre","post")]
    assert pre.shape==post.shape==rp.shape==rq.shape==(100,100)
    srs="EPSG:32647"
    tx,ty=Transformer.from_crs(4326,srs,always_xy=True).transform(102.034,30.9833)
    sTr=from_bounds(tx-500,ty-500,tx+500,ty+500,100,100)
    dd=np.where((rp>0)&(rq>0)&np.isfinite(pre)&np.isfinite(post),post-pre,np.nan)
    source="archived_native_10m_window_transform_reconstructed_no_SCL"
    remote["failure"]=str(e)
    remote["archive"]=str(cache)
    remote["source_script"]=str(mini/"fetch_s2_window.py")
    remote["src_crs"]=srs
    remote["source_transform"]=list(sTr)[:6]
    remote["note"]="Archived native-resolution window; no SCL available. Sentinel radiometric context only."
ss=np.full((512,512),np.nan,np.float32)
reproject(dd,ss,src_transform=sTr,src_crs=crs if source.startswith("native") else srs,
          src_nodata=np.nan,dst_transform=tr,dst_crs=crs,dst_nodata=np.nan,resampling=Resampling.nearest)
output(out/"Sentinel2_NDVI_August_minus_April.tif",ss)
transform=Transformer.from_crs(4326,crs,always_xy=True)
ex,nn=transform.transform(102.024,30.979)
origin=b["local_utm_ellipsoid_origin_e_n_h"]
published=[ex-origin[0],nn-origin[1]]
dist=np.hypot(max(bounds[0]-ex,0.,ex-bounds[2]),max(bounds[1]-nn,0.,nn-bounds[3]))
centers=Transformer.from_crs(crs,4326,always_xy=True).transform(origin[0],origin[1])
r=read(out/"search_results.json")
def median(a,mask):
    vv=a[mask&np.isfinite(a)]
    return (float(np.median(vv)) if len(vv) else None,int(len(vv)))
def range_evidence(m,ring):
    ev={}
    for name,a in [("S4Net",dh),("ASP",ah)]:
        mid,nn=median(a,m)
        bg,npix=median(a,ring)
        ev[name]={"patch_valid_cells":nn,"ring_valid_cells":npix,"patch_median_m":mid,"ring_median_m":bg,
                  "ring_adjusted_m":None if mid is None or bg is None else mid-bg}
    vi,no=median(ss,m)
    ev["sentinel"]={"ndvi_difference_sampled_1p95m_cells":no,"patch_median":vi}
    return ev
sorted_rows=sorted([q for q in r["centers"] if not q["within_control_buffer"]], key=lambda z:z["min_relative_gain"],reverse=True)
chosen=[]
for q in sorted_rows:
    a=q["east_local_m"]; b0=q["north_local_m"]
    if any(np.hypot(a-u["east_local_m"],b0-u["north_local_m"])<80 for u in chosen):continue
    d2=(x-a)**2+(y-b0)**2
    disk=d2<=1600
    ring=(d2>=2500)&(d2<=85**2)
    ev=range_evidence(disk,ring)
    reasons=["below_empirical_two_view_threshold"] if not q["passes_two_view_threshold"] else []
    if (q["FWD_gain"]<=0 or q["BWD_gain"]<=0):reasons.append("no_same_candidate_gain_in_both_views")
    contrast=[ev[k]["ring_adjusted_m"] for k in ["S4Net","ASP"]]
    if all(v is not None for v in contrast) and any(v*q["height_m"]<=0 for v in contrast):reasons.append("height_sign_incompatible_between_hypothesis_and_one_or_more_topographic_comparisons")
    if any(v is None for v in contrast):reasons.append("one_or_more_topographic_comparisons_missing")
    reasons.append("no_independent_coregistered_pre_and_post_elevation")
    q=dict(q,rank=len(chosen)+1,topographic=ev,quality={
        "clear_fraction":float(ground["clear"][disk].mean()),"shadow_fraction":float(ground["shadow"][disk].mean()),
        "spectral_exclusion_fraction":float(ground["snow"][disk].mean()),
        "weak_change_annotation_fraction":float(ground["suspected"][disk].mean()),
        "median_slope_deg":float(np.median(ground["slope"][disk]))},classification="unconfirmed",reasons=reasons)
    chosen.append(q)
    if len(chosen)>=5:break
save(out/"multisource_evidence.json",{"top":chosen,"confirmed_patches":0,"elevation_sources":{
    "S4Net":str(t2),"ASP":str(asp),"reference":b["reference_dem"],
    "temporal_meaning":"T2 DSM minus SRTM reference; not exact T1-to-T2 change; both stereo products derived from this mission",
    "no_independent_temporally_paired_3D_available":True},
    "sentinel2":{"source":source,"data":remote,"dates":["2020-04-14","2020-08-27"],"seasonal_confound":True},
    "study_aoi_check":{"aoi_center_lon_lat":list(centers),"paper_location_lon_lat":[102.024,30.979],
      "paper_point_local_EN_m":published,"nearest_aoi_distance_m":float(dist),
      "paper":"https://www.mdpi.com/2072-4292/14/1/68","interpretation":"published representative point only; event polygon not used"},
    "field_event_context":"https://link.springer.com/article/10.1007/s10346-021-01777-4"})
np.savez_compressed(out/"multisource_plot_data.npz",S4Net_dh=dh,ASP_dh=ah,Sentinel_NDVI=ss)
for q in chosen:
    print(q["rank"],q["center_id"],q["height_m"],q["min_relative_gain"],q["topographic"],q["quality"],flush=True)
print("sentinel",source,"published local/distance",published,dist,flush=True)

