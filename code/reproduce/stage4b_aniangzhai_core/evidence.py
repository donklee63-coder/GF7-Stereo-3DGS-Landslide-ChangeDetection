import csv
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling
from pyproj import Transformer
from scipy import ndimage
from shapely.geometry import Point, mapping
from shapely.ops import transform, unary_union
from shapely.geometry import box


repo,out=map(Path,sys.argv[1:])
def load(name):
    return json.loads((out/name).read_text(encoding="utf-8"))
def save(name, data):
    (out/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
def csvwrite(name, data):
    with (out/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

b=load("camera_bundle_4b.json")
crs=b["crs"]
extent=b["bounds_utm"]
e0,n0,_=b["local_utm_ellipsoid_origin_e_n_h"]
tr=from_bounds(*extent,512,512)
towgs=Transformer.from_crs(crs,4326,always_xy=True)
region=box(*extent)
ground=np.load(out/"prepared_ground.npz")
E,N=ground["e"],ground["n"]
slide=ground["reactivated_fig7"]
toe=ground["toe_fig7"]
river=ground["river_reach_approximation"]
search=load("search_results.json")
dsm_dir=repo/"outputs/gf7_t2_tieba_dsm_laz_v3_2026-11-24"
mini=repo/"inputs/mini"
s4=dsm_dir/"T2_tieba_v3_s4net_dsm.tif"
asp=mini/"core_asp/dsm/T2-DEM.tif"
asp_t1=mini/"core_asp/dsm/T1-DEM.tif"

def regrid(path,resampling=Resampling.bilinear):
    a=np.full((512,512),np.nan,np.float32)
    with rasterio.open(path) as src:
        reproject(rasterio.band(src,1),a,dst_transform=tr,dst_crs=crs,
                  dst_nodata=np.nan,resampling=resampling)
        meta=dict(path=str(path),native_resolution_m=list(src.res),tags=src.tags())
    return a,meta

def raster(name, a):
    n,m=a.shape
    with rasterio.open(out/name,"w",driver="GTiff",width=m,height=n,count=1,crs=crs,
            transform=from_bounds(*extent,m,n),dtype="float32",compress="deflate",nodata=np.nan) as f:
        f.write(a.astype("float32"),1)

dem=ground["dem"]
s4h,s4info=regrid(s4)
asp_h,aspinfo=regrid(asp)
asp1,asp_t1_status=regrid(asp_t1)
asp_t1_status.update(valid_fraction=float(np.isfinite(asp1).mean()),median_relative_to_reference_m=float(np.nanmedian(asp1-dem)))
# Keep the native sample locations for independent optical statistics and counts.
with rasterio.open(out/"Sentinel2_NDVI_August_minus_April.tif") as f:
    ndvi=f.read(1)
    eh=f.transform.c+(np.arange(f.width)+.5)*f.transform.a-e0
    nh=f.transform.f+(np.arange(f.height)+.5)*f.transform.e-n0
    ene,nnn=np.meshgrid(eh,nh)
ndvigor,_=regrid(out/"Sentinel2_NDVI_August_minus_April.tif",Resampling.nearest)
s4_source,s4_source_meta=regrid(dsm_dir/"T2_tieba_v3_s4net_dsm_source.tif",Resampling.nearest)
dh=s4h-dem
ah=asp_h-dem
raster("T2_S4Net_minus_reference_DEM.tif",dh)
raster("T2_ASP_minus_reference_DEM.tif",ah)

def summary(arr):
    vals=arr[np.isfinite(arr)]
    return dict(n=int(len(vals)),median=float(np.median(vals)) if vals.size else None,
                p25=float(np.percentile(vals,25)) if vals.size else None,
                p75=float(np.percentile(vals,75)) if vals.size else None)

def terrain_stats(a,disk,ring):
    di,bg=summary(a[disk]),summary(a[ring])
    return dict(patch=di,ring=bg,contrast_m=di["median"]-bg["median"] if di["median"] is not None and bg["median"] is not None else None)

evidence=[]
for q in search["centers"]:
    bx,by=q["east_local_m"],q["north_local_m"]
    d2=(E-bx)**2+(N-by)**2
    disk=d2<=1600
    ring=(d2>=2500)&(d2<=85**2)
    s=terrain_stats(dh,disk,ring)
    a=terrain_stats(ah,disk,ring)
    v=summary(ndvi[(ene-bx)**2+(nnn-by)**2<=1600])
    raw_signs=[z["patch"]["median"] for z in (s,a)]
    rings=[z["contrast_m"] for z in (s,a)]
    h=q["height_m"]
    lon,lat=towgs.transform(e0+bx,n0+by)
    mask_counts=dict(
       common_clear=float(ground["clear"][disk].mean()),
       terrain_cast_shadow=float(ground["shadow"][disk].mean()),
       snow_Radiometric_proxy=float(ground["snow"][disk].mean()),
       reactivated_proxy=float(slide[disk].mean()),toe_proxy=float(toe[disk].mean()),
       river_context_proxy=float(river[disk].mean()),slope_median_deg=float(np.median(ground["slope"][disk])))
    row=dict(center_id=q["center_id"],x=bx,y=by,lon=lon,lat=lat,height_m=h,
         geom_score=q["min_relative_gain"],FWD=q["FWD_relative_gain"],BWD=q["BWD_relative_gain"],
         passes=q["passes_two_view_threshold"],outside_control_buffer=not q["within_control_buffer"],
         S4Net=s,ASP=a,ndvi=v,mask=mask_counts,
         inside_reactivated_proxy=q["inside_weak_suspected"],
         S4Net_measured_cells=int((disk&(s4_source==1)&np.isfinite(dh)).sum()),
         both_raw_DSM_sign_agree=all(z is not None and h*z>0 for z in raw_signs),
         both_ring_DSM_sign_agree=all(z is not None and h*z>0 for z in rings))
    evidence.append(row)
hits=[q for q in evidence if q["passes"] and q["outside_control_buffer"]]
hits.sort(key=lambda q:q["geom_score"],reverse=True)
groups=[]
unchecked=list(hits)
# Define a sign-consistent neighborhood on adjacent samples. Draw 40 m support
# unions only for visualization; they are larger than observed cell areas.
while unchecked:
    members=[unchecked.pop(0)]
    for current in members:
        neighbors=[q for q in unchecked if q["height_m"]*current["height_m"]>0 and
                  np.hypot(q["x"]-current["x"],q["y"]-current["y"])<=34]
        for q in neighbors:
            unchecked.remove(q)
            members.append(q)
    p=members[0]
    poly=unary_union([Point(e0+q["x"],n0+q["y"]).buffer(40) for q in members]).intersection(region)
    groups.append(dict(peak=p,center_ids=[q["center_id"] for q in members],
                      area_support_m2=float(poly.area),geometry=mapping(transform(towgs.transform,poly))))
    for q in members:
        q["group_id"]=len(groups)
for q in hits:
    q["classification"]="empirical_height_hypothesis_only"
save("screened_candidate_patches.geojson",dict(type="FeatureCollection",features=[
    dict(type="Feature",geometry=g["geometry"],properties=dict(group=i,centers=g["center_ids"],
    peak_id=g["peak"]["center_id"],height_hypothesis_m=g["peak"]["height_m"],interpretation="unverified"))
    for i,g in enumerate(groups,1)]))
save("validated_high_confidence_patches.geojson",dict(type="FeatureCollection",features=[]))
raster("validated_high_confidence_change.tif",np.where(ground["clear"],0.,np.nan))
with rasterio.open(out/"validated_high_confidence_change.tif","r+") as destination:
    destination.update_tags(SEMANTICS="0 = observable land with no independent confirmation, NaN = excluded; this is a flag, not a height measurement")
flat=[]
for q in hits:
    v=dict(center_id=q["center_id"],group=q["group_id"],lon=q["lon"],lat=q["lat"],height_gate_m=q["height_m"],
           FWD_pct=100*q["FWD"],BWD_pct=100*q["BWD"],min_pct=100*q["geom_score"],
           fig7_overlap=q["mask"]["reactivated_proxy"],foot_overlap=q["mask"]["toe_proxy"],
           river_overlap=q["mask"]["river_context_proxy"],clear_fraction=q["mask"]["common_clear"],
           slope_deg=q["mask"]["slope_median_deg"],NDVI_median=q["ndvi"]["median"],NDVI_native_n=q["ndvi"]["n"],
           both_raw_DSM_sign_agree=q["both_raw_DSM_sign_agree"],both_ring_DSM_sign_agree=q["both_ring_DSM_sign_agree"])
    for k in ("S4Net","ASP"):
        v.update({k+"_patch_m":q[k]["patch"]["median"],k+"_ring_adjusted_m":q[k]["contrast_m"],
                  k+"_valid_grid_cells":q[k]["patch"]["n"]})
    flat.append(v)
if flat:
    csvwrite("screened_candidates_multisource.csv",flat)

# Balanced comparison shows strongest result, and the strongest in-proxy
# negative and positive results including mixed-coverage candidate footprints.
top=hits[:1]
for direction in (-1,1):
    item=next((q for q in hits if q["height_m"]*direction>0 and q["inside_reactivated_proxy"]),None)
    if item and item not in top:top.append(item)
for q in hits:
    if len(top)>=3:break
    if all(np.hypot(q["x"]-p["x"],q["y"]-p["y"])>=80 for p in top):top.append(q)

# Heatmaps give the FWD and BWD scores for the same winning nonzero hypothesis.
hm=np.full((3,61,61),np.nan,np.float32)
for q in evidence:
    i=int(round((500-q["y"])*61/1000-.5))
    j=int(round((500+q["x"])*61/1000-.5))
    hm[:,i,j]=100*np.array([q["FWD"],q["BWD"],q["geom_score"]])
for arr,key in zip(hm,("FWD","BWD","conservative")):
    raster(f"candidate_{key}_score.tif",arr)

nd_data=load("sentinel_provenance.json")
elev={"S4Net":s4info,"ASP":aspinfo,"older_ASP_T1_excluded":asp_t1_status,
      "reference":b["reference_dem"],"coverage":{"S4Net":float(np.isfinite(dh).mean()),"ASP":float(np.isfinite(ah).mean())},
      "temporal_interpretation":"Two different stereo routes on the same post-event GF7 acquisition, compared to reference SRTM ellipsoid. No paired independently aligned pre/post elevation in migrated window."}
save("multisource_evidence.json",dict(
    screened_centers=len(hits),screened_groups=len(groups),confirmed_groups=0,top=top,
    groups=[{k:v for k,v in g.items() if k!="geometry"} for g in groups],
    screened=hits,elevation=elev,sentinel2=nd_data,
    comparison={"fig7_interior":sum(q["inside_reactivated_proxy"] for q in hits),
    "sign_counts":{str(d):sum(q["height_m"]*d>0 for q in hits) for d in (-1,1)},
    "both_raw_sign_consistent":sum(q["both_raw_DSM_sign_agree"] for q in hits),
    "both_ring_sign_consistent":sum(q["both_ring_DSM_sign_agree"] for q in hits)}))
np.savez_compressed(out/"multisource_plot_data.npz",S4Net=dh,ASP=ah,NDVI=ndvigor,scores=hm)
print("elevation coverage",elev["coverage"],"groups",[(g["peak"]["center_id"],g["center_ids"]) for g in groups])
for q in hits:
    print(q["center_id"],q["height_m"],round(100*q["geom_score"],3),
          [(k,q[k]["patch"]["median"],q[k]["contrast_m"],q[k]["patch"]["n"]) for k in ("S4Net","ASP")],
          q["ndvi"]["median"],q["inside_reactivated_proxy"],q["mask"]["river_context_proxy"])


