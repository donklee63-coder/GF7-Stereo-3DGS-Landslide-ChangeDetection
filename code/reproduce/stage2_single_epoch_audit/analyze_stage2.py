import argparse
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling

from aligned_bundle import import_core, read_json, save_json, sha

MODES=("static","dynamic")
META=("median_bias_m","mae_m","nmad_m","p95_abs_m")

def raster_read(path,crs,bounds,shape=(512,512),resampling=Resampling.bilinear):
    tr=from_bounds(*bounds,shape[1],shape[0])
    v=np.full(shape,np.nan,np.float32)
    with rasterio.open(path) as src:
        reproject(rasterio.band(src,1),v,dst_transform=tr,dst_crs=crs,dst_nodata=np.nan,resampling=resampling)
        meta={"shape":list(src.shape),"crs":src.crs.to_string(),"bounds":list(src.bounds),"nodata":src.nodata}
    if meta["nodata"] is not None and not np.isfinite(meta["nodata"]):
        meta["nodata"]="NaN"
    return v,meta

def step_stats(v):
    z=np.asarray(v,dtype=float)
    if not len(z):
        return {"n":0}
    med=float(np.median(z))
    return {"n":len(z),"median_bias_m":med,"mae_m":float(np.abs(z).mean()),
            "nmad_m":float(1.4826*np.median(np.abs(z-med))),
            "p95_abs_m":float(np.percentile(np.abs(z),95))}

def sample(raster,xy,px,order=1):
    coordinates=[(500-xy[:,1])/px-.5,(xy[:,0]+500)/px-.5]
    return ndimage.map_coordinates(raster,coordinates,order=order,mode="constant",cval=np.nan)

def optical_range_to_reference(points,center,dem,px,origin_h):
    ray=(points-center)/np.linalg.norm(points-center,axis=1,keepdims=True)
    def surface_diff(t):
        w=points+ray*t[:,None]
        return w[:,2]+origin_h-sample(dem,w[:,:2],px)
    zero=surface_diff(np.zeros(len(points)))
    solutions=[]
    for sign in [-1,1]:
        prev=np.zeros(len(points))
        prev_vals=zero.copy()
        left=np.full(len(points),np.nan)
        right=left.copy()
        first=left.copy()
        for dist in [2,4,8,12,16,24,32,48,64,96,128]:
            step=np.full(len(points),dist*sign,dtype=float)
            end_vals=surface_diff(step)
            pick=np.isnan(left)&np.isfinite(prev_vals)&np.isfinite(end_vals)&(prev_vals*end_vals<=0)
            left[pick]=prev[pick]
            right[pick]=step[pick]
            first[pick]=prev_vals[pick]
            prev,prev_vals=step,end_vals
        found=np.isfinite(left)
        for _ in range(8):
            mid=(left+right)/2
            value=surface_diff(mid)
            choose=found&(value*first>0)
            left[choose]=mid[choose]
            first[choose]=value[choose]
            right[found&~choose]=mid[found&~choose]
        solutions.append((left+right)/2)
    a,b=solutions
    take_a=(np.isfinite(a)&~np.isfinite(b))|(np.abs(a)<np.abs(b))
    return np.where(take_a,a,b)

def contrast(r):
    lo,hi=np.nanpercentile(r,[2,98])
    im=np.clip((r-lo)/(hi-lo),0,1)
    return np.sqrt(np.maximum(ndimage.uniform_filter(im**2,size=5)-ndimage.uniform_filter(im,size=5)**2,0.0))

def analyze(repo,out):
    core=import_core(repo)
    bundle=read_json(out/"camera_bundle_aligned.json")
    run=out/"reconstruction"
    pair={}
    occ={}
    masks={}
    imgs={}
    source_counts={}
    bounds=bundle["bounds_utm"]
    p=1000/512
    ref_path=Path(bundle["reference_dem"])
    earlier=repo/"outputs/gf7_t2_tieba_dsm_laz_v3_2026-11-24/dsm_laz_validation.json"
    asp_path=Path(read_json(earlier)["baseline_dsm"])
    reference,refmeta=raster_read(ref_path,bundle["crs"],bounds)
    asp,aspmeta=raster_read(asp_path,bundle["crs"],bounds)
    dsm_sources={"DEM":{"path":str(ref_path),"sha256":sha(ref_path),"source_metadata":refmeta},
                 "ASP":{"path":str(asp_path),"sha256":sha(asp_path),"source_metadata":aspmeta}}
    txt=[]
    for view in ["FWD","BWD"]:
        ortho,_=raster_read(out/f"aligned_orthos/T2_{view}PAN.tif",bundle["crs"],bounds,resampling=Resampling.average)
        assert np.isfinite(ortho).all()
        txt.append(contrast(ortho))
    texture=np.maximum(*txt)
    gy,gx=np.gradient(reference,p)
    slope=np.degrees(np.arctan(np.hypot(gx,gy)))

    def export_masked(path,image):
        with rasterio.open(path,"w",driver="GTiff",height=512,width=512,count=1,dtype="float32",
                           crs=bundle["crs"],transform=from_bounds(*bounds,512,512),
                           nodata=np.nan,compress="deflate",tiled=True) as dest:
            dest.write(image,1)

    rendering={}
    for mode in MODES:
        report=read_json(run/f"{mode}_report.json")
        with np.load(run/mode/"geometry_support.npz") as support:
            occ[mode]=support["occupied"]
            prior=support["prior_strength"]
            reset_delta=support["final_local_delta"]
        with rasterio.open(run/mode/f"heightmap_{mode}.tif") as src:
            h=src.read(1,masked=True).astype(np.float32).filled(np.nan)
            assert src.shape==(512,512) and src.crs.to_string()==bundle["crs"]
            np.testing.assert_allclose(src.bounds,bounds,rtol=0,atol=1e-6)
            assert src.res==(p,p)
        pair[mode]=np.where(occ[mode],h,np.nan)
        export_masked(out/f"height_observed_{mode}.tif",pair[mode])
        rendering[mode]={"gaussian_count":report["gaussian_count"],"iterations":report["iterations"],
                         "fit_metrics":report["metrics"],"elapsed_seconds":report["elapsed_seconds"],
                         "densify_history":report["densify_history"],"occupancy":float(occ[mode].mean()),
                         "priors_p10_p50_p90":np.percentile(prior,[10,50,90]).tolist(),
                         "last_interval_abs_z_delta_p95_m":float(np.percentile(np.abs(reset_delta[:,2]),95))}
    both=occ["static"] & occ["dynamic"]
    low=float(np.percentile(texture[both&np.isfinite(texture)],25))
    strat={"all":np.ones_like(both),"slope_ge_35":slope>=35,"slope_lt_35":slope<35,
           "low_texture":texture<=low,"higher_texture":texture>low,
           "steep_and_low":(slope>=35)&(texture<=low)}
    geom={}
    for label,dem in (("DEM",reference),("ASP",asp)):
        good=both&np.isfinite(dem)
        geom[label]={"common_occupied_support":{key:{mode:step_stats((pair[mode]-dem)[good&subset])
                                                      for mode in MODES} for key,subset in strat.items()},
                     "mode_specific_occupied_support":{mode:step_stats((pair[mode]-dem)[occ[mode]&np.isfinite(dem)]) for mode in MODES}}
    mechanism={}
    ray_sample=60000
    thr_opacity=.05
    for mode in MODES:
        rng=np.random.default_rng(20261129)
        with np.load(run/mode/f"gaussians_{mode}.npz") as state:
            means=state["means"]
            opacity=state["opacities"]
        pop=(opacity>=thr_opacity)&(np.abs(means[:,:2])<498).all(axis=1)
        ids=np.flatnonzero(pop)
        chosen=rng.choice(ids,size=min(ray_sample,len(ids)),replace=False)
        m=means[chosen].astype(float)
        z=m[:,2]+bundle["local_utm_ellipsoid_origin_e_n_h"][2]
        slope_p=sample(slope,m[:,:2],p)
        texture_p=sample(texture,m[:,:2],p)
        vertical=z-sample(reference,m[:,:2],p)
        vertical_asp=z-sample(asp,m[:,:2],p)
        subsets={"all":np.ones(len(m),bool),"steep":slope_p>=35,"low_texture":texture_p<=low,"steep_low":(slope_p>=35)&(texture_p<=low)}
        h0=bundle["local_utm_ellipsoid_origin_e_n_h"][2]
        result={"sampled_centers":len(m),"population_centers":len(ids),"opacity_gate":thr_opacity,
                "vertical_to_dem":{key:step_stats(vertical[mask&np.isfinite(vertical)]) for key,mask in subsets.items()},
                "vertical_to_asp":{key:step_stats(vertical_asp[mask&np.isfinite(vertical_asp)]) for key,mask in subsets.items()},
                "above_both_surfaces_gt_10m":{},"line_of_sight":{}}
        for subset,mask in subsets.items():
            mask=mask&np.isfinite(vertical)&np.isfinite(vertical_asp)
            result["above_both_surfaces_gt_10m"][subset]={
                "n":int(mask.sum()),
                "fraction":float(np.mean((vertical[mask]>10)&(vertical_asp[mask]>10)))}
        for view in ["FWD","BWD"]:
            params=bundle["views"][f"T2_{view}PAN"]["pinhole_full_source_params"]
            cam=-core.geo3d.rodrigues(params[4:7]).T@np.array(params[7:10])
            depth=optical_range_to_reference(m,cam,reference,p,h0)
            product={}
            for tag,mask in subsets.items():
                z=depth[mask&np.isfinite(depth)]
                product[tag]={"n":len(z),"unresolved":int((mask&~np.isfinite(depth)).sum()),
                              "p95_abs_range_m":float(np.percentile(np.abs(z),95)),
                              "closer_to_camera_gt_10m_fraction":float(np.mean(z>10))}
            result["line_of_sight"][view]=product
        mechanism[mode]=result
    # Select a reproducible horizontal profile by steep/low-texture support,
    # without reference to which mode has larger elevation errors.
    length=110
    base=both&np.isfinite(reference)&np.isfinite(asp)
    good=base&(slope>=35)
    reward=base.astype(float)+good+((texture<=low)&good)*1.0
    possible=np.lib.stride_tricks.sliding_window_view(reward,length,axis=1).sum(axis=2)
    occupancy=np.lib.stride_tricks.sliding_window_view(base,length,axis=1).sum(axis=2)
    eligible=(occupancy>=int(length*.60))
    if not eligible.any():
        eligible=occupancy==occupancy.max()
    row,col=np.unravel_index(np.argmax(np.where(eligible,possible,-np.inf)),possible.shape)
    selector=np.s_[row,col:col+length]
    profile={"row":int(row),"start_col":int(col),"n_cells":length,"common_count":int(base[selector].sum()),
             "rule":"highest combined shared support, slope >=35 degrees and lower quartile of joint contrast; no error term"}
    data={"rendering":rendering,"elevation":geom,"mechanism":mechanism,"profile":profile,"references":dsm_sources,
          "model_grid_pixel_m":p,"common_pixels_static_dynamic":int(both.sum()),
          "topography_split_slope_deg":35,"low_texture_threshold":low,
          "note":"Core heightmaps are filled nearest, but all metrics here exclude unoccupied cells. DEM is used to initialize both modes. ASP uses same T2 source imagery."}
    save_json(out/"stage2_metrics.json",data)
    np.savez_compressed(out/"figure_evidence.npz",reference=reference,asp=asp,static=pair["static"],
                        dynamic=pair["dynamic"],base=base,slope=slope,texture=texture)
    for ptag in ["rendering","elevation","mechanism","profile"]:
        print(ptag, data[ptag],flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("repo",type=Path)
    ap.add_argument("out",type=Path)
    arg=ap.parse_args()
    analyze(arg.repo,arg.out)
