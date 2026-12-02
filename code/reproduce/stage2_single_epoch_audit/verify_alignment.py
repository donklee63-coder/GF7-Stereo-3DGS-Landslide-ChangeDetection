# Flags or no arguments run the portable audit. Explicit positional arguments keep the reconstruction interface.
if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) == 1 or sys.argv[1].startswith("-"):
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parents[2] / "verify_lightweight.py"), run_name="__main__")

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from scipy.ndimage import map_coordinates

from aligned_bundle import read_json,save_json,sha

def verify(repo,out):
    stage1=repo/"outputs/stage1_alignment_repair_2026-11-29"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1_alignment_repair"))
    from geometry import Fixture
    from remeasure_xy import Localizer, xy_stats
    fx=Fixture(repo)
    source=read_json(stage1/"camera_bundle.json")
    new=read_json(out/"camera_bundle_aligned.json")
    stages=read_json(stage1/"xy_metrics.json")
    delta=np.array(new["alignment"]["fitted_t1_ground_translation_utm_ENU_m"])
    np.testing.assert_array_equal(new["local_utm_ellipsoid_origin_e_n_h"],source["local_utm_ellipsoid_origin_e_n_h"])
    np.testing.assert_array_equal(new["bounds_utm"],source["bounds_utm"])
    base=Localizer(fx,None,None)
    class Surface(Localizer):
        def __init__(self,lookup):
            self.__dict__.update(base.__dict__)
            self.lookup=np.array(lookup)
        def height(self,xy):
            return super().height(xy+self.lookup)
    stats={}
    rpcs=fx.models("affine")
    surfaces={}
    for name,p in new["views"].items():
        raw=np.array(source["views"][name]["pinhole_full_source_params"])
        repaired=np.array(p["pinhole_full_source_params"])
        lookup=np.array(p["ground_shift_to_source_utm_m"])
        np.testing.assert_array_equal(lookup[:2],p["terrain_lookup_shift_to_source_utm_m"])
        if name.startswith("T1"):
            np.testing.assert_array_equal(lookup,-delta)
        else:
            np.testing.assert_array_equal(raw,repaired)
            np.testing.assert_array_equal(lookup,0)
        xyz=fx.sample_xyz-lookup
        uv=fx.core.geo3d.project_numpy_points(xyz,repaired)[0]
        original=fx.core.geo3d.project_numpy_points(fx.sample_xyz,raw)[0]
        algebra=float(np.abs(uv-original).max())
        assert algebra<1e-6
        error=np.linalg.norm(uv-fx.rpc_uv(rpcs[name],xyz+lookup),axis=1)
        stats[name]={"pinhole_extrinsic_identity_max_axis_px":algebra,
                     "pinhole_vs_wrapped_rpc_p95_px":float(np.percentile(error,95))}
        surfaces[name]=Surface(lookup[:2])

    ortho_out=out/"aligned_orthos"
    ortho_out.mkdir(exist_ok=False)
    grid=fx.dem_grid()
    for name,p in new["views"].items():
        x=grid[...,0]+499.5
        y=499.5-grid[...,1]
        surface=surfaces[name]
        sh=surface.lookup
        z=map_coordinates(base.dem,[y+base.padding-sh[1],x+base.padding+sh[0]],
                          order=1,mode="constant",cval=np.nan)-fx.origin[2]
        xyz=np.stack([grid[...,0],grid[...,1],z],axis=-1).reshape(-1,3)
        uv=fx.core.geo3d.project_numpy_points(xyz,np.array(p["pinhole_full_source_params"]))[0].reshape(1000,1000,2)
        with rasterio.open(p["image"]) as src:
            img=src.read(1,masked=True).astype(np.float32).filled(np.nan)
        data=cv2.remap(img,uv[...,0].astype(np.float32),uv[...,1].astype(np.float32),cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT,borderValue=float("nan"))
        with rasterio.open(ortho_out/f"{name}.tif","w",driver="GTiff",height=1000,width=1000,count=1,
                           dtype="float32",crs=fx.crs,transform=fx.trans,nodata=np.nan,compress="deflate",tiled=True) as dst:
            dst.write(data,1)
        stats[name]["ortho_valid_fraction"]=float(np.isfinite(data).mean())

    points_path=stage1/"repaired_tiepoints.csv"
    with points_path.open(encoding="utf-8",newline="") as stream:
        points=list(csv.DictReader(stream))
    rows=[]
    ct_check={}
    for q in points:
        en=[]
        for t in [1,2]:
            name=f"T{t}_{q['view']}PAN"
            p=np.array(new["views"][name]["pinhole_full_source_params"])
            uv=np.array([float(q[f"source_col_{t}"]),float(q[f"source_row_{t}"])])
            old=np.array([float(q[f"utm_e_{t}"]),float(q[f"utm_n_{t}"])])-fx.origin[:2]
            surface=surfaces[name]
            xy,n,_=surface.solve(name,p,old-surface.lookup,uv)
            en.append(xy+fx.origin[:2])
        diff=en[1]-en[0]
        old_results=np.array([float(q["affine_common_registered_dE"]),float(q["affine_common_registered_dN"])])
        np.testing.assert_allclose(diff,old_results,atol=.001,rtol=0)
        rows.append(dict(view=q["view"],id=q["id"],split=q["split"],block=q["block"],
                         e1=en[0][0],n1=en[0][1],e2=en[1][0],n2=en[1][1],dE=diff[0],dN=diff[1]))
    for view in ("BWD","FWD"):
        held=[(v["dE"],v["dN"]) for v in rows if v["split"]=="holdout" and v["view"]==view]
        ct_check[view]=xy_stats(held)
        np.testing.assert_allclose(ct_check[view]["rmse"],stages["affine"][view]["after_common_shift"]["rmse"],atol=.001)
    with (out/"aligned_holdout_tiepoints.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report={"alignment_without_post_warp":ct_check,"images":stats,
            "stage1_fixed_points_path":str(points_path),"stage1_fixed_points_sha256":sha(points_path),
            "resolution_m":1,"image_raster_shift_applied":False,
            "terrain_condition":"T1 lookup uses the aligned horizontal transform's pull-back. T2 uses the reference DEM directly. This is a planimetric mapping, not a validated common 3D terrain."}
    save_json(out/"aligned_holdout_verification.json",report)
    print(report,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    verify(a.repo,a.out)
