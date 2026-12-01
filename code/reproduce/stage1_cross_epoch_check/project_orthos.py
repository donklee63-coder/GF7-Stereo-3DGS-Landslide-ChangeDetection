import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def map_orthos(repo, dest):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import satellite_3dgs_reconstruct as core
    base = repo / "outputs/gf7_temporal_suite_full_v3_2026-11-26"
    prepared = base / "shared_temporal/prepare"
    scene = read_json(prepared / "scene.json")
    t1 = read_json(base / "independent_change/T1/prepare/scene.json")
    t2 = read_json(base / "independent_change/T2/prepare/scene.json")
    bounds = scene["aoi"]["bounds_utm"]
    crs = scene["aoi"]["utm_crs"]
    n = 1000
    tr = from_bounds(*bounds, n, n)
    e, north = np.meshgrid(bounds[0] + np.arange(n) + .5,
                           bounds[3] - np.arange(n) - .5)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(e,north)
    dem_path = Path(scene["geometry"]["reference_dem"]["path"])
    assert sha(dem_path) == scene["geometry"]["reference_dem"]["sha256"]
    dem = np.full((n,n),np.nan, dtype=np.float32)
    with rasterio.open(dem_path) as src:
        reproject(rasterio.band(src,1),dem,dst_transform=tr,dst_crs=crs,
                  dst_nodata=np.nan,resampling=Resampling.bilinear)
    assert np.isfinite(dem).all()
    pts = np.stack([e-e.mean(),north-north.mean(),
                    dem-scene["aoi"]["height_origin_m"]],axis=-1).reshape(-1,3)
    arrays = {"dem":dem}
    stats = {}
    for view, independent in zip(scene["views"], t1["views"]+t2["views"], strict=True):
        name = view["name"]
        assert name == independent["name"]
        assert view["camera_params"] == independent["camera_params"]
        assert view["rpc_fit"]["params"] == independent["rpc_fit"]["params"]
        img_path, rpc_path = Path(view["image"]), Path(view["rpc"]["path"])
        assert sha(img_path) == view["image_sha256"]
        assert sha(rpc_path) == view["rpc"]["sha256"]
        model, _ = core.load_rpc_model(core.ViewSpec(name,img_path,rpc_path,view["rpc"]["format"],1))
        row, col = model.forward(lon,lat,dem)
        uv, depth = core.geo3d.project_numpy_points(pts,np.asarray(view["rpc_fit"]["params"]))
        f = np.hypot(uv[:,0]-col.ravel(),uv[:,1]-row.ravel())
        with rasterio.open(img_path) as source:
            dn = source.read(1,masked=True).astype(np.float32).filled(np.nan)
        values = cv2.remap(dn, col.astype(np.float32), row.astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,borderValue=float("nan"))
        arrays[name] = values
        r0,c0,h,w = view["source_crop_row_col_height_width"]
        ph,pw = view["target_size_height_width"]
        tr_uv, tr_depth = core.geo3d.project_numpy_points(pts,np.asarray(view["camera_params"]))
        tr_x = (tr_uv[:,0].reshape(n,n)*w/pw+c0).astype(np.float32)
        tr_y = (tr_uv[:,1].reshape(n,n)*h/ph+r0).astype(np.float32)
        arrays[name+"_pinhole"] = cv2.remap(dn,tr_x,tr_y,cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,borderValue=float("nan"))
        arrays[name+"_crop_mask"] = ((tr_uv[:,0]>=0)&(tr_uv[:,0]<pw)&
                    (tr_uv[:,1]>=0)&(tr_uv[:,1]<ph)&(tr_depth>0)).reshape(n,n)
        assert np.max(np.abs(tr_x-uv[:,0].reshape(n,n)))<0.002
        assert np.max(np.abs(tr_y-uv[:,1].reshape(n,n)))<0.002
        stats[name] = {
            "image": str(img_path), "rpc": str(rpc_path), "same_pinhole_in_both_pipelines": True,
            "source_pixel_model_approx_p50": float(np.median(f)),
            "source_pixel_model_approx_p95": float(np.percentile(f,95)), "source_pixel_model_approx_max": float(np.max(f)),
            "rpc_fit_log_validation": view["rpc_fit"]["rpc_fit_validation"],
            "ortho_finite_fraction": float(np.isfinite(values).mean()),
            "dn_percentiles": np.nanpercentile(values,[1,5,10,25,50,75,90,95,99]).tolist(),
        }
    np.savez_compressed(dest / "orthos.npz",**arrays)
    (dest/"camera_ortho.json").write_text(json.dumps({"bounds":bounds,"crs":crs,"resolution_m":1,
        "dem":str(dem_path),"views":stats},ensure_ascii=False,indent=2),encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2,2,figsize=(13,13),layout="constrained")
    for ax,(name,v) in zip(axs.flat, [(k,v) for k,v in arrays.items() if k.endswith('_pinhole')]):
        lo,hi=np.nanpercentile(v,[2,98])
        ax.imshow(v,cmap="gray",vmin=lo,vmax=hi)
        ax.set_xticks(np.arange(0,1001,100))
        ax.set_yticks(np.arange(0,1001,100))
        ax.grid(color="#feaf36", alpha=.4)
        ax.set_title(name)
    fig.savefig(dest/"orthos_inspect.png",dpi=130)
    plt.close(fig)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    map_orthos(a.repo,a.dest)
