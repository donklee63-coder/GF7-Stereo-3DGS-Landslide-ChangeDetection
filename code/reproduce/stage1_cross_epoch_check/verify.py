# Flags or no arguments run the portable audit. Explicit positional arguments keep the reconstruction interface.
if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) == 1 or sys.argv[1].startswith("-"):
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parents[2] / "verify_lightweight.py"), run_name="__main__")

import os
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from pyproj import Transformer

repo=Path(sys.argv[1])
dst=Path(os.environ.get("GF7_STAGE1A_OUT", Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import satellite_3dgs_reconstruct as core
from rpc_tools import EnuFrame, validate_fit

fundamental=json.loads((repo/"baselines/gf7-temporal-suite-full-v3-2026-11-26.json").read_text(encoding="utf-8"))
v3=Path(fundamental["output_root"])
expected={v["path"]:v["sha256"] for v in fundamental["output_tree"]["files"]}
actual={p.relative_to(v3).as_posix():p for p in v3.rglob("*") if p.is_file()}
assert set(expected)==set(actual)
for name,p in actual.items():
    with p.open("rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==expected[name],name
a=json.loads((v3/"shared_temporal/prepare/scene.json").read_text(encoding="utf-8"))["aoi"]
scene=json.loads((v3/"shared_temporal/prepare/scene.json").read_text(encoding="utf-8"))
dem=np.load(dst/"orthos.npz")["dem"]
j,i=np.mgrid[4:1000:10,4:1000:10]
i,j=i.ravel(),j.ravel()
lon,lat=Transformer.from_crs(32648,4326,always_xy=True).transform(a["bounds_utm"][0]+i+.5,a["bounds_utm"][3]-j-.5)
z=dem[j,i].astype("float64")
local=np.column_stack((i+.5-500,500-j-.5,z-a["height_origin_m"]))
enu=EnuFrame(a["center_lon"],a["center_lat"],a["height_origin_m"])
true_enu=np.array(enu.geodetic_to_enu(lon,lat,z)).T
detail={}
with np.load(v3/"shared_temporal/prepare/dataset.npz") as archive:
    for index,v in enumerate(scene["views"]):
        name=v["name"]
        assert np.array_equal(v["camera_params"],archive[f"params{index}"])
        model,_=core.load_rpc_model(core.ViewSpec(name,Path(v["image"]),Path(v["rpc"]["path"]),v["rpc"]["format"],1))
        row,col=model.forward(lon,lat,z)
        rpc=np.c_[col,row]
        results={}
        for label,pts in [("native_ENU",true_enu),("v3_local_UTM",local)]:
            uv,d=core.geo3d.project_numpy_points(pts,np.array(v["rpc_fit"]["params"]))
            mag=np.linalg.norm(uv-rpc,axis=1)
            results[label]=[float(n) for n in np.percentile(mag,[50,95])]
        log=v["rpc_fit"]["rpc_fit_validation"]
        same=validate_fit(v["rpc_fit"]["params"],model,enu,
                          v["rpc_fit"]["half_size_m"],*v["rpc_fit"]["z_range"],crop=(0,0,6000,6000))
        assert abs(same["p95_px"]-log["p95_px"])<1e-7
        results["offset_enu_fit_log_median_p95"]=[log["median_px"],log["p95_px"]]
        detail[name]=results
with np.load(dst/"z_holdout.npz") as a:
    vals=a["dz"][a["mask"]]
    print("z signed p95",np.percentile(vals,95))
with Image.open(dst/"stage1_cross_epoch_acceptance.png") as im:
    im.verify()
with Image.open(dst/"stage1_cross_epoch_acceptance.png") as im:
    print("image",im.size,im.info.get("dpi"))
    im.thumbnail((1450,1110),Image.Resampling.LANCZOS)
    im.save(dst/"acceptance_preview.png")
out={"checked_frozen_files":len(expected),"baseline_commit":fundamental["git_commit"],
     "same_parameters_in_dataset_and_scene":True,"sampled_dem_grid_points":len(z),
     "fit_logged_u_range_m":scene["aoi"]["z_sample_range_m"],"source_pixel_median_and_p95":detail}
print(json.dumps(out,indent=2))
(dst/"camera_verification.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
