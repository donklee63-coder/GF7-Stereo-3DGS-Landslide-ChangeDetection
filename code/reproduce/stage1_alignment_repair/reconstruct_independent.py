import argparse
from pathlib import Path

import torch

from geometry import Fixture, fit_models, read_json, save_json

def train(fx,out):
    val=read_json(out/"pinhole_validation.json")
    selected=val["candidates"]["affine"]
    if any(v["verification"]["p95_px"]>=1.0 for v in selected.values()):
        raise RuntimeError("pinhole gate failed")
    from satellite_3dgs_temporal import run_independent_change
    cfg=read_json(fx.base/"independent_change/T1/run_config.json")
    old_output=cfg["output"]
    train_root=out/"reconstruction"
    train_root.mkdir(exist_ok=False)
    cfg["pipeline"]="independent_change"
    cfg["output"]=str(train_root)
    cfg["geometry"]["reference_dem"]=str(fx.dem_path)
    cfg["training"]["checkpoint_iterations"]=[]
    save_json(train_root/"run_config.json",cfg)
    core=fx.core
    exact=fx.models("affine")
    specs=[]
    payload={}
    for name,v in fx.views.items():
        img=Path(v["image"])
        rpc=Path(v["rpc"]["path"])
        model=exact[name]
        spec=core.ViewSpec(name,img,rpc,v["rpc"]["format"],1,name[:2])
        specs.append(spec)
        payload[name]={
            "image":str(img),"image_sha256":v["image_sha256"],
            "source_rpc":str(rpc),"format":v["rpc"]["format"],"rpc_sha256":v["rpc"]["sha256"],
            "source_raster_shape":[6000,6000],
            "post_rpc_affine_6000px_col_row":selected[name].get("pixel_affine_6000px_xy"),
            "pinhole_full_source_params":selected[name]["params"],
            "pinhole_param_order":["fx","fy","cx","cy","rx","ry","rz","tx","ty","tz"],
            "comparison_to_composed_rpc":selected[name]["verification"]
        }
    save_json(out/"camera_bundle.json",{
        "height_datum":"WGS84 ellipsoid", "crs":fx.crs, "bounds_utm":fx.bounds.tolist(),
        "local_utm_ellipsoid_origin_e_n_h":fx.origin.tolist(),
        "reference_dem":str(fx.dem_path),"candidate":"historical DEM-anchored affine on T1 FWD",
        "T1_FWD_historical_candidate":str(fx.mech),
        "views":payload,
    })
    id_to_name={id(model):name for name,model in exact.items()}

    def load(spec):
        name=spec.name
        meta=fx.metadata[name].copy()
        meta["post_rpc_affine_6000px_col_row"]=payload[name]["post_rpc_affine_6000px_col_row"]
        return exact[name],meta

    def fit(model,*args,**kwargs):
        chosen=selected[id_to_name[id(model)]]
        return {"params":chosen["params"],**chosen["fit"]},None

    def verify(params,model,*args,**kwargs):
        chosen=selected[id_to_name[id(model)]]
        assert params==chosen["params"]
        return chosen["verification"]

    # This process only uses the validated pinholes; no repository module is edited.
    core.load_rpc_model=load
    core.fit_pinhole=fit
    core.validate_fit=verify
    core.render_orbit=lambda *args,**kwargs: None
    core.write_gaussian_ply=lambda *args,**kwargs: None
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for formal settings")
    report=run_independent_change(cfg,specs,torch.device("cuda"))
    save_json(out/"reconstruction_completed.json",report)
    print("independent v3 setting rerun complete",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    train(Fixture(a.repo),a.out)
