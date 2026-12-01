import json,sys
from pathlib import Path
import numpy as np,torch
from PIL import Image
repo=Path(sys.argv[1]);out=Path(sys.argv[2]);sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import satellite_3dgs_reconstruct as core
def read(x):return json.loads(x.read_text(encoding="utf-8-sig"))
def save(x,v):x.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding="utf-8")
def main():
 stage2=repo/"outputs/stage2_single_epoch_audit_2026-11-29"
 b=read(out/"camera_bundle_4b.json")
 cfg=read(stage2/"reconstruction/run_config.json")
 cfg["aoi"].update(center_lon=b["center_lon_lat"][0],center_lat=b["center_lon_lat"][1],
     height_origin_m=b["local_utm_ellipsoid_origin_e_n_h"][2])
 cfg["training"]["modes"]=["static"]
 cfg["geometry"]["reference_dem"]=b["reference_dem"]
 root=out/"reconstruction";root.mkdir(exist_ok=False)
 cfg["output"]=str(root)
 names=["T2_FWDPAN","T2_BWDPAN"]
 cfg["views"]=[dict(name=n,epoch="T2",image=b["views"][n]["image"],rpc=b["views"][n]["source_rpc"],
                    rpc_format=b["views"][n]["format"],band=1) for n in names]
 save(root/"run_config.json",cfg)
 specs=[core.ViewSpec(v["name"],Path(v["image"]),Path(v["rpc"]),v["rpc_format"],1,"T2") for v in cfg["views"]]
 lut={}; native=core.load_rpc_model
 def load(s):
    m,info=native(s);lut[id(m)]=s.name;return m,info
 def fit(m,*a,**k):
    v=b["views"][lut[id(m)]];return dict(params=v["pinhole_full_source_params"]),None
 def ver(params,m,*a,**k):return b["views"][lut[id(m)]]["comparison_to_composed_rpc"]
 core.load_rpc_model=load;core.fit_pinhole=fit;core.validate_fit=ver
 core.render_orbit=lambda *a,**k:None
 core.write_gaussian_ply=lambda *a,**k:None
 dev=torch.device("cuda");assert torch.cuda.is_available()
 views,pts,col,prior,scene=core.prepare_scene(cfg,specs,dev)
 bounds=tuple(scene["aoi"]["bounds_utm"])
 np.testing.assert_allclose(bounds,b["bounds_utm"],atol=1e-6,rtol=0)
 assert len(pts)==200000
 ref,*_=core.read_raster_grid(Path(b["reference_dem"]),bounds,b["crs"],512)
 report=core.run_training_mode("static",cfg,views,pts,col,prior,cfg["aoi"]["height_origin_m"],bounds,ref,scene,dev)
 assert report["gaussian_count"]==200000 and not report["densify_history"]
 # Adapter stays in the newly trained run.
 ck=np.load(root/"static/checkpoints/static_final.npz")
 tt=lambda array:torch.from_numpy(array.copy())
 mean=tt(ck["means"]);cl=tt(ck["colors"])
 cp={"means_base":mean,"mean_delta":torch.zeros_like(mean),"colors":cl,"log_scales":tt(ck["log_scales"]),
  "raw_quats":tt(ck["quats"]),"opacity_logits":tt(ck["opacity_logits"]),"prior_strength":tt(prior),
  "appearance_mode":"per_gaussian","epoch_colors":torch.stack([cl,cl]),"epoch_color_grids":None,
  "change_grid":torch.zeros((1,128,128)),"epoch_gain":torch.ones((2,3)),"epoch_bias":torch.zeros((2,3)),
  "camera_gain":torch.ones((2,3)),"camera_bias":torch.zeros((2,3)),"epochs":["T1","T2"],"base_epoch":"T1"}
 torch.save(cp,root/"shared_final.pt")
 print("Migrated Static training complete",flush=True)
if __name__=="__main__":main()

