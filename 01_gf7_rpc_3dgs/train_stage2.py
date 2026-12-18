import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from aligned_bundle import import_core, read_json, save_json, sha

def train(repo,out):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the controlled run")
    core=import_core(repo)
    geo=core.geo3d
    bundle_file=out/"camera_bundle_aligned.json"
    bundle=read_json(bundle_file)
    src=repo/"outputs/stage1_alignment_repair_2026-11-29/reconstruction/independent_change/T2/run_config.json"
    config=read_json(src)
    config["pipeline"]="single"
    run=out/"reconstruction"
    run.mkdir(exist_ok=False)
    config["output"]=str(run)
    config["geometry"]["reference_dem"]=bundle["reference_dem"]
    config["training"]["modes"]=["static","dynamic"]
    config["training"]["checkpoint_iterations"]=[]
    config["stage2_audit"]={
        "camera_bundle":str(bundle_file),"camera_bundle_sha256":sha(bundle_file),"controlled_initialization":True,
        "dynamic_density_score":"mean gradient magnitude of image-space Gaussian centres under masked full training photometric loss, mean across views in which each Gaussian rendered",
        "dynamic_density_policy":"original project pruning, radii thresholds, clone/split budgets, weight attenuation and rescheduling",
        "experiment_id":"stage2-2026-11-29-01",
    }
    save_json(run/"run_config.json",config)
    names=["T2_FWDPAN","T2_BWDPAN"]
    specs=[]
    for name in names:
        v=bundle["views"][name]
        image,rpc=Path(v["image"]),Path(v["source_rpc"])
        assert sha(image)==v["image_sha256"] and sha(rpc)==v["rpc_sha256"]
        specs.append(core.ViewSpec(name,image,rpc,v["format"],1,"T2"))
    assert sha(Path(bundle["reference_dem"]))==bundle["reference_dem_sha256"]
    rpc_names={}
    load_base=core.load_rpc_model
    def load(spec):
        model,meta=load_base(spec)
        rpc_names[id(model)]=spec.name
        return model,meta
    def fixed_fit(model,*args,**kwargs):
        v=bundle["views"][rpc_names[id(model)]]
        quality=v["comparison_to_composed_rpc"]
        return {"params":v["pinhole_full_source_params"],"n_points":quality["count"],
                "p95_px":quality["p95_px"],"source":"stage1 aligned bundle"},None
    def verify_fit(params,model,*args,**kwargs):
        v=bundle["views"][rpc_names[id(model)]]
        assert params==v["pinhole_full_source_params"]
        return v["comparison_to_composed_rpc"]
    core.load_rpc_model=load
    core.fit_pinhole=fixed_fit
    core.validate_fit=verify_fit
    core.render_orbit=lambda *args,**kwargs: None
    core.write_gaussian_ply=lambda *args,**kwargs: None
    device=torch.device("cuda")
    prepared,pts,colors,prior,scene=core.prepare_scene(config,specs,device)
    bounds=tuple(scene["aoi"]["bounds_utm"])
    np.testing.assert_allclose(bounds,bundle["bounds_utm"],rtol=0,atol=1e-6)
    assert len(pts)==200000
    ref,*_=core.read_raster_grid(Path(bundle["reference_dem"]),bounds,bundle["crs"],512)

    # Only the isolated runner changes growth ranking. The ordinary training
    # losses, optimizer, clone/split policy, budgets and schedule are reused.
    gradient_log=[]
    def gradient_scores(state,cameras,targets,masks,width,height,background):
        score=torch.zeros(state.count,device=device)
        radius=torch.zeros_like(score)
        views=torch.zeros_like(score)
        for camera,target,mask in zip(cameras,targets,masks,strict=True):
            with torch.enable_grad():
                pred,alpha,meta=geo.render_view(state,camera,width,height,background)
                valid=mask[None].expand_as(pred)
                loss_weights=config["training"]["loss"]
                photo=(
                    loss_weights["l1"]*(pred-target)[valid].abs().mean()
                    +loss_weights["dssim"]*(1-core.ssim_map(pred,target)[:,mask].mean())
                    +loss_weights["coverage"]*(1-alpha[mask]).mean()
                )
                means2d=meta["means2d"]
                grad=torch.autograd.grad(photo,means2d)[0].detach()
            ids=meta["gaussian_ids"].detach().long()
            rad=meta["radii"].detach().reshape(-1,2).float().mean(dim=1)
            good=(rad>0)&torch.isfinite(grad).all(dim=1)
            ids=ids[good]
            score.index_add_(0,ids,torch.linalg.vector_norm(grad[good],dim=1))
            radius.index_add_(0,ids,rad[good])
            views.index_add_(0,ids,torch.ones_like(rad[good]))
        score/=views.clamp_min(1)
        radius/=views.clamp_min(1)
        x=score[score>0]
        assert len(x)>100
        p=torch.quantile(x,torch.tensor([.5,.95],device=device)).tolist()
        gradient_log.append({"positive_gaussians":len(x),"gradient_p50_p95":p})
        print(f"gradient densification candidates: {gradient_log[-1]}",flush=True)
        return score,radius

    mode="static"
    native_raster=geo.rasterize_heightmap
    def record_state(state,size,bounds):
        result=native_raster(state,size,bounds)
        np.savez_compressed(run/mode/"geometry_support.npz",occupied=result[1],weights=result[2],
                            prior_strength=state.prior_strength.detach().cpu().numpy().astype(np.float32),
                            final_local_delta=state.mean_delta.detach().cpu().numpy().astype(np.float32))
        return result
    geo.rasterize_heightmap=record_state
    reports={}
    for mode in config["training"]["modes"]:
        if mode=="dynamic":
            geo.per_gaussian_scores=gradient_scores
        reports[mode]=core.run_training_mode(
            mode,config,prepared,pts,colors,prior,float(bundle["local_utm_ellipsoid_origin_e_n_h"][2]),
            bounds,ref,scene,device)
    core.compare_modes(run,reports)
    save_json(run/"gradient_densification_log.json",gradient_log)
    print("stage2 static and gradient dynamic complete",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("repo",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    train(args.repo,args.out)
