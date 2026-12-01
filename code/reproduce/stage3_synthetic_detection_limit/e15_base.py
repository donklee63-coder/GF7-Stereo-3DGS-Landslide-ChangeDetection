import copy
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import satellite_3dgs_reconstruct as core
import satellite_3dgs_temporal as temporal
import satellite_candidate_search as search
import satellite_change_recovery as recovery
import satellite_height_sensitivity as sensitivity

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def build_base(repo,out,device,p):
    stage2=repo/"outputs/stage2_single_epoch_audit_2026-11-29"
    train=stage2/"reconstruction"
    files={
      "camera_bundle":stage2/"camera_bundle_aligned.json",
      "stage2_manifest":stage2/"experiment_manifest.json",
      "scene":train/"prepare/scene.json",
      "prepared_cache":train/"prepare/dataset.npz",
      "single_config":train/"run_config.json",
      "stage2_static_report":train/"static_report.json",
      "static_checkpoint":train/"static/checkpoints/static_final.npz",
      "static_export":train/"static/gaussians_static.npz",
      "observability":repo/"outputs/observability_gf7_v2_2026-11-26/masks/common_high_observability.tif",
      "stable":repo/"outputs/stable_prior_gf7_v1_2026-11-26/stable_prior.tif",
      "e14_config":repo/"examples/gf7_candidate_multilocation_v1.json",
    }
    st=read(files["stage2_static_report"])
    assert st["gaussian_count"]==p["geometry"]["gaussians"]==200000 and not st["densify_history"]
    aligned=read(files["camera_bundle"])
    scene=read(files["scene"])
    original=read(files["single_config"])
    manifest=read(files["stage2_manifest"])
    assert manifest["files"]["reconstruction/static_report.json"]==sha(files["stage2_static_report"])
    assert manifest["files"]["reconstruction/run_config.json"]==sha(files["single_config"])
    stage1=read(stage2/"stage1_planimetric_freeze_manifest.json")
    assert stage1["files"]["camera_bundle_aligned.json"]==sha(files["camera_bundle"])
    for view in scene["views"]:
        n=view["name"]
        assert n.startswith("T2_")
        assert view["rpc_fit"]["params"]==aligned["views"][n]["pinhole_full_source_params"]
        assert view["image_sha256"]==aligned["views"][n]["image_sha256"]
    assert scene["aoi"]["bounds_utm"]==aligned["bounds_utm"]
    assert scene["aoi"]["half_size_m"]==500.0 and original["outputs"]["heightmap_size"]==512
    root=out/"reference_base"
    root.mkdir(exist_ok=False)
    outcfg=copy.deepcopy(original)
    outcfg["output"]=str(root)
    outcfg["views"]=[{"name":v["name"],"image":v["image"],"rpc":v["rpc"]["path"],
                     "rpc_format":v["rpc"]["format"],"epoch":"T2","band":1} for v in scene["views"]]
    save(root/"run_config.json",outcfg)
    shutil.copyfile(files["scene"],root/"scene.json")
    shutil.copyfile(files["prepared_cache"],root/"dataset.npz")
    cache=np.load(root/"dataset.npz")
    ckpt=np.load(files["static_checkpoint"])
    export=np.load(files["static_export"])
    np.testing.assert_array_equal(ckpt["means"],export["means"])
    np.testing.assert_array_equal(ckpt["colors"],export["colors"])
    assert int(ckpt["iteration"])==1500
    def t(a):return torch.from_numpy(a.copy())
    means=t(ckpt["means"])
    colors=t(ckpt["colors"])
    dims=p["geometry"]["change_grid"]
    checkpoint={
      "means_base":means,"mean_delta":torch.zeros_like(means),
      "colors":colors,"log_scales":t(ckpt["log_scales"]),"raw_quats":t(ckpt["quats"]),
      "opacity_logits":t(ckpt["opacity_logits"]),"prior_strength":t(cache["prior_strength"]),
      "appearance_mode":"per_gaussian","epoch_colors":torch.stack([colors,colors]),
      "epoch_color_grids":None,"change_grid":torch.zeros((1,dims,dims)),
      "epoch_gain":torch.ones((2,3)),"epoch_bias":torch.zeros((2,3)),
      "camera_gain":torch.ones((2,3)),"camera_bias":torch.zeros((2,3)),"epochs":["T1","T2"],"base_epoch":"T1",
    }
    torch.save(checkpoint,root/"shared_final.pt")
    options={"run_config":"run_config.json","prepared_scene":"scene.json","prepared_dataset":"dataset.npz",
             "checkpoint":"shared_final.pt","observability_mask":str(files["observability"]),
             "patch":{"radius_m":p["geometry"]["radius_m"]}}
    save(root/"load_options.json",options)
    bundle=sensitivity.load_run(root,options,device)
    assert len(bundle.views)==2 and bundle.state.count==200000 and bundle.base_epoch=="T1"
    mask_evidence={}
    for i,view in enumerate(bundle.views):
        name=view.spec.name
        source_mask=np.array(Image.open(train/"static"/f"view{i}_mask.png"))>0
        rebuilt=bundle.masks[i].cpu().numpy()
        np.testing.assert_array_equal(rebuilt,source_mask)
        np.testing.assert_array_equal(cache[f"params{i}"],scene["views"][i]["camera_params"])
        mask_evidence[name]={"valid_pixels":int(rebuilt.sum()),"stage2_mask_equal":True,
                             "prepared_pinhole_equal":True,"training_shape":list(rebuilt.shape)}
    source_hashes={k:{"path":str(q),"sha256":sha(q)} for k,q in files.items()}
    save(root/"provenance.json",{"sources":source_hashes,"camera_check":mask_evidence,"size":512,
                              "gaussians":bundle.state.count,"base_epoch":"T1 virtual zero; no T1 pixels enter E15",
                              "static_means_sha256":array_hash(ckpt["means"]),"preserves_static_geometry":True})
    return bundle,files,mask_evidence

def unit_field(center,p,device):
    dim=p["geometry"]["change_grid"]
    rad=p["geometry"]["radius_m"]
    axis=torch.linspace(-500,500,dim,device=device)
    x=axis[None,:]
    y=-axis[:,None]
    return ((x-center[0]).square()+(y-center[1]).square()<=rad**2).float()

def sampled_field(unit,xy):
    return temporal._sample_change_field(unit,xy,500.0)

def build_field_library(bundle,files,p,out):
    device=bundle.device
    e14=read(files["e14_config"])
    centers=e14["truth_centers_local_m"]
    assert len(centers)==3 and e14["patch"]["radius_m"]==p["geometry"]["radius_m"]
    bounds=tuple(bundle.scene["aoi"]["bounds_utm"])
    g=p["geometry"]["output_grid"]
    crs=bundle.scene["aoi"]["utm_crs"]
    obs=search.load_binary_mask(files["observability"],bounds,crs,g)
    stable=search.load_binary_mask(files["stable"],bounds,crs,g)
    loc,pop=search.build_candidate_centers(obs,bounds,p["candidate"]["center_grid"],p["candidate"]["minimum_e14_clearance_m"])
    px=1000/g
    e,n=torch.meshgrid(torch.arange(g,device=device)*px+px/2-500,500-torch.arange(g,device=device)*px-px/2,indexing="xy")
    xy=torch.stack((e,n),dim=-1).reshape(-1,2)
    zero=torch.zeros((p["geometry"]["change_grid"],p["geometry"]["change_grid"]),device=device)
    limit=p["geometry"]["support_unit_field_threshold"]
    loc_map={}
    good=[]
    all_masks=[]
    def mask(field):
        return (sampled_field(field,xy).reshape(g,g)>=limit).cpu().numpy()
    xy_np=xy.cpu().numpy().reshape(g,g,2)
    for row in centers:
        ctr=row["center_local_m"]
        field=unit_field(ctr,p,device)
        mm=mask(field)
        check=search.world_disk_mask(ctr,40,bounds,g)
        field_iou=float((mm&check).sum()/(mm|check).sum())
        centroid=xy_np[mm].mean(axis=0)
        err=float(np.linalg.norm(centroid-ctr))
        assert err<3.0 and field_iou>.85
        mp=sampled_field(field,bundle.state.means())
        assert int((mp>=limit).sum().item())>=p["candidate"]["min_effective_40m_gaussians"]
        loc_map[row["id"]]={"center":ctr,"field":field,"mask":mm,
           "field_position_audit":{"effective_centroid_local_m":centroid.tolist(),"error_m":err,
             "analytic_disk_iou":field_iou,"effective_gaussian_count":int((mp>=limit).sum().item())}}
    immutable={k:array_hash(v["field"].cpu().numpy()) for k,v in loc_map.items()}
    for i,ctr in enumerate(loc):
        f=unit_field(ctr,p,device)
        low=sampled_field(f,bundle.state.means())
        n=int((low>=limit).sum().item())
        if n<p["candidate"]["min_effective_40m_gaussians"]:
            continue
        good.append({"center_id":i,"center":ctr,"field":f,"gaussians":n})
        all_masks.append(mask(f))
    assert immutable=={k:array_hash(v["field"].cpu().numpy()) for k,v in loc_map.items()}
    assert len(good)>0
    np.savez_compressed(out/"field_geometry_evidence.npz",observability=obs,stable=stable,
       candidate_centers=np.asarray([v["center"] for v in good]),candidate_masks=np.stack(all_masks),
       truth_ids=np.asarray(list(loc_map)),truth_masks=np.stack([v["mask"] for v in loc_map.values()]))
    return zero,loc_map,good,all_masks,obs,stable,pop

def cases(bundle,zero,locs,p,zero_imgs):
    def render(field,model=bundle):
        return torch.stack(recovery.render_synthetic_targets(model,field[None]))
    rng_a=np.random.default_rng(p["A"]["seed"])
    rng_b=np.random.default_rng(p["B"]["seed"])
    res=[{"case_id":"A_exact","group":"A","trial_type":"exact","location":None,"truth_m":0.,
          "target":zero_imgs.clone(),"detail":{}}]
    geom=bundle.state.means()
    size=zero_imgs.shape[-1]
    for site,loc in locs.items():
        w=sampled_field(loc["field"],geom)
        patches=[]
        for v in bundle.views:
            proj,_,_=temporal._render_epoch_view(bundle.state,geom,w[:,None].expand(-1,3).contiguous(),
                             v,size,size,torch.zeros(3,device=bundle.device))
            patches.append(proj.clamp(0,1))
        hit=torch.stack(patches)
        multi=p["A"]["additional_local_noise_sigma"]
        sigma=p["A"]["noise_sigma_outside"]+multi*hit
        for name,key in [("noise","noise_replicates_per_location"),("pose_noise","pose_noise_replicates_per_location")]:
            for k in range(p["A"][key]):
                drifts=np.zeros((2,2))
                if name=="pose_noise":
                    bound=p["A"]["pose_max_principal_point_shift_per_axis_training_px"]
                    drifts=rng_a.uniform(-bound,bound,(2,2))
                    vs=[]
                    for view,d in zip(bundle.views,drifts,strict=True):
                        intr=view.camera.intrinsic.clone()
                        intr[0,2]+=float(d[0])
                        intr[1,2]+=float(d[1])
                        vs.append(replace(view,camera=replace(view.camera,intrinsic=intr)))
                    before=render(zero,replace(bundle,views=vs))
                else:
                    before=zero_imgs
                seed=int(rng_a.integers(1,2**35))
                generator=torch.Generator(device=bundle.device).manual_seed(seed)
                noise=torch.randn((2,1,size,size),device=bundle.device,generator=generator)
                target=(before+sigma*noise).clamp(0,1)
                res.append({"case_id":f"A_{site}_{name}_{k+1}","group":"A","trial_type":name,"location":site,"truth_m":0.,
                            "target":target,"detail":{"noise_seed":seed,"principal_shift_xy_px":drifts.tolist()}})
        for level in p["B"]["levels"]:
            for scope in p["B"]["scopes"]:
                for sign in p["B"]["polarities"]:
                    multipliers=rng_b.uniform(*p["B"]["view_multiplier_uniform"],size=2)
                    factor=torch.tensor(multipliers,device=bundle.device,dtype=torch.float32).view(2,1,1,1)
                    radial=1.0 if scope=="global" else hit
                    radiometry=level["brightness"]+level["contrast"]*(zero_imgs-p["B"]["contrast_pivot"])
                    target=(zero_imgs+radial*sign*factor*radiometry).clamp(0,1)
                    res.append({"case_id":f"{level['tag']}_{site}_{scope}_{sign:+d}","group":"B","trial_type":scope,
                                "location":site,"truth_m":0.,"target":target,
                                "detail":{"level":level["tag"],"sign":sign,"view_multipliers":multipliers.tolist()}})
        for name in ["C","D"]:
            for h in p[name]["truth_m"]:
                target=render(loc["field"]*h)
                res.append({"case_id":f"{name}_{site}_{h:+g}m","group":name,"trial_type":"on_grid" if name=="C" else "off_grid",
                             "location":site,"truth_m":float(h),"target":target,"detail":{}})
    return res
