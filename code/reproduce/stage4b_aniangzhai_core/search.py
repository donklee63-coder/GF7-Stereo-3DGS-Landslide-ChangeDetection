import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
import rasterio
from rasterio.windows import Window
from rasterio.transform import from_bounds
from scipy import ndimage

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def save(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def writecsv(path,v):
    if not v:return
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(v[0]))
        w.writeheader()
        w.writerows([{k:json.dumps(y,ensure_ascii=False) if isinstance(y,(list,dict)) else y for k,y in a.items()} for a in v])

def run(repo,out):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import satellite_candidate_search as search
    import satellite_3dgs_reconstruct as core
    import satellite_height_sensitivity as sens
    import satellite_3dgs_temporal as temp
    p=read(out/"preregistered_protocol.json")
    d=out/"real_calibration_threshold.json"
    if d.exists():raise FileExistsError(d)
    s2=repo/"outputs/stage2_single_epoch_audit_2026-11-29"
    bpath=out/"camera_bundle_4b.json"
    b=read(bpath)
    frozen=read(s2/"stage1_planimetric_freeze_manifest.json")["files"]
    assert sha(s2/"camera_bundle_aligned.json")==frozen["camera_bundle_aligned.json"]==b["migrated_from_sha256"]
    rbase=out/"reconstruction"
    device=torch.device("cuda")
    if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    options={"run_config":"run_config.json","prepared_scene":"prepare/scene.json",
        "prepared_dataset":"prepare/dataset.npz","checkpoint":"shared_final.pt",
        "observability_mask":str(out/"migrated_observability_mask.tif"), "patch":{"radius_m":p["candidate"]["radius_m"]}}
    bundle=sens.load_run(rbase,options,device)
    np.testing.assert_allclose(bundle.scene["aoi"]["bounds_utm"],b["bounds_utm"],atol=1e-6,rtol=0)
    assert bundle.state.count==200000
    s=bundle.state
    ground=np.load(out/"prepared_ground.npz")
    clear=ground["clear"]
    ex,nor=[ground[k] for k in ["e","n"]]
    occup=ground["known"]&clear&(ground["slope"]<=p["control"]["slope_max_deg"])
    fits=ground["stable_fit_points"]&clear&~ground["known"]&~ground["suspected"]&~ground["visual_risk"]
    assert fits.sum()>=500
    cols=np.floor((ex+500)/100).astype(int)
    rows=np.floor((500-nor)/100).astype(int)
    block=rows*10+cols
    bx=s.means().detach().cpu().numpy()
    px=1000/512
    def project_ground(a,step,order=0):
        x=(bx[:,0]+500)/step-.5
        y=(500-bx[:,1])/step-.5
        return ndimage.map_coordinates(a,[y,x],order=order,mode="constant",cval=0.)
    clear_g=torch.as_tensor(project_ground(clear.astype("float32"),px),device=device)
    black=torch.zeros(3,device=device)
    bg=torch.tensor(bundle.config["outputs"]["background"],device=device)
    looks=["FWD","BWD"]
    color=[]
    stats={}
    qlevels=np.linspace(2,98,27)
    for idx,look in enumerate(looks):
        a1,a2=[ground[f"T{epo}_{look}PAN"] for epo in (1,2)]
        q1=np.percentile(a1[fits],qlevels)
        q2=np.percentile(a2[fits],qlevels)
        step_view=bundle.scene["views"][idx]
        assert step_view["name"]==f"T2_{look}PAN"
        crop=step_view["source_crop_row_col_height_width"]
        with rasterio.open(step_view["image"]) as src:
            rr,cc,h,w=crop
            raw=src.read(1,window=Window(cc,rr,w,h),masked=True)
        lo,hi=np.percentile(raw.compressed(),[2,98])
        with rasterio.open(out/f"aligned_orthos/T1_{look}PAN.tif") as src:
            src_img=src.read(1,masked=True).filled(np.nan)
        dn=project_ground(src_img,1.,order=1)
        # Extrapolate the end segments monotonically so brighter unsampled features
        # preserve ordering outside the development-point percentile range.
        unique,first=np.unique(q1,return_index=True)
        yy=q2[first]
        corr=np.interp(dn,unique,yy)
        below=dn<unique[0]; above=dn>unique[-1]
        corr[below]=yy[0]+(dn[below]-unique[0])*(yy[1]-yy[0])/(unique[1]-unique[0])
        corr[above]=yy[-1]+(dn[above]-unique[-1])*(yy[-1]-yy[-2])/(unique[-1]-unique[-2])
        normalized=np.clip((corr-lo)/(hi-lo),0,1)
        fallback=~np.isfinite(normalized)|(dn<=0)
        normalized[fallback]=s.colors[:,0].detach().cpu().numpy()[fallback]
        rgb=torch.as_tensor(normalized.astype("float32"),device=device)[:,None].expand(-1,3).contiguous()
        color.append(rgb)
        stats[look]={"fit_count":int(fits.sum()),"T1_DN_knots":q1.tolist(),"T2_DN_knots":q2.tolist(),
          "T2_training_DN_scale":[float(lo),float(hi)],"out_of_ortho_fallback_gaussians":int(fallback.sum()),
          "fit_ground_disjoint_from_stable_calibration":bool(not (fits&occup).any())}
    save(out/"radiometry.json",stats)
    save(out/"input_provenance.json",{"camera_bundle":{"path":str(bpath),"sha256":sha(bpath)},
         "T1_aligned_ortho_hashes":{look:sha(out/f"aligned_orthos/T1_{look}PAN.tif") for look in looks},
         "T2_targets":"new Static preparation of the real T2 source views, from migrated v3 corrected pinholes",
         "fixed_geometry":{"gaussians":s.count,"sha256":sha(rbase/"shared_final.pt")},"reference_height_datum":b["height_datum"],
         "ground_transforms_note":"T1 uses the archived planimetric orthos and their shifted surface lookup. Height hypotheses affect T2 only."})
    def img(xyz,rgb,j,background):
        v=bundle.views[j]
        height,width=v.target.shape[:2]
        return temp._render_epoch_view(s,xyz,rgb,v,width,height,background)
    def potential(center):
        ax=torch.linspace(-500,500,128,device=device)
        u=((ax[None,:]-center[0])**2+(-ax[:,None]-center[1])**2<=1600).float()
        return temp._sample_change_field(u,s.means(),500)
    def loss(pred,j):
        t=bundle.targets[j]
        return torch.abs(pred-t).mean(0) + .18*(1-core.ssim_map(pred,t)).mean(0)
    maxs=p["candidate"]
    loc,_=search.build_candidate_centers(clear,tuple(b["bounds_utm"]),maxs["center_grid"],maxs["min_clearance_m"])
    points=[]
    for i,center in enumerate(loc):
        footprint=(ex-center[0])**2+(nor-center[1])**2<=1600
        ids=block[footprint&occup]
        ids,count=np.unique(ids,return_counts=True)
        largest=int(ids[count.argmax()]) if len(ids) else -1
        share=int(count.max()) if len(ids) else 0
        points.append((i,center,int((footprint&clear).sum()),largest if share>=40 else -1,share))
    print("Candidate centres before image visibility",len(points),"candidate stable block IDs",sorted({q[3] for q in points if q[3]>=0}),flush=True)

    def ras(path,data):
        h,w=data.shape
        with rasterio.open(path,"w",driver="GTiff",width=w,height=h,count=1,crs=b["crs"],dtype="float32",
                           transform=from_bounds(*b["bounds_utm"],w,h),nodata=np.nan,compress="deflate") as f:
            f.write(data.astype("float32"),1)
    with torch.no_grad():
        means=s.means()
        zero=[img(means,c,j,bg)[0] for j,c in enumerate(color)]
        ref_loss=[loss(Z,j) for j,Z in enumerate(zero)]
        vis=[]
        for j in range(2):
            tmp,alpha,_=img(means,clear_g[:,None].expand(-1,3).contiguous(),j,black)
            vis.append(bundle.masks[j]&(alpha>=.60)&(tmp[0]/alpha.clamp_min(.001)>=.8))
        print("Zero rendering valid pixels", [int(t.sum()) for t in vis],flush=True)
        np.savez_compressed(out/"real_renderer_evidence.npz",T1_transfer_FWD=zero[0].cpu().numpy(),T1_transfer_BWD=zero[1].cpu().numpy(),
                             T2_FWD=bundle.targets[0].cpu().numpy(),T2_BWD=bundle.targets[1].cpu().numpy(),
                             FWD_score_mask=vis[0].cpu().numpy(),BWD_score_mask=vis[1].cpu().numpy())
        view_quality=[]
        for j in range(2):
            view_quality.append({"view":looks[j],"score_pixels":int(vis[j].sum()),
                                 "zero_mask_loss":float(ref_loss[j][vis[j]].mean())})
        save(out/"score_support.json",{"views":view_quality,"ground_clear_pixels":int(clear.sum()),"stable_ground_pixels":int(occup.sum())})

        support_ledger=[]
        def evaluate(item,control=False):
            i,center,gsize,cb,ns=item
            w=potential(center)
            ng=int((w>=.5).sum())
            if ng<maxs["min_gaussians"]:
                if control:
                    support_ledger.append(dict(center=i,block=cb,FWD_pixels=None,BWD_pixels=None,eligible=False,reason="gaussians"))
                return None
            if control:
                stable_g=torch.as_tensor(project_ground((occup&(block==cb)).astype("float32"),px),device=device)
            else:
                stable_g=clear_g
            # For each centre, keep the support fixed across all seven hypotheses.
            valid=[]
            for j in range(2):
                a,_,_=img(means,(w*stable_g)[:,None].expand(-1,3).contiguous(),j,black)
                valid.append(vis[j]&(a[0]>=.15))
            num=[int(m.sum()) for m in valid]
            minimum=(p["control"]["min_valid_image_control_pixels_per_view"] if control else maxs["min_valid_image_pixels_per_view"])
            if control:
                support_ledger.append(dict(center=i,block=cb,FWD_pixels=num[0],BWD_pixels=num[1],
                    eligible=min(num)>=minimum,reason="" if min(num)>=minimum else "fewer_than_100_pixels_in_one_or_both_views"))
            if min(num)<minimum:return None
            base=[float(f[m].mean()) for f,m in zip(ref_loss,valid)]
            def row(h,vals):
                gain=[z-y for z,y in zip(base,vals)]
                relative=[z/max(y,1e-8) for z,y in zip(gain,base)]
                return {"center_id":i,"east_local_m":center[0],"north_local_m":center[1],"control_block":cb if control else None,
                  "ground_pixels":gsize,"stable_ground_pixels_same_block":ns if control else 0,
                  "gaussians":ng,"FWD_pixels":num[0],"BWD_pixels":num[1],"height_m":h,
                  "FWD_zero_loss":base[0],"BWD_zero_loss":base[1],"FWD_loss":vals[0],"BWD_loss":vals[1],
                  "FWD_gain":gain[0],"BWD_gain":gain[1],"FWD_relative_gain":relative[0],"BWD_relative_gain":relative[1],
                  "min_relative_gain":min(relative),"mean_relative_gain":float(np.mean(relative))}
            ans=[row(0,base)]
            for h in maxs["offsets"]:
                if not h:continue
                moved=means.clone()
                moved[:,2]+=w*h
                vals=[float(loss(img(moved,c,j,bg)[0],j)[valid[j]].mean()) for j,c in enumerate(color)]
                ans.append(row(h,vals))
            return ans

        controls=[]
        for point in points:
            if point[3]<0:continue
            result=evaluate(point,True)
            if result is not None:controls.extend(result)
        groups=sorted({v["control_block"] for v in controls})
        calib=set(groups[::2]); held=set(groups[1::2])
        peaks={}
        for k in groups:
            rr=[v for v in controls if v["control_block"]==k and v["height_m"]!=0]
            peaks[k]=max(rr,key=lambda x:x["min_relative_gain"])
        calibration_estimate=max([0.]+[peaks[k]["min_relative_gain"] for k in calib]) if calib else None
        threshold=calibration_estimate if held else None
        block_table=[dict(**r,role="calibration" if k in calib else "heldout_check",
                          reported=threshold is not None and bool(r["min_relative_gain"]>threshold)) for k,r in peaks.items()]
        writecsv(out/"control_support_ledger.csv",support_ledger)
        writecsv(out/"control_scores.csv",controls)
        writecsv(out/"control_block_maxima.csv",block_table)
        save(d,{"relative_threshold":threshold,"provisional_calibration_estimate":calibration_estimate,
                "eligible_control_centers":sum(q["eligible"] for q in support_ledger),
                "excluded_control_centers":sum(not q["eligible"] for q in support_ledger),
                "source_view_pixel_floor":p["control"]["min_valid_image_control_pixels_per_view"],
                "calibration_block_ids":sorted(calib),
                "heldout_block_ids":sorted(held),"heldout_blocks_with_false_alert":None if threshold is None else sum(peaks[k]["min_relative_gain"]>threshold for k in held),
                "control_centers":len({v["center_id"] for v in controls}),"protocol_sha256":sha(out/"preregistered_protocol.json"),
                "frozen_before_full_area_search":True})
        print("Real calibration frozen",threshold,sorted(calib),"heldout",sorted(held),flush=True)
        rows=[]
        for j,p0 in enumerate(points):
            if j%250==0:print("Full-area search",j,"/",len(points),flush=True)
            ans=evaluate(p0)
            if ans is not None:rows.extend(ans)
        assert rows
    per=[]
    by_id={}
    for row_item in rows:
        if row_item["height_m"]!=0:by_id.setdefault(row_item["center_id"],[]).append(row_item)
    near=ndimage.distance_transform_edt(~occup,sampling=px)
    for i,center,gsize,cb,ns in points:
        rr=by_id.get(i,[])
        if not rr:continue
        mean_best=max(rr,key=lambda a:a["mean_relative_gain"])
        winner=max(rr,key=lambda a:a["min_relative_gain"])
        col=np.clip(int((center[0]+500)/px),0,511); row=np.clip(int((500-center[1])/px),0,511)
        passed=threshold is not None and winner["min_relative_gain"]>threshold
        per.append(dict(**winner,passes_two_view_threshold=bool(passed),within_control_buffer=bool(near[row,col]<=40),
                        mean_best_height_m=mean_best["height_m"],mean_best_score=mean_best["mean_relative_gain"],
                        mean_best_is_single_view=bool(mean_best["mean_relative_gain"]>0 and mean_best["min_relative_gain"]<=0),
                        inside_weak_suspected=bool(ground["suspected"][row,col])))
    writecsv(out/"all_candidate_scores.csv",rows)
    writecsv(out/"candidate_centers.csv",per)
    save(out/"search_results.json",{"candidate_centers_before_image_gate":len(points),"total_center_scored":len(per),
         "nonzero_candidates_scored":sum(r["height_m"]!=0 for r in rows),"zero_comparisons":len(per),
         "two_views_positive":sum(r["min_relative_gain"]>0 for r in per),
         "no_single_view_threshold_leak":all(r["FWD_gain"]>0 and r["BWD_gain"]>0 for r in per if r["passes_two_view_threshold"]),
         "two_view_threshold_pass":sum(r["passes_two_view_threshold"] for r in per),
         "passes_outside_control_buffer":sum(r["passes_two_view_threshold"] and not r["within_control_buffer"] for r in per),
         "mean_best_single_view":sum(r["mean_best_is_single_view"] for r in per),"centers":per,
         "control_block_maxima":block_table})
    hm=np.full((61,61),np.nan)
    for r in per:
        col=int(round((r["east_local_m"]+500)*61/1000-.5))
        rr=int(round((500-r["north_local_m"])*61/1000-.5))
        hm[rr,col]=100*r["min_relative_gain"]
    ras(out/"candidate_score_grid.tif",hm)
    ras(out/"clean_common_observability.tif",clear)
    ras(out/"stable_control_ground.tif",occup)
    print("Area search",len(per),"both positive",sum(r["min_relative_gain"]>0 for r in per),
          "passes",sum(r["passes_two_view_threshold"] for r in per),flush=True)

if __name__=="__main__":
    pa=argparse.ArgumentParser()
    pa.add_argument("repo",type=Path)
    pa.add_argument("out",type=Path)
    a=pa.parse_args()
    run(a.repo,a.out)

