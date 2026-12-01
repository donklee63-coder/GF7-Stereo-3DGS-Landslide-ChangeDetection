import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

def main(repo:Path,out:Path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from e15_base import build_base,build_field_library,cases,read,save,sha,search,recovery
    p=read(out/"preregistered_protocol.json")
    device=torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("E15 needs the local CUDA runtime")
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.perf_counter()
    bundle,paths,mask=build_base(repo,out,device,p)
    with torch.no_grad():
        zero,locs,centers,footprints,obs,stable,pop=build_field_library(bundle,paths,p,out)
        print("Field-axis checks:",{k:v["field_position_audit"] for k,v in locs.items()},flush=True)
        zero_imgs=torch.stack(recovery.render_synthetic_targets(bundle,zero[None]))
        rs=cases(bundle,zero,locs,p,zero_imgs)
        assert len(rs)==91
        for trial in rs:
            if trial["case_id"] in ("A_exact","B3_L1_global_+1","B3_L1_local_+1","C_L1_+2m","C_L1_+10m","D_L1_+3.5m"):
                for view,target in zip(bundle.views,trial["target"],strict=True):
                    folder=out/"example_targets"
                    folder.mkdir(exist_ok=True)
                    recovery.save_rgb_tensor(folder/f"{trial['case_id']}_{view.spec.name}.png",target)
        results=evaluate(out,p,bundle,zero_imgs,rs,centers,search,recovery)
    summarize(out,p,rs,locs,centers,footprints,stable,results,save,sha,time.perf_counter()-start,pop,obs,mask)

def comparator():
    def gauss_blur(z):
        x=z.flatten(0,1)[:,None]
        x=F.conv2d(x,kernel_x,padding=(0,5))
        x=F.conv2d(x,kernel_y,padding=(5,0))
        return x.reshape(*z.shape)
    axis=torch.arange(-5,6,device="cuda",dtype=torch.float32)
    gauss=torch.exp(-(axis**2)/(2*1.5**2))
    gauss=gauss/gauss.sum()
    kernel_x=gauss[None,None,None,:]
    kernel_y=gauss[None,None,:,None]
    c1=.01**2
    c2=.03**2
    def moments(x):
        mu=gauss_blur(x)
        return mu,gauss_blur(x*x)-mu*mu
    def ssim(x,y,mx,vx,my,vy):
        cov=gauss_blur(x*y)-mx*my
        return (2*mx*my+c1)*(2*cov+c2)/((mx*mx+my*my+c1)*(vx+vy+c2))
    return moments,ssim

def evaluate(out,p,bundle,zero_imgs,rs,centers,search,recovery):
    moments,ssim=comparator()
    ref=[]
    zero_losses=[]
    chunk_size=16
    for j,mask in enumerate(bundle.masks):
        targets=torch.stack([t["target"][j] for t in rs])
        zm,zv=moments(zero_imgs[j:j+1])
        parts=[[],[],[],[]]
        losses=[]
        for ts in targets.split(chunk_size):
            m,v=moments(ts)
            l1=(zero_imgs[j:j+1]-ts).abs()
            ss=1-ssim(zero_imgs[j:j+1],ts,zm,zv,m,v)
            parts[0].append(m)
            parts[1].append(v)
            parts[2].append(l1)
            parts[3].append(ss)
            losses.append((l1[:,:,mask]+.18*ss[:,:,mask]).mean(dim=(1,2),dtype=torch.float64))
        ref.append((targets,*(torch.cat(items) for items in parts)))
        zero_losses.append(torch.cat(losses))
    zeros=torch.stack(zero_losses,dim=1)
    meta=[{"center_index":None,"amplitude_m":0.0,"center_local_m":None}]
    all_losses=[zeros.cpu().numpy()]
    checks=[]
    amp=[float(a) for a in p["candidate"]["amplitudes_m"] if a!=0]
    for ci,cen in enumerate(centers):
        for h in amp:
            f=cen["field"]*h
            ims=torch.stack(recovery.render_synthetic_targets(bundle,f[None]))
            per=[]
            for j,mask in enumerate(bundle.masks):
                pred=ims[j]
                changed=torch.any(pred!=zero_imgs[j],dim=0)
                where=torch.nonzero(changed)
                if len(where)==0:
                    per.append(zeros[:,j])
                    continue
                # The SSIM map can change 5 pixels outside an edited pixel.
                # The score window has another 5 pixels of context for convolution.
                lo,hi=where.min(0).values.cpu().tolist(),where.max(0).values.cpu().tolist()
                limits=pred.shape[-2:]
                outer=[(max(0,l-10),min(d,r+11)) for l,r,d in zip(lo,hi,limits,strict=True)]
                inner=[(max(0,l-5),min(d,r+6)) for l,r,d in zip(lo,hi,limits,strict=True)]
                oo=tuple(slice(a,b) for a,b in outer)
                ii=tuple(slice(a,b) for a,b in inner)
                rel=tuple(slice(a-c,b-c) for (a,b),(c,d) in zip(inner,outer,strict=True))
                pd=pred[None,:,oo[0],oo[1]].contiguous()
                pm,pv=moments(pd)
                m=mask[ii]
                if not bool(m.any()):
                    per.append(zeros[:,j])
                    continue
                ts,mu,var,l0,s0=ref[j]
                acc=[]
                for k in range(0,len(rs),chunk_size):
                    sl=slice(k,k+chunk_size)
                    dst=ts[sl,:,oo[0],oo[1]]
                    l1=(pd-dst).abs()
                    ns=1-ssim(pd,dst,pm,pv,mu[sl,:,oo[0],oo[1]],var[sl,:,oo[0],oo[1]])
                    dl=l1[:,:,rel[0],rel[1]]-l0[sl,:,ii[0],ii[1]]
                    ds=ns[:,:,rel[0],rel[1]]-s0[sl,:,ii[0],ii[1]]
                    acc.append((dl+.18*ds)[:,:,m].sum(dim=(1,2),dtype=torch.float64)/(3*mask.sum()))
                per.append(zeros[:,j]+torch.cat(acc))
            scores=torch.stack(per,dim=1)
            if ci in (0,len(centers)//2,len(centers)-1) and (h in (-2,10)):
                for idx in (0,16,35):
                    expected,_=search.score_change_field(bundle,f[None],list(rs[idx]["target"]))
                    got=float(scores[idx].mean())
                    delta=abs(float(expected)-got)
                    checks.append({"candidate_center":ci,"amplitude_m":h,"trial":rs[idx]["case_id"],
                                   "production_full_loss":float(expected),"sparse_loss":got,"absolute_difference":delta})
                    if delta>1.0e-7:
                        raise RuntimeError(f"Loss parity mismatch: {checks[-1]!r}")
            all_losses.append(scores.cpu().numpy())
            meta.append({"center_index":ci,"amplitude_m":h,"center_local_m":cen["center"],"gaussian_count":cen["gaussians"]})
        if (ci+1)%10==0 or ci==len(centers)-1:
            print(f"Scored {ci+1}/{len(centers)} centers x {len(amp)} amplitudes against {len(rs)} targets",flush=True)
    mat=np.stack(all_losses)
    assert np.isfinite(mat).all()
    assert np.max(np.abs(mat[0,0]))<1e-9
    np.savez_compressed(out/"score_matrix.npz",per_view_loss=mat,
        case_ids=np.array([t["case_id"] for t in rs]),candidate_offsets=np.array([k["amplitude_m"] for k in meta]),
        centers_index=np.array([-1 if k["center_index"] is None else k["center_index"] for k in meta]))
    return mat,meta,checks

def summarize(out,p,rs,locs,centers,footprints,stable,results,save,sha,elapsed,pop,obs,view_masks):
    matrix,meta,checks=results
    mean=matrix.mean(axis=-1)
    zero=mean[0]
    d=p["decision"]
    trial_rows=[]
    sfields={"e":1,"n":1}
    for j,case in enumerate(rs):
        known=case["truth_m"]
        which=int(mean[1:,j].argmin()+1)
        lbest=float(mean[which,j])
        l0=float(zero[j])
        gain=l0-lbest
        rgain=gain/max(l0,1e-12)
        best=meta[which]
        raw=best if gain>1e-9 else meta[0]
        accepted=gain>d["floor_absolute_gain"] and rgain>=d["floor_relative_gain"]
        picked=best if accepted else meta[0]
        site=case["location"]
        center_error=None
        iou=None
        sfrac=None
        geom_ok=None
        if known:
            if accepted:
                loc=locs[site]
                truth_mask=loc["mask"]
                mm=footprints[picked["center_index"]]
                ta=ndimage.distance_transform_edt(~truth_mask,sampling=1000/512)<=d["truth_buffer_m"]
                outside=mm&~ta
                sfrac=float((outside&stable).sum()/max(outside.sum(),1))
                center_error=float(np.linalg.norm(np.asarray(picked["center_local_m"])-loc["center"]))
                iou=float((mm & truth_mask).sum()/(mm | truth_mask).sum())
                geom_ok=(picked["amplitude_m"]*known>0 and center_error<=d["max_location_error_m"] and
                         iou>=d["min_iou"] and sfrac<=d["max_stable_outside_truth_fraction"])
            else:
                iou=0.
                geom_ok=False
        loc_dist=None
        if site and picked["center_local_m"] is not None:
            loc_dist=float(np.linalg.norm(np.asarray(picked["center_local_m"])-locs[site]["center"]))
        best_gains=(matrix[0,j]-matrix[which,j]).tolist()
        zerr=abs(picked["amplitude_m"]-known)
        entry={
            "case_id":case["case_id"],"group":case["group"],"trial_type":case["trial_type"],"location":site,
            "truth_m":known,"detail":case["detail"],"selected_m":picked["amplitude_m"],
            "selected_center_local_m":picked["center_local_m"],"raw_selected_m":raw["amplitude_m"],
            "raw_selected_center_local_m":raw["center_local_m"],"best_nonzero_m":best["amplitude_m"],
            "best_nonzero_center_local_m":best["center_local_m"],"reported_change":accepted,
            "sign_correct":(picked["amplitude_m"]*known>0) if known else None,
            "distance_from_test_site_m_if_detected":loc_dist,"center_error_m":center_error,"patch_iou":iou,
            "quantization_error_m":zerr if known else None,"signed_amplitude_error_m":picked["amplitude_m"]-known if known else None,
            "stable_outside_truth_fraction":sfrac,"localized_sign_gate":geom_ok,
            "registered_recovery_gate":bool(geom_ok and zerr<=d["on_grid_max_amplitude_error_m"]) if known else None,
            "false_positive":bool(accepted) if not known else None,
            "zero_loss":l0,"best_nonzero_loss":lbest,"absolute_gain_best_nonzero":gain,
            "relative_gain_best_nonzero":rgain,"selected_loss_improvement":gain if accepted else 0.,
            "fwd_gain_best_nonzero":best_gains[0],"bwd_gain_best_nonzero":best_gains[1],
            "both_views_improve":all(a>0 for a in best_gains),
        }
        if not known and picked["center_index"] is not None:
            mm=footprints[picked["center_index"]]
            entry["stable_fraction_of_false_patch"]=float((stable&mm).sum()/mm.sum())
        else:
            entry["stable_fraction_of_false_patch"]=None
        trial_rows.append(entry)

    assert trial_rows[0]["case_id"]=="A_exact" and not trial_rows[0]["reported_change"]
    def encode(q):
        return q if not isinstance(q,(dict,list)) else __import__("json").dumps(q,ensure_ascii=False)
    with (out/"all_trials.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(trial_rows[0]))
        w.writeheader()
        w.writerows([{k:encode(v) for k,v in t.items()} for t in trial_rows])
    all_cases=[{k:v for k,v in q.items() if k!="target"} for q in rs]
    save(out/"trial_controls.json",all_cases)
    save(out/"all_trials.json",trial_rows)
    save(out/"candidates.json",meta)
    audits={k:{"center":v["center"],**v["field_position_audit"]} for k,v in locs.items()}
    save(out/"execution_evidence.json",{"protocol_sha256":sha(out/"preregistered_protocol.json"),
         "candidate_count_including_single_zero":len(meta),
         "candidate_center_count":len(centers),"grid_capacity":pop,
         "observability_fraction":float(obs.mean()),"location_audits":audits,"field_grid_size":128,
         "view_mask_verification":view_masks,"production_scorer_parity":checks,
         "elapsed_s":elapsed,"case_count":len(trial_rows),"candidate_comparisons":int(mean.size)})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    main(args.repo,args.out)
