"""Four-image bundle with T2 stereo defining the relative datum. Independent track checks."""
from camera8 import *
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial import Delaunay
def tri(sc,start,obs,indices,mode):
    xyz=start.copy()
    for _ in range(12):
        r=[];J=[]
        for j in indices:
            uv,der=derivative(sc,j,xyz,mode);r.append(uv-obs[:,j]);J.append(der)
        jj=np.concatenate(J,axis=1);vv=np.concatenate(r,axis=1)
        normal=np.einsum("nki,nkj->nij",jj,jj)+np.eye(3)*1e-7
        rhs=np.einsum("nki,nk->ni",jj,vv)
        step=np.linalg.solve(normal,rhs[...,None])[...,0];xyz-=np.clip(step,-100,100)
        if np.nanmax(abs(step))<.001:break
    deltas=np.stack([sc.uv(j,*xyz.T,mode)-obs[:,j] for j in indices],axis=1)
    return xyz,np.sqrt(np.mean(np.sum(deltas*deltas,axis=2),axis=1))
def fit(sc,start,obs):
    n=len(start);pos=np.concatenate((np.zeros(12),start.flatten()))
    base_pub=np.stack([sc.uv(j,*start.T) for j in range(2)],axis=1)
    for j in (0,1):
        error=obs[:,j]-base_pub[:,j];design=np.c_[np.ones(n),(base_pub[:,j]-3000)/1500]
        pos[6*j:6*j+6]=np.linalg.lstsq(design,error,rcond=None)[0].T.ravel()
    sig=np.tile([120,16,16],4)
    def evaluate(x,jac=False):
        xyz=x[12:].reshape(n,3);coef=x[:12].reshape(2,2,3);sc.coeff=coef
        blocks=[];rr=[];cc=[];data=[]
        def append(ri,ci,value):
            ri,ci,v=np.broadcast_arrays(ri,ci,value);rr.extend(ri.ravel());cc.extend(ci.ravel());data.extend(v.ravel())
        tracks=np.arange(n)
        for j in range(4):
            if jac:
                uv,jj=derivative(sc,j,xyz,"adjusted")
                for a in range(2):
                    for b in range(3):append(tracks*8+2*j+a,12+3*tracks+b,jj[:,a,b])
                    if j<2:
                        src=sc.uv(j,*xyz.T);basis=np.column_stack((np.ones(n),(src-3000)/1500))
                        for b in range(3):append(tracks*8+2*j+a,6*j+3*a+b,basis[:,b])
            else:blocks.append(sc.uv(j,*xyz.T,"adjusted")-obs[:,j])
        h=sc.terrain(xyz[:,0],xyz[:,1])
        if jac:
            for b in (0,1):
                xp=xyz.copy();xm=xyz.copy();xp[:,b]+=.5;xm[:,b]-=.5
                diff=sc.terrain(xp[:,0],xp[:,1])-sc.terrain(xm[:,0],xm[:,1]);append(8*n+tracks,12+3*tracks+b,-diff/20.)
            append(8*n+tracks,12+3*tracks+2,1/20.);append(9*n+np.arange(12),np.arange(12),1/sig)
            return coo_matrix((data,(rr,cc)),shape=(9*n+12,3*n+12)).tocsr()
        return np.r_[np.stack(blocks,axis=1).ravel(),(xyz[:,2]-h)/20.,x[:12]/sig]
    opt=least_squares(evaluate,pos,jac=lambda x:evaluate(x,True),loss="soft_l1",f_scale=1.5,method="trf",x_scale="jac",max_nfev=130,ftol=1e-7,gtol=1e-7,xtol=1e-9)
    sc.coeff=opt.x[:12].reshape(2,2,3)
    return dict(success=bool(opt.success),nfev=opt.nfev,cost=float(opt.cost),optimality=float(opt.optimality),message=opt.message,coeff=sc.coeff.tolist())
def rms(a):return float(np.sqrt(np.mean(np.square(a))))
def main():
    protocol();sc=Scene();sc.rpc_test();rr=rows(ROOT/"collar_tracks.csv")
    obs=np.array([[[float(q[k+"_col"]),float(q[k+"_row"])] for k in KEYS] for q in rr])
    x0=np.array([[float(q[k]) for k in ("e","n","seed_height")] for q in rr])
    x2,err2=tri(sc,x0,obs,(2,3),"base")
    good=(err2<=3)&(np.abs(x2[:,2]-sc.terrain(*x2[:,:2].T))<=180)&np.isfinite(x2).all(1)
    roles=np.array([q["role"] for q in rr]);blocks=np.array([int(q["block"]) for q in rr]);train=good&(roles=="fit")
    assert train.sum()>=5 and len(np.unique(blocks[train]))>=3,"Too few independent calibration tracks"
    opt=fit(sc,x2[train],obs[train]);rec=[];stats=[]
    for mode in ("base","legacy","seed","adjusted"):
        ii=np.flatnonzero(good);xx=x2[ii];oo=obs[ii]
        x1,err1=tri(sc,xx,oo,(0,1),mode)
        plane=[];sig=[];total=[]
        for j in (0,1):
            uv=sc.uv(j,*xx.T,mode);ey=sc.uv(j,xx[:,0],xx[:,1],xx[:,2]+5,mode)-uv
            size=np.linalg.norm(ey,axis=1);offset=uv-oo[:,j];plane.append((offset*ey).sum(1)/size);sig.append(size);total.append(np.linalg.norm(offset,axis=1))
        for k,i in enumerate(ii):
            de,dn,dz=x1[k]-xx[k];row=dict(id=int(rr[i]["id"]),role=roles[i],block=int(blocks[i]),mode=mode,E=float(xx[k,0]),N=float(xx[k,1]),T2_height=float(xx[k,2]),dE_m=de,dN_m=dn,dZ_T1_minus_T2_m=dz,T2_ray_px=err2[i],T1_ray_px=err1[k])
            for j,v in enumerate(("F","B")):row.update({v+"_ray_px":total[j][k],v+"_parallel_px":plane[j][k],v+"_5m_px":sig[j][k]})
            rec.append(row)
        for g in ("fit","holdout"):
            ids=roles[ii]==g
            if not ids.any():continue
            h=(x1-xx)[ids];stats.append(dict(mode=mode,role=g,n=int(ids.sum()),blocks=len(set(blocks[ii][ids])),quadrants=len(set((xx[ids,0]>0).astype(int)+2*(xx[ids,1]>0).astype(int))),
                median_dz_m=float(np.median(h[:,2])),median_abs_dz_m=float(np.median(abs(h[:,2]))),RMSE_dz_m=rms(h[:,2]),NMAD_dz_m=float(1.4826*np.median(abs(h[:,2]-np.median(h[:,2])))),RMSE_xy_m=rms(np.hypot(h[:,0],h[:,1])),
                F_parallel_rms_px=rms(plane[0][ids]),B_parallel_rms_px=rms(plane[1][ids]),F_5m_rms_px=rms(sig[0][ids]),B_5m_rms_px=rms(sig[1][ids]),
                F_raw_rms_px=rms(total[0][ids]),B_raw_rms_px=rms(total[1][ids])))
    new=next((a for a in stats if a["mode"]=="adjusted" and a["role"]=="holdout"),None)
    if new:
        gate=dict(size=new["n"]>=12,blocks=new["blocks"]>=4,quadrants=new["quadrants"]>=3,relative_height_rmse=new["RMSE_dz_m"]<=5,relative_height_median_abs=new["median_abs_dz_m"]<=2.5,F_parallel=new["F_parallel_rms_px"]<new["F_5m_rms_px"],B_parallel=new["B_parallel_rms_px"]<new["B_5m_rms_px"])
    else:gate=dict(has_validation=False)
    train_xy=x2[train,:2]
    pts=read(S7/"centers_7.json")["targets"]
    nhull=int(np.sum(Delaunay(train_xy).find_simplex([[a["e"],a["n"]] for a in pts])>=0))
    table("geometry_tracks_checked.csv",rec);table("geometry_comparison.csv",stats)
    put("physical_camera_fit.json",dict(protocol=sha(ROOT/"protocol_8.json"),keys=KEYS[:2],formula="uv_corrected=uv_base + coeff[:,0] + coeff[:,1:] @ ((uv_base-3000)/1500). uv_base includes original archived common map shift and T1 FWD pixel correction once. No 5B ground affine in final projection. T2 fixed.",optimizer=opt,
        usable_fit=int(train.sum()),usable_holdout=int((good&(roles=="holdout")).sum()),screened_out_ids=[int(rr[i]["id"]) for i in np.flatnonzero(~good)],in_fit_hull_targets=nhull,gate_checks=gate,geometry_gate=all(gate.values()),stats=stats))
    print("heldout",new,"gate",gate,"fit hull",nhull,flush=True)
if __name__=="__main__":main()
