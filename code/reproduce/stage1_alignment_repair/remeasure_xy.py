import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling
from scipy.ndimage import map_coordinates
from scipy.optimize import root

from geometry import Fixture, read_json, save_json, sha

def xy_stats(v):
    vv=np.array(v,dtype=float)
    mag=np.linalg.norm(vv,axis=1)
    return dict(n=len(vv),median_E=float(np.median(vv[:,0])),median_N=float(np.median(vv[:,1])),
                rmse=float(np.sqrt(np.mean(mag**2))),p95=float(np.percentile(mag,95)))

class Localizer:
    def __init__(self,fx,rep,old):
        self.fx=fx
        self.rep=rep
        self.old=old
        pad=600
        lo=fx.bounds[:2]-pad
        hi=fx.bounds[2:]+pad
        shape=1000+2*pad
        self.dem=np.full((shape,shape),np.nan,np.float32)
        self.padding=pad
        with rasterio.open(fx.dem_path) as s:
            reproject(rasterio.band(s,1),self.dem,
                      dst_transform=from_bounds(*lo,*hi,shape,shape),
                      dst_crs=fx.crs,dst_nodata=np.nan,resampling=Resampling.bilinear)
        np.testing.assert_allclose(self.dem[pad:-pad,pad:-pad],fx.dem,atol=.001)

    def height(self,xy):
        col,row=xy
        row=self.padding+499.5-row
        col=self.padding+499.5+col
        return float(map_coordinates(self.dem,[[row],[col]],order=1,mode="constant",cval=np.nan)[0]-self.fx.origin[2])

    def project(self,p,xy,z):
        return self.fx.core.geo3d.project_numpy_points(np.array([[xy[0],xy[1],z]]),p)[0][0]

    def solve(self,name,p,seed,uv):
        z0=self.height(seed)
        flat=root(lambda xy:self.project(p,xy,z0)-uv,seed,options={"eps":1e-4})
        if np.linalg.norm(self.project(p,flat.x,z0)-uv)>.02:
            raise RuntimeError(f"fixed-height seed failed for {name}")
        def fn(xy):
            return self.project(p,xy,self.height(xy))-uv
        nearby=[flat.x,seed]
        nearby.extend(flat.x+[dx,dy] for dx,dy in [(0,60),(0,-60),(60,0),(-60,0)])
        roots=[]
        for start in nearby:
            ans=root(fn,start,options={"eps":.005,"maxfev":85})
            if np.isfinite(ans.x).all() and np.linalg.norm(fn(ans.x))<=.01:
                if not any(np.linalg.norm(ans.x-known)<.03 for known in roots):
                    roots.append(ans.x)
        if not roots:
            raise RuntimeError(f"terrain inverse failed for {name}: {uv}")
        chosen=min(roots,key=lambda x:np.linalg.norm(x-flat.x))
        return chosen,len(roots),float(np.linalg.norm(fn(chosen)))

def compare(fx,out):
    current=read_json(out/"pinhole_validation.json")
    candidates=current["candidates"]
    with (fx.prev/"stable_tiepoints.csv").open(newline="",encoding="utf-8") as stream:
        rows=list(csv.DictReader(stream))
    old={name:np.asarray(v["rpc_fit"]["params"]) for name,v in fx.views.items()}
    l=Localizer(fx,candidates,old)
    for v in rows:
        view=v["view"]
        coords={}
        for epoch in (1,2):
            name=f"T{epoch}_{view}PAN"
            uv=np.array([float(v[f"source_col_{epoch}"]),float(v[f"source_row_{epoch}"])])
            prev=np.array([float(v[f"utm_e_{epoch}"]),float(v[f"utm_n_{epoch}"])])-fx.origin[:2]
            assert np.linalg.norm(l.project(old[name],prev,l.height(prev))-uv)<.001
            for variant in ("raw","trans","affine"):
                xy,count,error=l.solve(name,np.array(candidates[variant][name]["params"]),prev,uv)
                coords[variant,epoch]=xy
                pos=xy+fx.origin[:2]
                v[f"{variant}_E{epoch}"],v[f"{variant}_N{epoch}"]=pos
                v[f"{variant}_inverse_candidates_{epoch}"]=count
                v[f"{variant}_inverse_error_px_{epoch}"]=error
        for variant in ("raw","trans","affine"):
            v[f"{variant}_dE"],v[f"{variant}_dN"]=coords[variant,2]-coords[variant,1]

    report={"source_point_list":str(fx.prev/"stable_tiepoints.csv"),
            "source_point_sha256":sha(fx.prev/"stable_tiepoints.csv"),
            "source_pixel_rule":"Unchanged source pixels, candidate inverse with same DEM and no reference to cross-date point",
            "points":len(rows)}
    for variant in ("v3","raw","trans","affine"):
        data={}
        def dx(v):
            if variant=="v3":
                return [float(v["raw_pinhole_E"]),float(v["raw_pinhole_N"])]
            return [v[f"{variant}_dE"],v[f"{variant}_dN"]]
        fit_all=[dx(v) for v in rows if v["split"]=="fit"]
        common=np.median(fit_all,axis=0)
        data["common_fit_shift_E_N"]=common.tolist()
        report[variant]=data
        for view in ("BWD","FWD"):
            fit=[dx(v) for v in rows if v["view"]==view and v["split"]=="fit"]
            shift=np.median(fit,axis=0)
            keep=[v for v in rows if v["view"]==view and v["split"]=="holdout"]
            val=np.array([dx(v) for v in keep])
            data[view]={"fit_count":len(fit),"holdout_blocks":sorted({v["block"] for v in keep}),
                        "view_fit_shift_E_N":shift.tolist(),"before_shift":xy_stats(val),
                        "after_view_shift":xy_stats(val-shift),"after_common_shift":xy_stats(val-common)}
            for v in rows:
                if v["view"]!=view:
                    continue
                d=np.array(dx(v))
                v[f"{variant}_view_registered_dE"],v[f"{variant}_view_registered_dN"]=d-shift
                v[f"{variant}_common_registered_dE"],v[f"{variant}_common_registered_dN"]=d-common
    save_json(out/"xy_metrics.json",report)
    with (out/"repaired_tiepoints.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Orthos for all four frozen and repaired cameras. Only visualizing them here.
    grid=fx.dem_grid().reshape(-1,3)
    imgs={}
    for name,v in fx.views.items():
        with rasterio.open(v["image"]) as s:
            im=s.read(1,masked=True).astype(np.float32).filled(np.nan)
        for label,ps in (("v3",old[name]),("repaired",np.array(candidates["affine"][name]["params"]))):
            uv,_=fx.core.geo3d.project_numpy_points(grid,ps)
            pos=uv.reshape(1000,1000,2).astype(np.float32)
            ortho=cv2.remap(im,pos[:,:,0].copy(),pos[:,:,1].copy(),cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT,borderValue=float("nan"))
            imgs[name+"_"+label]=ortho
    np.savez_compressed(out/"ortho_evidence.npz",**imgs)
    print(report["affine"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    compare(Fixture(a.repo),a.out)
