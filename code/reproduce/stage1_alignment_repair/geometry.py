import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

class AffineRPC:
    def __init__(self, rpc, matrix):
        self.rpc = rpc
        self.matrix = np.asarray(matrix)
    def forward(self, lon, lat, height):
        row, col = self.rpc.forward(lon,lat,height)
        a,b = self.matrix
        return b[0]*col+b[1]*row+b[2],a[0]*col+a[1]*row+a[2]

class Fixture:
    def __init__(self, repo):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        import satellite_3dgs_reconstruct as core
        self.core=core
        self.repo=repo
        self.base=repo/"outputs/gf7_temporal_suite_full_v3_2026-11-26"
        self.prev=repo/"outputs/stage1_cross_epoch_check_2026-11-29"
        self.mech=repo/"inputs/historical_affine/results.json"
        self.scene=read_json(self.base/"shared_temporal/prepare/scene.json")
        self.views={v["name"]:v for v in self.scene["views"]}
        a=self.scene["aoi"]
        self.bounds=np.array(a["bounds_utm"])
        self.crs=a["utm_crs"]
        self.origin=np.r_[((self.bounds[:2]+self.bounds[2:])/2),a["height_origin_m"]]
        self.to_geo=Transformer.from_crs(self.crs,4326,always_xy=True)
        self.trans=from_bounds(*self.bounds,1000,1000)
        self.dem_path=Path(self.scene["geometry"]["reference_dem"]["path"])
        assert sha(self.dem_path)==self.scene["geometry"]["reference_dem"]["sha256"]
        self.dem=np.full((1000,1000),np.nan,np.float32)
        with rasterio.open(self.dem_path) as src:
            reproject(rasterio.band(src,1),self.dem,dst_transform=self.trans,dst_crs=self.crs,
                      dst_nodata=np.nan,resampling=Resampling.bilinear)
        assert np.isfinite(self.dem).all()
        self.rpcs = {}
        self.metadata = {}
        for name,v in self.views.items():
            image,rpc=Path(v["image"]),Path(v["rpc"]["path"])
            assert sha(image)==v["image_sha256"] and sha(rpc)==v["rpc"]["sha256"]
            self.rpcs[name],self.metadata[name]=core.load_rpc_model(core.ViewSpec(name,image,rpc,v["rpc"]["format"],1,name[:2]))
        mini=Path(self.views["T1_FWDPAN"]["image"]).parent.parent
        self.crop_1=read_json(mini/"manifest.json")["views"]
        self.crop_6=read_json(mini/"core_area/same_epoch_match.json")["crop"]
        self.historic=read_json(self.mech)
        self.sample_xyz=self.dem_grid()[4::10,4::10].reshape(-1,3)

    def crop_offset(self,name):
        return np.array([self.crop_1[name]["crop_c0"]-self.crop_6[name]["col0"],
                         self.crop_1[name]["crop_r0"]-self.crop_6[name]["row0"]])

    def models(self, candidate):
        rpcs=self.rpcs.copy()
        if candidate!="raw":
            fwd="T1_FWDPAN"
            historic_map=np.array(self.historic["alt_diagnostics"]["T1_demanchored_fit"][candidate+"_map"])
            shift=self.crop_offset(fwd)
            corrected=historic_map.copy()
            corrected[:,2]+=shift-corrected[:,:2]@shift
            rpcs[fwd]=AffineRPC(rpcs[fwd],corrected)
        return rpcs

    def dem_grid(self):
        row,col=np.indices(self.dem.shape)
        return np.stack([col+.5-500,500-row-.5,self.dem-self.origin[2]],axis=-1)

    def rpc_uv(self,model,xyz):
        actual=xyz+self.origin
        lon,lat=self.to_geo.transform(actual[:,0],actual[:,1])
        row,col=model.forward(lon,lat,actual[:,2])
        return np.column_stack([col,row])

    def fit_points(self):
        e=np.linspace(-500,500,13)
        n=np.linspace(-500,500,13)
        lo,hi=np.min(self.dem)-self.origin[2],np.max(self.dem)-self.origin[2]
        u=np.linspace(lo-30,hi+30,7)
        return np.stack(np.meshgrid(e,n,u,indexing="ij"),axis=-1).reshape(-1,3)

def pinhole_stats(fx,model,p):
    pred,_=fx.core.geo3d.project_numpy_points(fx.sample_xyz,p)
    err=np.linalg.norm(pred-fx.rpc_uv(model,fx.sample_xyz),axis=1)
    return dict(count=len(err),median_px=float(np.median(err)),p95_px=float(np.percentile(err,95)),max_px=float(err.max()))

def fit_one(fx,model,initial):
    from rpc_tools import _dlt,_decompose,_log_so3,_project_pinhole
    from scipy.optimize import least_squares
    # Fit in the runtime's local UTM axes. Relative heights are converted to
    # ellipsoidal height exactly once by rpc_uv. DEM validation points are disjoint.
    xyz=fx.fit_points()
    uv=fx.rpc_uv(model,xyz)
    k,r,t=_decompose(_dlt(xyz,uv))
    dl=[k[0,0],k[1,1],k[0,2],k[1,2],*_log_so3(r),*t]
    def res(p):
        return (np.column_stack(_project_pinhole(p,xyz))-uv).ravel()
    fits=[]
    for start in (initial,dl):
        if start[0]<=0 or start[1]<=0:
            continue
        r=least_squares(res,start,method="lm",x_scale="jac",max_nfev=4500,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        if r.x[0]>0 and r.x[1]>0 and np.isfinite(r.cost):
            fits.append(r)
    if not fits:
        raise RuntimeError("no valid positive-focal pinhole fit")
    best=min(fits,key=lambda q:q.cost)
    return best.x,dict(n_points=len(xyz),cost=float(best.cost),
                       local_z_interval_m=[float(np.min(xyz[:,2])),float(np.max(xyz[:,2]))])

def fit_models(fx,work):
    raw=fx.models("raw")
    old={name:pinhole_stats(fx,m,fx.views[name]["rpc_fit"]["params"]) for name,m in raw.items()}
    candidates={}
    for candidate in ["raw","trans","affine"]:
        candidates[candidate]={}
        for name,model in fx.models(candidate).items():
            if candidate!="raw" and name!="T1_FWDPAN":
                candidates[candidate][name]=candidates["raw"][name]
                continue
            params,fit=fit_one(fx,model,fx.views[name]["rpc_fit"]["params"])
            cand=dict(params=params.tolist(),fit=fit,verification=pinhole_stats(fx,model,params))
            if candidate!="raw":
                cand["pixel_affine_6000px_xy"]=model.matrix.tolist()
            candidates[candidate][name]=cand
            print(candidate,name,cand["verification"],flush=True)
    result=dict(old_v3=old,candidates=candidates,center_utm_ellipsoid=fx.origin.tolist(),
                bounds_utm=fx.bounds.tolist(),reference_dem=str(fx.dem_path),
                resolution_m=1.0,crs=fx.crs,config_baseline=str(fx.base))
    save_json(work/"pinhole_validation.json", result)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("work",type=Path)
    a=p.parse_args()
    fit_models(Fixture(a.repo),a.work)
