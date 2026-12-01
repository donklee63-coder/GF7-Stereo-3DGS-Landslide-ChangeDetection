import argparse
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import map_coordinates

from geometry import Fixture, read_json, save_json

def height(base,epoch,aoi):
    with rasterio.open(base/epoch/f"{epoch}_heightmap.tif") as src:
        assert src.crs.to_epsg()==32648 and src.shape==(512,512)
        np.testing.assert_allclose(src.bounds,aoi,rtol=0,atol=1e-6)
        assert src.res==(1.953125,1.953125)
        return src.read(1,masked=True).astype("float32").filled(np.nan)

def metrics(dz,mask):
    z=dz[mask&np.isfinite(dz)].astype(float)
    if not len(z):
        return {"valid_pixels":0}
    med=np.median(z)
    return {"valid_pixels":len(z),"median_m":float(med),
            "nmad_m":float(1.4826*np.median(np.abs(z-med))),
            "p95_abs_m":float(np.percentile(np.abs(z),95)),
            "signed_p95_m":float(np.percentile(z,95))}

def compare(fx,work,out):
    base0=fx.base/"independent_change"
    base1=out/"reconstruction/independent_change"
    a,b,c,d=[height(base,epoch,fx.bounds) for base in [base0,base1] for epoch in ["T1","T2"]]
    with np.load(fx.prev/"z_holdout.npz") as z:
        eligible=z["eligible"]
        prev_mask=z["mask"]
        old=b-a
        np.testing.assert_allclose(old[prev_mask],z["dz"][prev_mask])
    new=d-c
    r,col=np.indices(old.shape,dtype=float)
    e,n=read_json(work/"xy_metrics.json")["affine"]["common_fit_shift_E_N"]
    # Resample T1 from the source position whose shifted ortho coordinate is the
    # same as the existing T2 holdout location. NaN stencils are left missing.
    translated=map_coordinates(c,[r+n/1.953125,col-e/1.953125],
                               order=1,mode="constant",cval=np.nan)
    shifted_delta=d-translated
    common=eligible&np.isfinite(old)&np.isfinite(new)
    triplet_common=common&np.isfinite(shifted_delta)
    report={"eligible_pixels":int(eligible.sum()),"dZ_sign":"T2 minus T1",
            "new_xy_shift_E_N_m":[e,n],
            "v3_all_eligible":metrics(old,eligible),"repaired_all_eligible":metrics(new,eligible),
            "repaired_joint_xy_all_eligible":metrics(shifted_delta,eligible),
            "v3_common":metrics(old,common),"repaired_common":metrics(new,common),
            "v3_threeway":metrics(old,triplet_common),"repaired_threeway":metrics(new,triplet_common),
            "repaired_joint_xy_threeway":metrics(shifted_delta,triplet_common)}
    save_json(out/"z_metrics.json",report)
    np.savez_compressed(out/"z_holdout_repaired.npz",eligible=eligible,common=common,
                        original_dz=old,repaired_dz=new,xy_registered_dz=shifted_delta)
    print(report,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    compare(Fixture(a.repo),a.work,a.out)
