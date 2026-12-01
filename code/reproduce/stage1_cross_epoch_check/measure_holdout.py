import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_bounds
from scipy.ndimage import map_coordinates
from scipy.optimize import root

from matching import ROOT, data, cam, candidate, clear, slide, guard, hold

REPO = Path(sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import satellite_3dgs_reconstruct as core

base = REPO / "outputs/gf7_temporal_suite_full_v3_2026-11-26"
scene = json.loads((base / "shared_temporal/prepare/scene.json").read_text(encoding="utf-8"))
views = {v["name"]:v for v in scene["views"]}
selected = json.loads((ROOT/"visual_selection.json").read_text(encoding="utf-8-sig"))
bounds = np.array(cam["bounds"])
center_z = scene["aoi"]["height_origin_m"]
transformer = Transformer.from_crs(cam["crs"], 4326, always_xy=True)
dem = data["dem"]

def projection_xy(view_name, xy):
    v = views[view_name]
    x,y=np.asarray(xy,dtype=float)
    z=float(map_coordinates(dem, [[y],[x]],order=1,mode="nearest")[0])
    local=[[x+.5-500,500-y-.5,z-center_z]]
    uv,d=core.geo3d.project_numpy_points(np.array(local),np.array(v["rpc_fit"]["params"]))
    return uv[0]

def solve_rpc(view_name, xy, source_xy):
    v = views[view_name]
    model, _ = core.load_rpc_model(core.ViewSpec(view_name,Path(v["image"]),Path(v["rpc"]["path"]),v["rpc"]["format"],1))
    def error(xy):
        x,y=xy
        lon,lat=transformer.transform(bounds[0]+x+.5,bounds[3]-y-.5)
        z=float(map_coordinates(dem, [[y],[x]],order=1,mode="nearest")[0])
        row,col=model.forward(lon,lat,z)
        return np.array([col,row])-source_xy
    result=root(error,xy,options={"eps":0.001})
    if np.linalg.norm(error(result.x))>0.02:
        raise RuntimeError((view_name,xy,result.message))
    return result.x

def stats(fields):
    v = np.array(fields)
    mag=np.linalg.norm(v,axis=1)
    return {"n":len(mag),"median_E":float(np.median(v[:,0])),
            "median_N":float(np.median(v[:,1])),
            "rmse":float(np.sqrt((mag**2).mean())),"p95":float(np.percentile(mag,95))}

p = {}
all_rows = []
for view,approved in selected.items():
    found=json.loads((ROOT/f"candidates_{view}_pinhole.json").read_text())
    per_view, dropped = [], []
    for split,ids in approved.items():
        for ident in ids:
            v=found[ident].copy()
            assert v["hold"]==(split=="holdout")
            if any(np.hypot(v["x2"]-q["x2"],v["y2"]-q["y2"])<12 or
                   np.hypot(v["x1"]-q["x1"],v["y1"]-q["y1"])<12 for q in per_view):
                dropped.append(ident)
                continue
            v.update({"view":view,"id":ident,"split":split})
            for ep in (1,2):
                name=f"T{ep}_{view}PAN"
                xy=[v[f"x{ep}"],v[f"y{ep}"]]
                uv=projection_xy(name,xy)
                rpc=solve_rpc(name,xy,uv)
                v.update({f"source_col_{ep}":uv[0],f"source_row_{ep}":uv[1],
                          f"rpc_col_{ep}":rpc[0],f"rpc_row_{ep}":rpc[1],
                          f"utm_e_{ep}":bounds[0]+xy[0]+.5,f"utm_n_{ep}":bounds[3]-xy[1]-.5})
            v["raw_pinhole_E"],v["raw_pinhole_N"]=v["dx"],-v["dy"]
            v["raw_rpc_E"],v["raw_rpc_N"]=v["rpc_col_2"]-v["rpc_col_1"],v["rpc_row_1"]-v["rpc_row_2"]
            per_view.append(v)
    p[view]={"fit_blocks":sorted({v["block"] for v in per_view if not v["hold"]}),
             "holdout_blocks":sorted({v["block"] for v in per_view if v["hold"]}),
             "dropped_within_12m":dropped}
    for name in ("pinhole","rpc"):
        f=np.array([[v[f"raw_{name}_E"],v[f"raw_{name}_N"]] for v in per_view if not v["hold"]])
        correction=np.median(f,axis=0)
        for v in per_view:
            for component,delta in zip("EN",correction):
                v[f"corrected_{name}_{component}"]=float(v[f"raw_{name}_{component}"]-delta)
        out=[v for v in per_view if v["hold"]]
        p[view][name] = {
            "fit_count":len(f),"add_to_T1_E_N":correction.tolist(),"fit_corrected":stats(f-correction),
            "holdout_before":stats([[v[f"raw_{name}_E"],v[f"raw_{name}_N"]] for v in out]),
            "holdout_after":stats([[v[f"corrected_{name}_E"],v[f"corrected_{name}_N"]] for v in out]),
        }
    all_rows.extend(per_view)

zpath=base/"independent_change"
heightmaps=[]
for t in ("T1","T2"):
    with rasterio.open(zpath/t/f"{t}_heightmap.tif") as src:
        heightmaps.append(src.read(1, masked=True).astype("float32").filled(np.nan))
        assert src.crs.to_epsg()==32648 and np.allclose(src.bounds,bounds,atol=1e-6,rtol=0)
        assert src.res==(1.953125,1.953125)
        assert src.shape==(512,512)
pix=1000/512
r,c=np.indices((512,512))*pix+pix/2-.5
m=np.zeros_like(r,dtype=bool)
for v in all_rows:
    if v["hold"]:
        m |= ((r-v["y2"])**2+(c-v["x2"])**2<=15**2)
ri,ci=np.round(r).astype(int),np.round(c).astype(int)
m &= candidate[ri,ci]&hold[ri,ci]
zdelta=heightmaps[1]-heightmaps[0]
sel=m&np.isfinite(zdelta)
z=zdelta[sel].astype(float)
med=float(np.median(z))
zstats={"stable_candidate_cells":int(m.sum()),"N":int(len(z)),
        "blocks":sorted({f"{int(rr)//200}{int(cc)//200}" for rr,cc in zip(r[sel],c[sel])}),
        "median_T2_minus_T1_m":med,"NMAD_m":1.4826*float(np.median(np.abs(z-med))),
        "p95_abs_m":float(np.percentile(abs(z),95)),
        "cell_size_m":pix}
result={"horizontal":p,"vertical_independent_change_at_common_grid":zstats,
        "grid":cam,"sign":"T2 minus T1; positive E east, positive N north; correction added to T1",
        "split":"200 m target-footprint checkerboard with 15 m edge guards. Odd index sum is holdout. SIFT paired without searching around a fitted offset. Visual cutoff evaluated without vectors. Duplicate within 12 m in either date thinned in approval order.",
        "vertical":"Raw v3 independent model DSMs, sampled at common grid positions within 15 m of verified T2 holdout landmarks. Candidate mask used; common finite values only. No horizontal shift applied."}
(ROOT/"metrics.json").write_text(json.dumps(result, indent=2,ensure_ascii=False),encoding="utf-8")
with (ROOT/"stable_tiepoints.csv").open("w",newline="",encoding="utf-8") as f:
    writer=csv.DictWriter(f,fieldnames=list(all_rows[0].keys()))
    writer.writeheader()
    writer.writerows(all_rows)
np.savez_compressed(ROOT/"z_holdout.npz",mask=sel, eligible=m, dz=zdelta)
print(json.dumps({"xy":p, "z":zstats},indent=2))
