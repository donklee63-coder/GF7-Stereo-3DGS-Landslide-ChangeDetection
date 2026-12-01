import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from scipy import ndimage


out = Path(sys.argv[1])
def read(name):
    return json.loads((out/name).read_text(encoding="utf-8"))
def save(name, value):
    (out/name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


ground = dict(np.load(out/"window_data.npz"))
review = {"FWD": [0,1,2,3,4,6,8,12,14,16,17], "BWD": [0,1,2,3,4,5,7,8,9,10,12]}
candidates = read("stable_matching_candidates.json")
extent = read("window_coverage.json")["window_utm"]
excluded = ground["reactivated_fig7"] | ground["toe_fig7"] | ground["river_reach_approximation"]
safe = (ndimage.distance_transform_edt(~excluded, sampling=1000/512) > 30) & ground["clear"]
stable = safe & (ground["slope"] <= 25)
cols = np.floor((ground["e"]+500)/100).astype(int)
rows = np.floor((500-ground["n"])/100).astype(int)
grid = rows*10+cols
disks = {}
metrics = {}
for look, indices in review.items():
    points = []
    for i in indices:
        q = candidates[look][i]
        sx, sy = q["source_xy"]
        tx, ty = q["target_xy"]
        col,row = np.minimum(511,(np.array([tx,ty])*512/1000).astype(int))
        if not safe[row,col]:
            continue
        de, dn = tx-sx, sy-ty
        block = int(grid[row,col])
        points.append(dict(id=i, E=extent[0]+tx+.5, N=extent[3]-ty-.5, de=de, dn=dn,
                           radius_m=float(np.hypot(de,dn)), ncc=q["ncc"], block=block,
                           control_slope_deg=float(ground["slope"][row,col])))
        if ground["slope"][row,col] <= 25:
            disk = (ground["e"]-(tx+.5-500))**2+(ground["n"]-(500-ty-.5))**2<=58**2
            disks[block] = disks.get(block, np.zeros_like(stable)) | (disk & stable & (grid==block))
    values = np.array([(q["de"], q["dn"], q["radius_m"]) for q in points])
    metrics[look] = dict(n=len(points), block_ids=sorted({q["block"] for q in points}),
        E_median_m=float(np.median(values[:,0])), N_median_m=float(np.median(values[:,1])),
        RMSE_m=float(np.sqrt(np.mean(values[:,2]**2))), P95_m=float(np.percentile(values[:,2],95)),
        points=points)

# Reserve geographically disjoint development blocks before evaluating any loss.
ranks = sorted(disks)
dev_ids = ranks[1::4]
cal_ids = [k for k in ranks if k not in dev_ids]
assert dev_ids and cal_ids
union = lambda ids: np.logical_or.reduce([disks[k] for k in ids])
fit = union(dev_ids)
control = union(cal_ids)
assert not np.any(fit & control)
save("alignment_check.json", {"direction":"T2 minus shifted T1 in UTM", "orthos_native_sample_m":1,
    "matching":"RootSIFT plus locally normalized patch correlation and blinded side-by-side review; no additional shift fitted or applied",
    "selection_ids_before_final_mask":review, "views":metrics})
save("control_geometry.json", {"fit_blocks":dev_ids,"potential_control_blocks":cal_ids,
    "valid_cells_by_block":{str(k):int(disks[k].sum()) for k in ranks},
    "fit_pixels":int(fit.sum()),"calibration_pixels_before_source_projection":int(control.sum()),
    "spatial_context_limit":"stable-appearing cross-epoch local features; 58 m disks clipped to block, outside 30 m literature buffers, slope <=25 degrees and clear",
    "any_displacement_used_to_set_threshold_or_fit_positions":False})
ground.update(known=control,stable_fit_points=fit,suspected=ground["reactivated_fig7"],
              visual_risk=excluded,block=grid)
np.savez_compressed(out/"prepared_ground.npz",**ground)
with rasterio.open(out/"migrated_observability_mask.tif","w",driver="GTiff",width=512,height=512,count=1,
                   crs="EPSG:32648",dtype="uint8",transform=from_bounds(*extent,512,512),compress="deflate") as f:
    f.write(ground["clear"].astype("uint8"),1)
print({k:{n:v for n,v in q.items() if n!="points"} for k,q in metrics.items()})
print(read("control_geometry.json"))

