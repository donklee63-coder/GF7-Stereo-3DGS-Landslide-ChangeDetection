# Flags or no arguments run the portable audit. Explicit positional arguments keep the reconstruction interface.
if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) == 1 or sys.argv[1].startswith("-"):
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parents[2] / "verify_lightweight.py"), run_name="__main__")

import csv,hashlib,json,sys,subprocess
from pathlib import Path
import numpy as np,rasterio
from PIL import Image
from pyproj import Transformer

repo=Path(sys.argv[1]); out=Path(sys.argv[2])
def read(x):
    return json.loads(x.read_text(encoding="utf-8-sig"))
def write(path,p):
    path.write_text(json.dumps(p,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def sha(p):
    with p.open("rb") as s:return hashlib.file_digest(s,"sha256").hexdigest()
def files_ok(root,items):
    for k,v in items.items():assert sha(root/k)==v,k
    return len(items)
stage2=repo/"outputs/stage2_single_epoch_audit_2026-11-29"
stage3=repo/"outputs/stage3_synthetic_detection_limit_2026-11-29"
e14=repo/"outputs/candidate_multilocation_gf7_e14_2026-11-27"
v3=read(repo/"baselines/gf7-temporal-suite-full-v3-2026-11-26.json")
checks={
    "v3":files_ok(Path(v3["output_root"]),{r["path"]:r["sha256"] for r in v3["output_tree"]["files"]}),
    "E14":files_ok(e14,{r["path"]:r["sha256"] for r in read(e14/"candidate_search_manifest.json")["files"]}),
    "phase1_aligned":files_ok(stage2,read(stage2/"stage1_planimetric_freeze_manifest.json")["files"]),
    "stage2":files_ok(stage2,read(stage2/"experiment_manifest.json")["files"]),
    "E15":files_ok(stage3,read(stage3/"experiment_manifest.json")["file_sha256"])
}
assert subprocess.run(["git","diff","--exit-code","HEAD","--","satellite_candidate_search.py","satellite_3dgs_temporal.py",
                       "satellite_3dgs_reconstruct.py"],cwd=repo,capture_output=True).returncode==0
threshold=read(out/"real_calibration_threshold.json")
original=sha(out/"preregistered_protocol.json")
assert original==threshold["protocol_sha256"]=="84ff814b9684a3557aa2d44eeaeda342d7e2926e09fd009f20cfd9bc35e35706"
assert set(threshold["calibration_block_ids"]).isdisjoint(threshold["heldout_block_ids"])
assert (out/"real_calibration_threshold.json").stat().st_mtime_ns <= (out/"all_candidate_scores.csv").stat().st_mtime_ns
search=read(out/"search_results.json")
em=read(out/"multisource_evidence.json")
assert em["confirmed_patches"]==0
mt=threshold["relative_threshold"]
assert mt==max(0.0,*[t["min_relative_gain"] for t in search["control_block_maxima"] if t["role"]=="calibration"])
with (out/"all_candidate_scores.csv").open(encoding="utf-8",newline="") as s:
    rows=list(csv.DictReader(s))
assert len(rows)==392
assert len(search["centers"])==56
for r in rows:
    assert all(k in r for k in ["FWD_zero_loss","FWD_gain","BWD_zero_loss","BWD_gain"])
    gains=[float(r[k]) for k in ("FWD_relative_gain","BWD_relative_gain")]
    assert min(gains)==float(r["min_relative_gain"])
assert sum(x["min_relative_gain"]>mt for x in search["centers"])==0
with rasterio.open(out/"high_confidence_terrain_change.tif") as s:
    arr=s.read(1,masked=True).compressed()
    assert len(arr)==72267 and (arr==0).all()
metadata=read(stage2/"camera_bundle_aligned.json")
origin=metadata["local_utm_ellipsoid_origin_e_n_h"]
f=Transformer.from_crs(metadata["crs"],4326,always_xy=True)
selected=[]
for x in em["top"]:
    v=np.linspace(0,2*np.pi,65)
    xx=x["east_local_m"]+origin[0]+40*np.cos(v)
    yy=x["north_local_m"]+origin[1]+40*np.sin(v)
    lon,lat=f.transform(xx,yy)
    props={k:x[k] for k in ["rank","center_id","height_m","FWD_relative_gain","BWD_relative_gain","min_relative_gain","classification"]}
    props["height_m_semantics"]="tested candidate amplitude; not verified elevation change"
    props["relative_threshold"]=mt
    signed=[x["topographic"][k]["ring_adjusted_m"] for k in ("S4Net","ASP")]
    props["S4Net_ring_adjusted_m"],props["ASP_ring_adjusted_m"]=signed
    props["Sentinel2_Median_NDVI_Delta"]=x["topographic"]["sentinel"]["patch_median"]
    selected.append(dict(type="Feature",geometry={"type":"Polygon","coordinates":[list(zip(lon,lat))]},properties=props))
write(out/"unconfirmed_top_patches.geojson",dict(type="FeatureCollection",features=selected))
write(out/"high_confidence_terrain_change.geojson",dict(type="FeatureCollection",features=[]))
with (out/"top_candidate_evidence.csv").open("w",newline="",encoding="utf-8") as s:
    rows=[x["properties"] for x in selected]
    w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
figs={}
for name in ["stage4_real_change_validation.png","all_top_candidate_slices.png"]:
    with Image.open(out/name) as img:figs[name]=list(img.size);img.verify()
write(out/"experiment_manifest.json",{
 "experiment_id":"stage4-real-gf7-01","result":"no_candidate_above_real_control_threshold","historical_hashes_verified":checks,
 "protocol_sha256":original,"threshold_sha256":sha(out/"real_calibration_threshold.json"),"figures":figs,
 "files_sha256":{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*"))
                   if p.is_file() and p.name!="experiment_manifest.json"}})
print("Verified 392 per-view score rows, non-overlapping calibration/check blocks, no confirmed patches, all historical manifests, both PNGs",flush=True)

