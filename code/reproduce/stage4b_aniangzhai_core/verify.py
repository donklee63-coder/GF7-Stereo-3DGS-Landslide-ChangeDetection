# Flags or no arguments run the portable audit. Explicit positional arguments keep the reconstruction interface.
if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) == 1 or sys.argv[1].startswith("-"):
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parents[2] / "verify_lightweight.py"), run_name="__main__")

import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image


repo,out=map(Path,sys.argv[1:])
def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))
def csvread(file):
    with file.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def filecheck(base,dict_of_files):
    for name,digest in dict_of_files.items():
        assert sha(base/name)==digest, base/name
    return len(dict_of_files)
def fast_sha_list(rows):
    return {r["path"]:r["sha256"] for r in rows}

hist=repo/"outputs"
v3=read(repo/"baselines/gf7-temporal-suite-full-v3-2026-11-26.json")
e14=hist/"candidate_multilocation_gf7_e14_2026-11-27"
s2=hist/"stage2_single_epoch_audit_2026-11-29"
s3=hist/"stage3_synthetic_detection_limit_2026-11-29"
s4=hist/"stage4_real_change_detection_2026-11-29"
checks={
    "v3":filecheck(Path(v3["output_root"]),fast_sha_list(v3["output_tree"]["files"])),
    "E14":filecheck(e14,fast_sha_list(read(e14/"candidate_search_manifest.json")["files"])),
    "phase1_aligned":filecheck(s2,read(s2/"stage1_planimetric_freeze_manifest.json")["files"]),
    "stage2":filecheck(s2,read(s2/"experiment_manifest.json")["files"]),
    "E15":filecheck(s3,read(s3/"experiment_manifest.json")["file_sha256"]),
    "stage4":filecheck(s4,read(s4/"experiment_manifest.json")["files_sha256"]),
}
print("Historical content hash counts",checks,flush=True)
subprocess.run(["git","diff","--exit-code","HEAD","--","satellite_candidate_search.py","satellite_3dgs_temporal.py",
    "satellite_3dgs_reconstruct.py","satellite_height_sensitivity.py","satellite_observability.py"],cwd=repo,check=True)

bundle=read(out/"camera_bundle_4b.json")
t=read(out/"real_calibration_threshold.json")
geo=read(out/"control_geometry.json")
search=read(out/"search_results.json")
ev=read(out/"multisource_evidence.json")
cfg=read(out/"preregistered_protocol.json")
results=read(out/"reconstruction/static_report.json")
protocol=sha(out/"preregistered_protocol.json")
assert t["protocol_sha256"]==protocol
assert (out/"preregistered_protocol.json").stat().st_mtime_ns < (out/"real_calibration_threshold.json").stat().st_mtime_ns
assert (out/"real_calibration_threshold.json").stat().st_mtime_ns < (out/"all_candidate_scores.csv").stat().st_mtime_ns
assert set(t["calibration_block_ids"]).isdisjoint(t["heldout_block_ids"])
assert set(geo["fit_blocks"]).isdisjoint(t["calibration_block_ids"]+t["heldout_block_ids"])
assert t["source_view_pixel_floor"]==100
assert results["gaussian_count"]==200000 and len(results["densify_history"])==0
assert all(v["comparison_to_composed_rpc"]["count"]==10000 and v["comparison_to_composed_rpc"]["p95_px"]<1.
           for v in bundle["views"].values())
assert bundle["migrated_from_sha256"]==sha(s2/"camera_bundle_aligned.json")
assert t["relative_threshold"]==max(0.,*[q["min_relative_gain"] for q in search["control_block_maxima"] if q["role"]=="calibration"])
export=csvread(out/"control_support_ledger.csv")
assert all((min(int(q["FWD_pixels"]),int(q["BWD_pixels"]))>=100)==(q["eligible"]=="True") for q in export)
assert sum(q["eligible"]=="True" for q in export)==t["eligible_control_centers"]==20
assert sum(q["eligible"]=="False" for q in export)==t["excluded_control_centers"]==25
assert all(min(int(q["FWD_pixels"]),int(q["BWD_pixels"]))>=100 for q in csvread(out/"control_scores.csv"))
all_rows=defaultdict(dict)
for q in csvread(out/"all_candidate_scores.csv"):
    l=all_rows[int(q["center_id"])]
    h=int(q["height_m"])
    assert h not in l
    assert float(q["min_relative_gain"]) == min(float(q["FWD_relative_gain"]),float(q["BWD_relative_gain"]))
    l[h]=q
assert len(all_rows)==234
for candidates in all_rows.values():
    assert set(candidates)==set(cfg["candidate"]["offsets"])
    z=candidates[0]
    for j in ("FWD","BWD"):
        assert float(z[j+"_loss"])==float(z[j+"_zero_loss"])
        assert all(r[j+"_pixels"]==z[j+"_pixels"] and r[j+"_zero_loss"]==z[j+"_zero_loss"] for r in candidates.values())
passed=[q for q in search["centers"] if q["passes_two_view_threshold"]]
assert len(passed)==12 and all(q["FWD_gain"]>0 and q["BWD_gain"]>0 and q["min_relative_gain"]>t["relative_threshold"] for q in passed)
assert len(read(out/"screened_candidate_patches.geojson")["features"])==8
assert ev["confirmed_groups"]==0 and not read(out/"validated_high_confidence_patches.geojson")["features"]
g=np.load(out/"prepared_ground.npz")
assert int(g["clear"].sum())==114196
for n,shape in {"validated_high_confidence_change.tif":(512,512), "candidate_FWD_score.tif":(61,61),
    "candidate_BWD_score.tif":(61,61), "candidate_conservative_score.tif":(61,61),
    "T2_S4Net_minus_reference_DEM.tif":(512,512),"T2_ASP_minus_reference_DEM.tif":(512,512),
    "Sentinel2_NDVI_August_minus_April.tif":(100,100)}.items():
    with rasterio.open(out/n) as raster:
        np.testing.assert_allclose(raster.bounds,bundle["bounds_utm"],atol=1e-6,rtol=0)
        assert raster.crs.to_epsg()==32648 and raster.shape==shape
        a=raster.read(1,masked=True).compressed()
        if "candidate_" in n: assert len(a)==234
        if "validated_" in n: assert len(a)==114196 and not np.any(a)
        if "Sentinel2_" in n: assert len(a)==8980

fig="stage4b_landslide_detection.png"
with Image.open(out/fig) as image:
    dimensions=list(image.size)
    image.verify()
assert dimensions==[5440,3968]
for target in re.findall(r"\]\(([^)]+)\)",(out/"REPORT.md").read_text(encoding="utf-8")):
    if "://" not in target and target!="experiment_manifest.json":
        assert (out/target).is_file(),target
readme={"experiment_id":cfg["id"],"qualified_control_blocks":4,"screened_centers":12,
        "screened_patches":8,"independently_confirmed_groups":0,"historical_hashes_verified":checks,
        "core_algorithm_git_diff_clean":True,"protocol_sha256":protocol,"figures":{fig:dimensions},
        "files_sha256":{q.relative_to(out).as_posix():sha(q) for q in sorted(out.rglob("*"))
                        if q.is_file() and q.name!="experiment_manifest.json" and "__pycache__" not in q.parts}}
(out/"experiment_manifest.json").write_text(json.dumps(readme,indent=2,ensure_ascii=False),encoding="utf-8")
print("Stage 4B verified",len(all_rows),"centers",len(passed),"hits",dimensions,"figure pixels",flush=True)

