# Flags or no arguments run the portable audit. Explicit positional arguments keep the reconstruction interface.
if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) == 1 or sys.argv[1].startswith("-"):
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parents[2] / "verify_lightweight.py"), run_name="__main__")

import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from aligned_bundle import read_json,save_json,sha

def verify(repo,out):
    frozen=repo/"baselines/gf7-temporal-suite-full-v3-2026-11-26.json"
    f=read_json(frozen)
    tree=Path(f["output_root"])
    claims={i["path"]:i["sha256"] for i in f["output_tree"]["files"]}
    current={p.relative_to(tree).as_posix():p for p in tree.rglob("*") if p.is_file()}
    assert current.keys()==claims.keys()
    assert all(sha(p)==claims[name] for name,p in current.items())
    diff=subprocess.run(["git","diff","--exit-code","HEAD","--","satellite_3dgs_reconstruct.py",
                         "satellite_3dgs_temporal.py","gf7_t2_tieba_dynamic_3dgs.py"],
                         cwd=repo,capture_output=True)
    assert diff.returncode==0
    repair=repo/"outputs/stage1_alignment_repair_2026-11-29"
    bundle=out/"camera_bundle_aligned.json"
    b=read_json(bundle)
    compare=read_json(out/"aligned_holdout_verification.json")
    assert b["alignment"]["source_sha256"]==sha(repair/"camera_bundle.json")
    assert compare["stage1_fixed_points_sha256"]==sha(repair/"repaired_tiepoints.csv")
    assert not compare["image_raster_shift_applied"]
    with (out/"aligned_holdout_tiepoints.csv").open(newline="",encoding="utf-8") as stream:
        points=list(csv.DictReader(stream))
    for view,goal,n in [("BWD",10.483186317790052,10),("FWD",14.367116719374653,8)]:
        only=[p for p in points if p["view"]==view and p["split"]=="holdout"]
        d=np.array([[float(q[c]) for c in ["dE","dN"]] for q in only])
        assert len(only)==n
        assert abs(np.sqrt((d**2).sum(axis=1).mean())-goal)<.001

    training=out/"reconstruction"
    models=[read_json(training/f"{m}_report.json") for m in ("static","dynamic")]
    assert [d["iterations"] for d in models]==[1500,1500]
    assert [d["gaussian_count"] for d in models]==[200000,399999]
    assert not models[0]["densify_history"]
    assert len(models[1]["densify_history"])==4
    for document in models:
        for v in document["scene"]["views"]:
            camera=b["views"][v["name"]]
            assert v["rpc_fit"]["params"]==camera["pinhole_full_source_params"]
    m=read_json(out/"stage2_metrics.json")
    observed=[]
    for mode in ["static","dynamic"]:
        with rasterio.open(out/f"height_observed_{mode}.tif") as img:
            assert img.shape==(512,512)
            assert img.crs.to_string()==b["crs"]
            assert img.res==(1000/512,1000/512)
            np.testing.assert_allclose(img.bounds,b["bounds_utm"],atol=1e-6,rtol=0.)
            z=img.read(1,masked=True).filled(np.nan)
            observed.append(np.isfinite(z))
            with np.load(training/mode/"geometry_support.npz") as s:
                np.testing.assert_array_equal(s["occupied"],observed[-1])
    assert int((observed[0]&observed[1]).sum())==m["common_pixels_static_dynamic"]
    picture=out/"stage2_static_vs_dynamic.png"
    with Image.open(picture) as img:
        size=img.size
        img.verify()
    stage1=["camera_bundle_aligned.json","aligned_holdout_verification.json","aligned_holdout_tiepoints.csv",
            *[f"aligned_orthos/{x}.tif" for x in b["views"]]]
    manifest={"status":"stage1_planimetric_alignment_frozen",
              "closed_scope":"2D orthorectification with translated terrain lookup; same-grid 3D datum and elevation acceptance are open",
              "source_experiment":"stage1_alignment_repair_2026-11-29",
              "translation_ENU_m":b["alignment"]["fitted_t1_ground_translation_utm_ENU_m"],
              "without_post_warp":compare["alignment_without_post_warp"],
              "files":{k:sha(out/k) for k in stage1}}
    save_json(out/"stage1_planimetric_freeze_manifest.json",manifest)
    reprod=list(sorted(p.relative_to(out).as_posix() for p in (out/"reproduce").glob("*.py")))
    stage2=["stage2_static_vs_dynamic.png","stage2_metrics.json","height_observed_static.tif","height_observed_dynamic.tif",
            "reconstruction/run_config.json","reconstruction/static_report.json","reconstruction/dynamic_report.json",
            "reconstruction/gradient_densification_log.json","stage1_planimetric_freeze_manifest.json",
            "figure_evidence.npz",*reprod]
    if (out/"report.md").is_file():
        stage2.append("report.md")
    rev=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo).decode().strip()
    save_json(out/"experiment_manifest.json",{
        "status":"completed","experiment_id":"stage2-2026-11-29-01",
        "comparison":"T2 equal initialization and schedule with fixed count vs screen-space gradient densification",
        "git_head":rev,"source_v3_frozen_files_verified":len(claims),
        "historical_input_sha256":{str(repair/k):sha(repair/k) for k in ["camera_bundle.json","repaired_tiepoints.csv","xy_metrics.json"]},
        "figure_pixel_dimensions":list(size),"files":{k:sha(out/k) for k in stage2}})
    print("81 v3 files, 18 unchanged holdout points, both runs, both GeoTIFFs and figure verified.",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    verify(a.repo,a.out)
