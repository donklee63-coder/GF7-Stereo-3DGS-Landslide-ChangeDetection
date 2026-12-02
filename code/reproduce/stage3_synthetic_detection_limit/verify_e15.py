# Flags or no arguments run the portable audit. Explicit positional arguments keep the reconstruction interface.
if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) == 1 or sys.argv[1].startswith("-"):
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parents[2] / "verify_lightweight.py"), run_name="__main__")

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def check_list(root,rows):
    target={v["path"]:v["sha256"] for v in rows}
    assert all(sha(root/name)==value for name,value in target.items())
    return len(target)

def check(repo,out):
    protocol=out/"preregistered_protocol.json"
    original="c4ba3e6567811050ae62d1acd23200324c4a6b36c7437a6533464645216d75b5"
    evidence=read(out/"execution_evidence.json")
    assert sha(protocol)==original==evidence["protocol_sha256"]
    e14=repo/"outputs/candidate_multilocation_gf7_e14_2026-11-27"
    v3=read(repo/"baselines/gf7-temporal-suite-full-v3-2026-11-26.json")
    s2=repo/"outputs/stage2_single_epoch_audit_2026-11-29"
    m2=read(s2/"experiment_manifest.json")["files"]
    h0=s2/"height_observed_static.tif"
    h1=out/"reference_base/height_observed_static.tif"
    assert sha(h0)==m2["height_observed_static.tif"]
    if not h1.exists():
        shutil.copyfile(h0,h1)
    assert sha(h1)==sha(h0)
    with rasterio.open(h1) as f:
        assert f.shape==(512,512) and f.crs.to_string()=="EPSG:32648"
        assert f.res==(1.953125,1.953125)
    assert check_list(Path(v3["output_root"]),v3["output_tree"]["files"])==81
    m14=read(e14/"candidate_search_manifest.json")
    assert check_list(e14,m14["files"])==37
    assert all(sha(s2/name)==hash_ for name,hash_ in m2.items())
    s1b=read(s2/"stage1_planimetric_freeze_manifest.json")["files"]
    assert all(sha(s2/name)==hash_ for name,hash_ in s1b.items())
    base=read(out/"reference_base/provenance.json")
    assert base["gaussians"]==200000 and base["preserves_static_geometry"]
    assert all(sha(Path(v["path"]))==v["sha256"] for v in base["sources"].values())
    trials=read(out/"all_trials.json")
    cfg=read(protocol)
    obs=read(out/"experiment_summary.json")
    bank=np.load(out/"score_matrix.npz")
    assert bank["per_view_loss"].shape==(427,91,2)
    assert np.count_nonzero(bank["candidate_offsets"]==0)==1
    assert len(trials)==91 and list(bank["case_ids"])==[r["case_id"] for r in trials]
    arr=bank["per_view_loss"].mean(axis=-1)
    cand=read(out/"candidates.json")
    field=np.load(out/"field_geometry_evidence.npz")
    loc=dict(zip(list(field["truth_ids"]),list(field["truth_masks"]),strict=True))
    for j,r in enumerate(trials):
        k=int(arr[1:,j].argmin()+1)
        g=float(arr[0,j]-arr[k,j])
        d=cfg["decision"]
        selected=g>d["floor_absolute_gain"] and g/max(arr[0,j],1e-12)>=d["floor_relative_gain"]
        assert selected==r["reported_change"]
        assert (cand[k]["amplitude_m"] if selected else 0)==r["selected_m"]
        if selected and r["truth_m"]:
            p=field["candidate_masks"][cand[k]["center_index"]]
            t=loc[r["location"]]
            assert abs(float((p&t).sum()/(p|t).sum())-r["patch_iou"])<1e-12
    assert obs["MDL"]["passes_registered_joint_mdl_m"]==2
    maxdiff=max(v["absolute_difference"] for v in evidence["production_scorer_parity"])
    assert maxdiff<1e-7
    files=[q for q in out.rglob("*") if q.is_file() and q.name!="experiment_manifest.json"]
    with Image.open(out/"stage3_detection_limit_summary.png") as im:
        size=list(im.size)
        im.verify()
    assert subprocess.run(["git","diff","--exit-code","HEAD","--","satellite_candidate_search.py",
        "satellite_3dgs_temporal.py","satellite_3dgs_reconstruct.py","satellite_change_recovery.py"],
        cwd=repo,capture_output=True).returncode==0
    report={"id":cfg["id"],"result":"completed","preregistration_sha256":original,"file_sha256":{
        f.relative_to(out).as_posix():sha(f) for f in sorted(files)},
        "score_matrix_dimensions":[427,91,2],"summary_png_dimensions":size,
        "static_height_reference_shape":[512,512],
        "historical_outputs_checks":{"formal_v3_files":81,"E14_files":37,"stage2_manifest_files":len(m2),
                                      "phase_1_planimetric_freeze_files":len(s1b)},
        "max_absolute_difference_vs_native_full_image_scorer":maxdiff}
    (out/"experiment_manifest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Verified all 91 decisions, same-field IoUs, fixed protocol, 427 candidates, inherited files and figure.")

if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("repo",type=Path)
    cmd.add_argument("out",type=Path)
    a=cmd.parse_args()
    check(a.repo,a.out)
