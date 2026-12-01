import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def import_core(repo):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import satellite_3dgs_reconstruct as core
    return core

def build(repo,out):
    core=import_core(repo)
    source=repo/"outputs/stage1_alignment_repair_2026-11-29"
    path=source/"camera_bundle.json"
    base=read_json(path)
    d=np.r_[read_json(source/"xy_metrics.json")["affine"]["common_fit_shift_E_N"],0.]
    np.testing.assert_allclose(d[:2],[-220.75,89.97],atol=.005,rtol=0.)
    amended=copy.deepcopy(base)
    amended["schema"]="gf7-stage1-horizontal-camera-bundle/aligned-v1"
    amended["alignment"]={
        "stage1_camera_source":str(path),"source_sha256":sha(path),
        "fitted_t1_ground_translation_utm_ENU_m":d.tolist(),
        "status":"stage_1_planimetric_alignment_frozen",
        "pinhole_convention":"camera_xyz = R @ aligned_local_UTM_xyz + t_aligned; t_aligned = t_original - R @ d",
        "rpc_convention":"UTM horizontal coordinates in metres; append per-view ground_shift_to_source_utm_m before source RPC and then apply any source pixel affine",
        "dem_convention":"Use the same reference DEM with per-view terrain lookup shift. For T1 sample h(E - dE, N - dN) and use that ellipsoidal height in the aligned projection.",
        "vertical_scope":"horizontal orthorectification only; no shared three-dimensional registration is certified",
    }
    amended["reference_dem_sha256"]=sha(Path(amended["reference_dem"]))
    for name,view in amended["views"].items():
        t1=name.startswith("T1")
        delta=d if t1 else np.zeros(3)
        view["ground_shift_to_source_utm_m"]=(-delta).tolist()
        view["terrain_lookup_shift_to_source_utm_m"]=(-delta[:2]).tolist()
        if t1:
            p=np.array(view["pinhole_full_source_params"])
            p[7:10]-=core.geo3d.rodrigues(p[4:7])@d
            view["pinhole_full_source_params"]=p.tolist()
            view["comparison_to_composed_rpc"]["domain"]="stage1 sample domain translated horizontally as a whole"
        else:
            assert view["pinhole_full_source_params"]==base["views"][name]["pinhole_full_source_params"]
    save_json(out/"camera_bundle_aligned.json",amended)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    build(a.repo,a.out)
