# Flags or no arguments run the portable audit. Explicit positional arguments keep the reconstruction interface.
if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) == 1 or sys.argv[1].startswith("-"):
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parents[2] / "verify_lightweight.py"), run_name="__main__")

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from geometry import Fixture, read_json, save_json, sha

def audit(repo,work,out):
    fx=Fixture(repo)
    m=read_json(repo/"baselines/gf7-temporal-suite-full-v3-2026-11-26.json")
    baseline=Path(m["output_root"])
    expected={v["path"]:v["sha256"] for v in m["output_tree"]["files"]}
    disk={p.relative_to(baseline).as_posix():p for p in baseline.rglob("*") if p.is_file()}
    assert disk.keys()==expected.keys()
    for name,p in disk.items():
        assert sha(p)==expected[name],name
    v3=read_json(fx.prev/"metrics.json")
    xy=read_json(work/"xy_metrics.json")
    assert xy["source_point_sha256"]==sha(fx.prev/"stable_tiepoints.csv")
    for view in ("BWD","FWD"):
        for report,key in [("before_shift","holdout_before"),("after_view_shift","holdout_after")]:
            assert xy["v3"][view][report]==v3["horizontal"][view]["pinhole"][key]
    with (fx.prev/"stable_tiepoints.csv").open(encoding="utf-8",newline="") as stream:
        a=list(csv.DictReader(stream))
    with (work/"repaired_tiepoints.csv").open(encoding="utf-8",newline="") as stream:
        b=list(csv.DictReader(stream))
    assert len(a)==len(b)==31
    for previous,current in zip(a,b,strict=True):
        assert all(current[key]==value for key,value in previous.items())
    max_raw_conversion={}
    for name in ("T1_FWDPAN","T1_BWDPAN"):
        src=fx.crop_1[name]
        off=fx.crop_offset(name)
        keys = {"LINE_OFF":"line_off","SAMP_OFF":"samp_off","LAT_OFF":"lat_off",
                "LONG_OFF":"lon_off","HEIGHT_OFF":"height_off","LINE_SCALE":"line_scale",
                "SAMP_SCALE":"samp_scale","LAT_SCALE":"lat_scale","LONG_SCALE":"lon_scale",
                "HEIGHT_SCALE":"height_scale"}
        p={key:src[value] for key,value in keys.items()}
        for upper,lower in (("LINE_NUM","line_num"),("LINE_DEN","line_den"),
                            ("SAMP_NUM","samp_num"),("SAMP_DEN","samp_den")):
            p.update({f"{upper}_COEFF_{i}":v for i,v in enumerate(src[lower],1)})
        small=fx.core.geo3d.GF7RPC(p)
        uv_small=fx.rpc_uv(small,fx.sample_xyz)
        uv_big=fx.rpc_uv(fx.rpcs[name],fx.sample_xyz)
        max_raw_conversion[name]=float(np.abs(uv_small+off-uv_big).max())
        assert max_raw_conversion[name]<1e-6
        if name=="T1_FWDPAN":
            matrix=np.array(fx.historic["alt_diagnostics"]["T1_demanchored_fit"]["affine_map"])
            expect=uv_small@matrix[:,:2].T+matrix[:,2]+off
            pred=fx.rpc_uv(fx.models("affine")[name],fx.sample_xyz)
            assert np.max(np.abs(expect-pred))<1e-6
    me=read_json(out/"pinhole_validation.json")
    for p in me["candidates"]["affine"].values():
        assert p["verification"]["count"]==10000 and p["verification"]["p95_px"]<1.0
    report=read_json(out/"reconstruction_completed.json")
    assert report["epochs"]==["T1","T2"]
    for t in ("T1","T2"):
        scene=read_json(out/f"reconstruction/independent_change/{t}/prepare/scene.json")
        for view in scene["views"]:
            expected_params=me["candidates"]["affine"][view["name"]]["params"]
            assert np.array_equal(view["rpc_fit"]["params"],expected_params)
        rr=read_json(out/f"reconstruction/independent_change/{t}/static_report.json")
        assert rr["iterations"]==1500
    z=read_json(out/"z_metrics.json")
    original=v3["vertical_independent_change_at_common_grid"]
    before=z["v3_all_eligible"]
    assert before["valid_pixels"]==original["N"]
    np.testing.assert_allclose([before["median_m"],before["nmad_m"],before["p95_abs_m"]],
                               [original["median_T2_minus_T1_m"],original["NMAD_m"],original["p95_abs_m"]])
    fig=out/"stage1_repaired_acceptance.png"
    with Image.open(fig) as pic:
        size=pic.size
        pic.verify()
    save_json(out/"verification.json",dict(
        baseline_files_verified=len(expected),baseline_git_commit=m["git_commit"],
        all_31_source_rows_unchanged=True,holdout_points=18,
        exact_transferred_rpc_max_axis_error_source_px=max_raw_conversion,
        figure_verified_wh=list(size),camera_bundle_and_1500_step_models_verified=True))
    print("Verified frozen outputs, 31 fixed source observations, 4 pinhole gates, both model runs and PNG.")

if __name__=="__main__":
    audit(*(Path(v) for v in sys.argv[1:]))
