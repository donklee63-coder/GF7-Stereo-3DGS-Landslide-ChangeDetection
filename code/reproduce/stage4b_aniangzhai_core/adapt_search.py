import sys,json
from pathlib import Path
repo,out=map(Path,sys.argv[1:])
old=repo/"outputs/stage4_real_change_detection_2026-11-29"
p=json.loads((old/"preregistered_protocol.json").read_text(encoding="utf-8"))
p.update(id="stage4b-migrated-aniangzhai-01",requested_directory_date="2026-11-30")
p["masks"].update(use_frozen_common_high_observability=False,shadow="Migrate sun-angle model with per-epoch DEM lookup shift, 1 km horizon, raw PAN DN gates and MUX spectral masks")
p["radiometry"]["final_scale"]="migrated T2 source crop 2nd to 98th percentiles and clip 0-1"
p["control"].update(source="reviewed stable-appearing feature neighborhoods spatially disjoint from radiometric fits; 58m disks clipped by block, 30m exclusions around published terrain context, clear and <=25 degree slope",
    min_valid_image_control_pixels_per_view=100,
    spatial_partition="Eligible blocks after the fixed <=25 degree, coverage, mask and pixel count rules alternate in numerical order between calibration and holdout. Both roles must be represented to apply the empirical threshold.",
    threshold="Maximum nonnegative best-over-six two-view bottleneck score on calibration blocks. Strictly greater to pass with positive gain in both views. With fewer than two eligible blocks, leave uncalibrated.",
    block_label_scope="visually identified local stable-appearing features with independent scene geography; no survey stability labels")
p["evidence"].update(minimum_peak_separation_m=80, maximum_top_candidates=6)
(out/"preregistered_protocol.json").write_text(json.dumps(p,indent=2,ensure_ascii=False),encoding="utf-8")
source=(Path(__file__).resolve().parents[1]/"stage4_real_change_detection/run.py").read_text(encoding="utf-8")
start=source.index("    s2=repo/")
end=source.index("    assert bundle.state.count")
source=source[:start]+'''    s2=repo/"outputs/stage2_single_epoch_audit_2026-11-29"
    bpath=out/"camera_bundle_4b.json"
    b=read(bpath)
    frozen=read(s2/"stage1_planimetric_freeze_manifest.json")["files"]
    assert sha(s2/"camera_bundle_aligned.json")==frozen["camera_bundle_aligned.json"]==b["migrated_from_sha256"]
    rbase=out/"reconstruction"
    device=torch.device("cuda")
    if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    options={"run_config":"run_config.json","prepared_scene":"prepare/scene.json",
        "prepared_dataset":"prepare/dataset.npz","checkpoint":"shared_final.pt",
        "observability_mask":str(out/"migrated_observability_mask.tif"), "patch":{"radius_m":p["candidate"]["radius_m"]}}
    bundle=sens.load_run(rbase,options,device)
    np.testing.assert_allclose(bundle.scene["aoi"]["bounds_utm"],b["bounds_utm"],atol=1e-6,rtol=0)
'''+source[end:]
source=source.replace("    fits&=(ex**2+nor**2)>150**2\n","")
source=source.replace('s2/f"aligned_orthos/T1_{look}PAN.tif"', 'out/f"aligned_orthos/T1_{look}PAN.tif"')
source=source.replace('frozen[f"aligned_orthos/T1_{look}PAN.tif"]','sha(out/f"aligned_orthos/T1_{look}PAN.tif")')
source=source.replace('"real Stage2 prepared views in E15 adapter dataset, same T2 aligned pinholes"','"new Static preparation of the real T2 source views, from migrated v3 corrected pinholes"')
source=source.replace("    tr={0:0}\n","")
source=source.replace("        def evaluate(item,control=False):","        support_ledger=[]\n        def evaluate(item,control=False):")
source=source.replace('''            if ng<maxs["min_gaussians"]:return None''','''            if ng<maxs["min_gaussians"]:
                if control:
                    support_ledger.append(dict(center=i,block=cb,FWD_pixels=None,BWD_pixels=None,eligible=False,reason="gaussians"))
                return None''')
source=source.replace('''            if min(num)<(12 if control else 25):return None''','''            minimum=(p["control"]["min_valid_image_control_pixels_per_view"] if control else maxs["min_valid_image_pixels_per_view"])
            if control:
                support_ledger.append(dict(center=i,block=cb,FWD_pixels=num[0],BWD_pixels=num[1],
                    eligible=min(num)>=minimum,reason="" if min(num)>=minimum else "fewer_than_100_pixels_in_one_or_both_views"))
            if min(num)<minimum:return None''')
source=source.replace('        if len(groups)<2:raise RuntimeError(f"Too few controls for independent spatial split: {groups}")\n','')
source=source.replace('        threshold=max(0.,max(peaks[k]["min_relative_gain"] for k in calib))','''        calibration_estimate=max([0.]+[peaks[k]["min_relative_gain"] for k in calib]) if calib else None
        threshold=calibration_estimate if held else None''')
source=source.replace('reported=bool(r["min_relative_gain"]>threshold)','reported=threshold is not None and bool(r["min_relative_gain"]>threshold)')
source=source.replace('        writecsv(out/"control_scores.csv",controls)','        writecsv(out/"control_support_ledger.csv",support_ledger)\n        writecsv(out/"control_scores.csv",controls)')
source=source.replace('''save(d,{"relative_threshold":threshold,"calibration_block_ids":sorted(calib),''','''save(d,{"relative_threshold":threshold,"provisional_calibration_estimate":calibration_estimate,
                "eligible_control_centers":sum(q["eligible"] for q in support_ledger),
                "excluded_control_centers":sum(not q["eligible"] for q in support_ledger),
                "source_view_pixel_floor":p["control"]["min_valid_image_control_pixels_per_view"],
                "calibration_block_ids":sorted(calib),''')
source=source.replace('sum(peaks[k]["min_relative_gain"]>threshold for k in held)','None if threshold is None else sum(peaks[k]["min_relative_gain"]>threshold for k in held)')
source=source.replace('        rows=[]\n        for p0 in points:', '        rows=[]\n        for j,p0 in enumerate(points):\n            if j%250==0:print("Full-area search",j,"/",len(points),flush=True)')
source=source.replace('    per=[]\n    for i,center', '    per=[]\n    by_id={}\n    for row_item in rows:\n        if row_item["height_m"]!=0:by_id.setdefault(row_item["center_id"],[]).append(row_item)\n    near=ndimage.distance_transform_edt(~occup,sampling=px)\n    for i,center')
source=source.replace('        rr=[r for r in rows if r["center_id"]==i and r["height_m"]!=0]','        rr=by_id.get(i,[])')
source=source.replace('        near=ndimage.distance_transform_edt(~occup,sampling=px)\n','')
source=source.replace('passed=winner["min_relative_gain"]>threshold','passed=threshold is not None and winner["min_relative_gain"]>threshold')
source=source.replace('    ras(out/"high_confidence_terrain_change.tif",np.where(clear,0.,np.nan))\n','')
search_script = out/"reproduce/search.py"
search_script.parent.mkdir(parents=True, exist_ok=True)
source = source.replace(
    "Path(__file__).resolve().parents[2]",
    repr(str(Path(__file__).resolve().parents[2])),
)
search_script.write_text(source, encoding="utf-8")


