"""Recompute the public evidence checks using only Python's standard library."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "data_lightweight"


def read_json(file):
    return json.loads(file.read_bytes())


def read_csv(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, label):
    if not condition:
        raise ValueError(label)


def features(file):
    collection = read_json(file)
    require(collection["type"] == "FeatureCollection", file.name)
    return collection["features"]


def verify_geometry():
    original = DATA / "stage1_cross_epoch_check"
    repaired = DATA / "stage1_alignment_repair"
    aligned = DATA / "stage2_single_epoch_audit"
    fixed = read_csv(original / "stable_tiepoints.csv")
    measured = read_csv(aligned / "aligned_holdout_tiepoints.csv")
    keys = ("view", "id", "split", "block")
    require(len(fixed) == len(measured) == 31, "stage 1: expected 31 ties")
    require({tuple(row[key] for key in keys) for row in fixed} ==
            {tuple(row[key] for key in keys) for row in measured}, "stage 1: tie identities changed")
    bundle = read_json(aligned / "camera_bundle_aligned.json")
    p95 = [view["comparison_to_composed_rpc"]["p95_px"] for view in bundle["views"].values()]
    fit = read_json(repaired / "pinhole_validation.json")["candidates"]["affine"]
    require(len(p95) == len(fit) == 4 and max(p95) < 0.36, "stage 1: four-view pinhole P95")
    require(math.isclose(max(p95), max(view["verification"]["p95_px"] for view in fit.values())),
            "stage 1: inconsistent camera P95 values")
    expected = read_json(aligned / "aligned_holdout_verification.json")["alignment_without_post_warp"]
    rmses = {}
    for view in ("FWD", "BWD"):
        sample = [row for row in measured if row["view"] == view and row["split"] == "holdout"]
        squared = [float(row["dE"]) ** 2 + float(row["dN"]) ** 2 for row in sample]
        rmse = math.sqrt(math.fsum(squared) / len(squared))
        require(len(sample) == expected[view]["n"] and math.isclose(rmse, expected[view]["rmse"]),
                f"stage 1: {view} holdout RMSE mismatch")
        rmses[view] = rmse
    require(f"{rmses['FWD']:.2f}" == "14.37" and f"{rmses['BWD']:.2f}" == "10.48",
            "stage 1: README holdout figures")
    print(f"Stage 1: 31 ties, {max(p95):.3f} px max pinhole P95, "
          f"holdout RMSE {rmses['FWD']:.2f}/{rmses['BWD']:.2f} m (FWD/BWD)")


def verify_single_epoch():
    stage = DATA / "stage2_single_epoch_audit"
    metrics = read_json(stage / "stage2_metrics.json")
    static, dynamic = (metrics["rendering"][mode] for mode in ("static", "dynamic"))
    support = metrics["elevation"]["DEM"]["common_occupied_support"]["all"]
    maes = [support[mode]["mae_m"] for mode in ("static", "dynamic")]
    gains = [dynamic["fit_metrics"][view]["masked_psnr_db"] - static["fit_metrics"][view]["masked_psnr_db"]
             for view in ("view0", "view1")]
    require((static["gaussian_count"], dynamic["gaussian_count"]) == (200_000, 399_999),
            "stage 2: Gaussian counts")
    require(support["static"]["n"] == support["dynamic"]["n"] == metrics["common_pixels_static_dynamic"] == 103_649,
            "stage 2: common support size")
    require([f"{mae:.2f}" for mae in maes] == ["2.08", "2.86"], "stage 2: README DEM MAEs")
    require([f"{gain:.2f}" for gain in gains] == ["8.13", "8.20"], "stage 2: README PSNR gains")
    print(f"Stage 2: 200,000/399,999 Gaussians, masked PSNR gains {gains[0]:.2f}/{gains[1]:.2f} dB, "
          f"common-cell DEM MAE {maes[0]:.2f}/{maes[1]:.2f} m")


def verify_synthetic():
    stage = DATA / "stage3_synthetic_detection_limit"
    protocol = read_json(stage / "preregistered_protocol.json")
    trials = read_csv(stage / "all_trials.csv")
    mirror = read_json(stage / "all_trials.json")
    require(len(trials) == len(mirror) == len({row["case_id"] for row in trials}) == 91,
            "stage 3: trial count or duplicated CSV identifiers")
    require({row["case_id"] for row in mirror} == {row["case_id"] for row in trials}, "stage 3: CSV/JSON trial IDs")
    require(protocol["geometry"]["radius_m"] == 40, "stage 3: patch radius")
    controls = [row for row in trials if float(row["truth_m"]) == 0 and row["trial_type"] != "exact"]
    false_positives = sum(row["false_positive"] == "True" for row in controls)
    require(len(controls) == 60 and false_positives == 0, "stage 3: perturbed zero-change controls")
    exact = [row for row in trials if row["trial_type"] == "exact"]
    require(len(exact) == 1 and exact[0]["false_positive"] == "False", "stage 3: exact zero case")
    levels = {}
    for row in trials:
        if row["group"] == "C":
            amplitude = abs(float(row["truth_m"]))
            levels.setdefault(amplitude, []).append(row["registered_recovery_gate"] == "True")
    require(sorted(levels) == [2.0, 5.0, 10.0] and all(len(votes) == 6 and all(votes) for votes in levels.values()),
            "stage 3: registered recovery at each on-grid amplitude")
    mdl = min(levels)
    expected = read_json(stage / "experiment_summary.json")["MDL"]["passes_registered_joint_mdl_m"]
    require(mdl == expected == 2, "stage 3: minimum tested detectable amplitude")
    print(f"Stage 3: {len(trials)} trials, {false_positives}/{len(controls)} perturbed controls flagged, "
          f"synthetic MDL {mdl:g} m at 40 m radius")


def verify_real_window(stage):
    calibration = read_json(stage / "real_calibration_threshold.json")
    blocks = read_csv(stage / "control_block_maxima.csv")
    centers = read_csv(stage / "candidate_centers.csv")
    protocol = (stage / "preregistered_protocol.json").read_bytes()
    require(hashlib.sha256(protocol).hexdigest() == calibration["protocol_sha256"],
            f"{stage.name}: preregistration checksum")
    by_role = {role: {int(row["control_block"]): float(row["min_relative_gain"])
                      for row in blocks if row["role"] == role}
               for role in ("calibration", "heldout_check")}
    require(set(by_role["calibration"]) == set(calibration["calibration_block_ids"]) and
            set(by_role["heldout_check"]) == set(calibration["heldout_block_ids"]) and
            by_role["calibration"].keys().isdisjoint(by_role["heldout_check"]),
            f"{stage.name}: stable block split")
    threshold = max(0.0, *by_role["calibration"].values())
    hits = sum(score > threshold for score in by_role["heldout_check"].values())
    require(math.isclose(threshold, calibration["relative_threshold"]) and
            hits == calibration["heldout_blocks_with_false_alert"] == 0,
            f"{stage.name}: calibration or holdout rule")
    screened = {}
    for row in centers:
        score = min(float(row["FWD_relative_gain"]), float(row["BWD_relative_gain"]))
        require(math.isclose(score, float(row["min_relative_gain"])), f"{stage.name}: bottleneck score")
        require((score > threshold) == (row["passes_two_view_threshold"] == "True"),
                f"{stage.name}: screening flag at center {row['center_id']}")
        if score > threshold:
            screened[int(row["center_id"])] = row
    return len(centers), threshold, screened


def verify_real():
    original = DATA / "stage4_real_change_detection"
    migrated = DATA / "stage4b_aniangzhai_core"
    n_original, threshold_original, screened_original = verify_real_window(original)
    n_migrated, threshold_migrated, screened_migrated = verify_real_window(migrated)
    require((n_original, len(screened_original)) == (56, 0), "stage 4: original window center counts")
    require((n_migrated, len(screened_migrated)) == (234, 12), "stage 4B: migrated window center counts")
    require(f"{threshold_original:.3%}" == "9.246%" and f"{threshold_migrated:.4%}" == "0.1237%",
            "stage 4: README thresholds")
    require(not features(original / "high_confidence_terrain_change.geojson") and
            not features(migrated / "validated_high_confidence_patches.geojson"),
            "stage 4: independently confirmed patch count")
    patches = features(migrated / "screened_candidate_patches.geojson")
    members = [(center, feature["properties"]["group"]) for feature in patches
               for center in feature["properties"]["centers"]]
    table = read_csv(migrated / "screened_candidates_multisource.csv")
    manifest = read_json(migrated / "experiment_manifest.json")
    require(len(members) == len(table) == manifest["screened_centers"] == 12 and
            len(patches) == manifest["screened_patches"] == 8 and manifest["independently_confirmed_groups"] == 0,
            "stage 4B: published center and patch counts")
    require(set(members) == {(int(row["center_id"]), int(row["group"])) for row in table} and
            set(screened_migrated) == {center for center, _ in members}, "stage 4B: CSV/GeoJSON membership")
    controls = read_csv(migrated / "control_support_ledger.csv")
    require(len(controls) == 45 and sum(row["eligible"] == "True" for row in controls) == 20,
            "stage 4B: control support ledger")
    print(f"Stage 4: 0/56 screened at {threshold_original:.3%}. "
          f"Stage 4B: 12/234 screened at {threshold_migrated:.4%}, 8 candidate patches, 0 independently confirmed.")


def main():
    try:
        verify_geometry()
        verify_single_epoch()
        verify_synthetic()
        verify_real()
    except (OSError, KeyError, ValueError) as error:
        print(f"Lightweight verification failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
