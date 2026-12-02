"""Portable public text digests and read-only, byte-exact full-local verification."""
import csv
import hashlib
import json
from pathlib import Path

# Text hashes refer to Git LF content; local archives and rasters use original bytes.
PUBLIC_TEXT_SHA256 = {
    "stage1_alignment_repair/camera_bundle.json": "ac41307112cfaca32fe44ade180bcf03a584d0c3c1dcfe6c83d1548d42e9e7fc",
    "stage1_alignment_repair/pinhole_validation.json": "de9adc6fbb77c9851d137410ed2a82063b5c829a0e7feee469765fc5e88de81c",
    "stage1_alignment_repair/repaired_tiepoints.csv": "02a0930e7c33914bea89bb5e9e7e88945bae6f4cc0d4eea3af104591d7b0c9ba",
    "stage1_alignment_repair/xy_metrics.json": "a8f6d8ae5b05ed38fc93adb473574bdd0669061df0465b0da12d844fe3547ead",
    "stage1_alignment_repair/z_metrics.json": "32d9792d326f1711964899fa67690da38b2d17fb14f1fbcf1ed576cfe4d06ba4",
    "stage1_cross_epoch_check/camera_verification.json": "dfb60286873c6009e7a0013d44f508b9a723024181d42ebefd505390b1b6c4fa",
    "stage1_cross_epoch_check/metrics.json": "3f728e84826b3907174b15ff9657a02ed9241bb27bc33bead188845e944b5777",
    "stage1_cross_epoch_check/stable_tiepoints.csv": "87e411a809228130bf421df269378f0db2aebcb2264b8fe0d8f9a4caf71bf5cf",
    "stage2_single_epoch_audit/aligned_holdout_tiepoints.csv": "78faed459485bdd1fccb47eeb56c7e687d9b80510a259538ba8db3eb46e7277e",
    "stage2_single_epoch_audit/aligned_holdout_verification.json": "90fc1170233ac334d71e303bc08c61499a9aa84dd4f96a61c4767d55b23d16ac",
    "stage2_single_epoch_audit/camera_bundle_aligned.json": "80a77b97c5ec1d86184de3304f6aab627bce7b7825b447cf23a984c9020c9dc6",
    "stage2_single_epoch_audit/experiment_manifest.json": "fcc074b4d24b78a9634794c8b76e61e582d4b19768b2091899efc61abaa47c0a",
    "stage2_single_epoch_audit/stage1_planimetric_freeze_manifest.json": "be5c6e25cec7744b6bf8b5157ec41ab9aec89f2b7beaba5c9c797020d0d82f3c",
    "stage2_single_epoch_audit/stage2_metrics.json": "03d1b00c0067b2a7c49c771b36a13a39e45f97d9e37971b7e4c3632d0aa00245",
    "stage3_synthetic_detection_limit/all_trials.csv": "9636ee9416ae61734fcf21edc1fc4c8b64e22adff4f0def63bb212fdc011e382",
    "stage3_synthetic_detection_limit/all_trials.json": "7127b9c6fd1cc72ca53c7dd707d5ce99e3d8fc22285a74e078199dbab5d81649",
    "stage3_synthetic_detection_limit/experiment_manifest.json": "1b3a59ce9ba7697a2acadb8e56ade795f1b53a2f081cfab5ad2a8a395123a373",
    "stage3_synthetic_detection_limit/experiment_summary.json": "6f3a9e2a0fca111a7f956ec2fc4fcc6618a92ff4e06fd3d36c87a6e533be9d5d",
    "stage3_synthetic_detection_limit/preregistered_protocol.json": "273efc79bbb6c4152c559f77ab0df540b81a16f952eddfe2d645e40a98d585b5",
    "stage4_real_change_detection/all_candidate_scores.csv": "036e30e63ceb4f3d4e405f9e639f7f2bf8357e088f4245c28fc42fcc297adffa",
    "stage4_real_change_detection/candidate_centers.csv": "628f3f56f27734ab726398905721737493d0fa94ed8739074cf6c8350b2fdf6d",
    "stage4_real_change_detection/control_block_maxima.csv": "73dd774f134f9d1d97a47941b576a6038adad8ae689740336c4f448064ae91b2",
    "stage4_real_change_detection/experiment_manifest.json": "0be01e8f7a693bf9cbfee5a197477751dd28b293f7357770a07c4775c9925d5d",
    "stage4_real_change_detection/preregistered_protocol.json": "ee1f1e0e150b761f07e1c0afcbae4e895163c34badc3c0d6e21402248e0cece2",
    "stage4_real_change_detection/real_calibration_threshold.json": "019f4011af17f9d86f24122a989ade1f3bb1c250f53b57cfd2d22c38049124eb",
    "stage4_real_change_detection/score_support.json": "0f7f4566b3314ade31048805367d27e42ed69430eb4641852d877d08e4842321",
    "stage4_real_change_detection/top_candidate_evidence.csv": "1954bf42bae1a07ea8e25f6b8da3d9cea604215c6654da870d55981e658af6f5",
    "stage4b_aniangzhai_core/alignment_check.json": "754c16f041050248c7bb342d8549cd64330bf961aa8a3573cfb5b631015cfaaa",
    "stage4b_aniangzhai_core/all_candidate_scores.csv": "931e40fbd8991581f461205fb8145a470b968bafd15127e529d97d8dd7f0f96b",
    "stage4b_aniangzhai_core/camera_bundle_4b.json": "102dee6df10008900ca85468b012edcd3fc12ceaae47bd5c992b1d3b729f369e",
    "stage4b_aniangzhai_core/candidate_centers.csv": "853360785bb8af85a29e6c4ec3fdc1fcd4b985cd1692c5eb800630293559ff52",
    "stage4b_aniangzhai_core/control_block_maxima.csv": "8f9a27cff2c9515a1c7a20cd28b8c4dbfc052478780f13c969dbbaa5e2167aa4",
    "stage4b_aniangzhai_core/control_support_ledger.csv": "baeab2dd0362d13e8ebbb66a2373f504b0f0c5eefdfb5078244e9f5dacf415e0",
    "stage4b_aniangzhai_core/experiment_manifest.json": "b1055d2a9a4077c20c93a01cf2061dde7cb6050fb47473a1802c064dc21af895",
    "stage4b_aniangzhai_core/mask_coverage.json": "ab96d5119a7d832d59612ffd5d846c102d4ae8cfd7d0d7b3fb756a16a0a0bb8d",
    "stage4b_aniangzhai_core/preregistered_protocol.json": "c87ac384d12f7f6a2d8b44580587386931075e87e205da4bdd351a1419dd1508",
    "stage4b_aniangzhai_core/real_calibration_threshold.json": "cd77e8339509f2bb1b9e343a75b4cb53c2b503f41d40a354bf37011e403fb4b1",
    "stage4b_aniangzhai_core/screened_candidates_multisource.csv": "d501555b0237a9b05762db4fa00509a2aaf7ceb4d4b73f5a19dff135da0be6c4",
    "stage4b_aniangzhai_core/sentinel_provenance.json": "2d0334ec7bc581aeacf932e3bcaa1410ec1b006fedfb022093b804f33889b553",
    "stage4b_aniangzhai_core/window_coverage.json": "c14221da49913943a2ba6a6fbd5e2793bd8c125d9347e3e6ed367dfb5580518e",
    "stage5_5b_cases.json": "1e3a7fdf2bf603f9d3f086e10736a853b951c65cc4f80a9d28aabffae6c9ac4b"
}

ORIGINAL_RASTERS = {
    "GF7_DLC_E102.1_N30.9_20200321_L1A0000068105-FWDPAN.tiff": "883620e78191f5f1ac06035af719b213b05043327b0b6e82608ea4f9b2161942",
    "GF7_DLC_E102.1_N30.9_20200321_L1A0000068105-BWDPAN.tiff": "28488f36b6bbfa15223d8bbbd21c2241325840ee69c0d7811cfd779a94c7183b",
    "GF7_DLC_E102.1_N30.9_20210110_L1A0000300248-FWDPAN.tiff": "9951593ff228f0844fef8323dc7dc012725f219e2907a15275ca4af9135f64ef",
    "GF7_DLC_E102.1_N30.9_20210110_L1A0000300248-BWDPAN.tiff": "d96a719563796594822e01b77fa94375afbd2777dd4b1f756c63f12f4805a614",
    "T2_tieba_v3_s4net_dsm.tif": "e185f6ca10a4eaf28cd035201bc9d33bc374f6bf0aa013b7ed12ad870e2b5e07"
}

STAGE5B = "stage5b_affine_decoupled_2026-12-02"
STAGE4B = "stage4b_aniangzhai_core_2026-11-30"
STAGE2 = "stage2_single_epoch_audit_2026-11-29"
FINAL_MANIFEST_SHA256 = "de595fb430e1882b257d7f857e6b869d8b843bbe783b9d456257f57992a4c191"


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def public_integrity(data):
    for name, expected in PUBLIC_TEXT_SHA256.items():
        file = data / name
        ensure(file.resolve().is_relative_to(data.resolve()), f"Public file outside evidence directory: {name}")
        content = file.read_bytes().replace(b"\r\n", b"\n")
        ensure(hashlib.sha256(content).hexdigest() == expected, f"Published text checksum mismatch: {name}")
    print(f"Public archive PASS | {len(PUBLIC_TEXT_SHA256)} JSON/CSV files, Git LF text digests")


def byte_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_hash(path, expected):
    ensure(byte_hash(path) == expected, f"SHA-256 mismatch: {path}")


def read_json(path):
    return json.loads(path.read_bytes())


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def local_rasters(root, raw_root):
    outputs = root / "outputs"
    bundle = read_json(outputs / STAGE4B / "camera_bundle_4b.json")
    elevation = read_json(outputs / STAGE2 / "stage2_metrics.json")["references"]
    originals = {}
    for epoch in ("T1", "T2"):
        mux = read_json(outputs / STAGE4B / f"{epoch}_spectral_provenance.json")["image"]
        original = Path(mux["path"])
        product_dir = raw_root / original.parent.name if raw_root else original.parent
        originals[product_dir / original.name] = mux["sha256"]
        for look in ("FWD", "BWD"):
            name = f"{product_dir.name}-{look}PAN.tiff"
            originals[product_dir / name] = ORIGINAL_RASTERS[name]
    for view in bundle["views"].values():
        originals[Path(view["image"])] = view["image_sha256"]
    for ref in ("DEM", "ASP"):
        meta = elevation[ref]
        originals[Path(meta["path"])] = meta["sha256"]
    dsm_name = "T2_tieba_v3_s4net_dsm.tif"
    dsm_path = Path(read_json(outputs / STAGE4B / "multisource_evidence.json")["elevation"]["S4Net"]["path"])
    originals[dsm_path] = ORIGINAL_RASTERS[dsm_name]
    for path, expected in originals.items():
        check_hash(path, expected)
    return len(originals)


def compare_spatial_evidence(root, cases):
    for relative, expected in cases["source_sha256"].items():
        check_hash(root / "outputs" / relative, expected)
    stage5 = root / "outputs/stage5_joint_2d_search_2026-12-02"
    stage5b = root / "outputs" / STAGE5B
    columns = cases["site_columns"]
    sites = {row[0]: dict(zip(columns, row)) for row in cases["sites"]}
    for folder, file, mapping, signed in (
        (stage5, "site_comparison.csv", {"frozen_Z":"s5_frozen", "registered_joint":"s5_joint"}, "fixed_ground_both"),
        (stage5b, "site_metrics.csv", {"translated_joint":"s5b_joint", "prior_Z":"s5b_prior"}, "stereo_agree"),
    ):
        seen = set()
        for record in csv_rows(folder / file):
            if record["role"] != "target" or record["arm"] not in mapping:
                continue
            i = int(record["center_id"])
            arm = mapping[record["arm"]]
            public = sites[i]
            ensure((i, arm) not in seen and public["spatial_block_200m"] == int(record["spatial_block"]) and
                   public[arm+"_cv_pct"] == float(record["cv_min_pct"]) and
                   public[arm+"_alert"] is (record["alert"] == "True") and
                   public[arm+"_stereo"] is (record[signed] == "True"), f"Public/archive mismatch: {arm}/{i}")
            seen.add((i, arm))
        ensure(len(seen) == 2 * len(sites), f"Missing spatial records in {file}")
    for record in csv_rows(stage5b / "orthographic_priors.csv"):
        if record["role"] == "target" and record["split"] == "full":
            ensure(sites[int(record["center_id"])]["accepted_full_prior"] is (record["accepted"] == "True"),
                   "Published ZNCC prior differs from local archive")


def full_local(root, raw_root, data):
    root = root.resolve()
    stage5b = root / "outputs" / STAGE5B
    manifest = stage5b / "experiment_manifest.json"
    check_hash(manifest, FINAL_MANIFEST_SHA256)
    final = read_json(manifest)
    items = final["new_files_sha256"]
    actual = {p.relative_to(stage5b).as_posix() for p in stage5b.rglob("*") if p.is_file()}
    ensure(actual == set(items) | {manifest.name}, "Stage 5B file inventory changed")
    for name, expected in items.items():
        check_hash(stage5b / name, expected)
    snapshot = stage5b / "frozen_inputs_before.json"
    check_hash(snapshot, final["historical_input_snapshot_sha256"])
    frozen = read_json(snapshot)
    files = frozen["files"]
    ensure(len(files) == sum(frozen["counts"].values()) == final["checked_frozen_files"] == 299,
           "Historical freeze count")
    actual = set()
    for directory, count in frozen["counts"].items():
        found = {p.relative_to(root).as_posix() for p in (root / "outputs" / directory).rglob("*") if p.is_file()}
        ensure(len(found) == count, f"Frozen inventory size changed: {directory}")
        actual.update(found)
    ensure(actual == set(files), "Frozen file inventory changed")
    for name, expected in files.items():
        check_hash(root / name, expected)
    for name in ("stage4_real_change_detection_2026-11-29", STAGE4B):
        stage = root / "outputs" / name
        check_hash(stage / "preregistered_protocol.json", read_json(stage / "real_calibration_threshold.json")["protocol_sha256"])
    compare_spatial_evidence(root, read_json(data / "stage5_5b_cases.json"))
    total = local_rasters(root, raw_root)
    print(f"Full-local PASS | {len(files)} historical files + {len(items)} Stage 5B files and its manifest; "
          f"{total} external source rasters including the four original full-scene GF-7 PANs")
