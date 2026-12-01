from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from scipy import ndimage

import satellite_change_recovery as recovery
import satellite_height_sensitivity as sensitivity
import satellite_3dgs_reconstruct as core
import satellite_3dgs_temporal as temporal


def resolve(value: str, base: Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    for key in (
        "output",
        "base_run",
        "observability_mask",
        "stable_prior",
    ):
        config[key] = str(resolve(config[key], base))
    config["_config_path"] = str(path.resolve())
    return config


def load_binary_mask(
    path: Path,
    bounds: tuple[float, float, float, float],
    crs: str,
    size: int,
) -> np.ndarray:
    with rasterio.open(path) as source:
        if source.crs is None:
            raise ValueError(f"Mask has no CRS: {path}")
        destination = np.zeros((size, size), dtype=np.uint8)
        reproject(
            source=rasterio.band(source, 1),
            destination=destination,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=from_bounds(*bounds, size, size),
            dst_crs=crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )
    return destination > 0


def build_candidate_centers(
    mask: np.ndarray,
    bounds: tuple[float, float, float, float],
    grid_size: int,
    minimum_clearance_m: float,
) -> tuple[list[list[float]], int]:
    if mask.ndim != 2 or not mask.any():
        raise ValueError("Candidate mask must be a non-empty 2D raster")
    if grid_size < 3:
        raise ValueError("candidate_grid_size must be at least 3")
    left, bottom, right, top = bounds
    width = right - left
    height = top - bottom
    if width <= 0 or height <= 0:
        raise ValueError("Candidate bounds must have positive extent")
    pixel_width = width / mask.shape[1]
    pixel_height = height / mask.shape[0]
    clearance_px = ndimage.distance_transform_edt(mask)
    clearance_m = clearance_px * 0.5 * (pixel_width + pixel_height)
    xs = -width / 2 + (np.arange(grid_size) + 0.5) * width / grid_size
    ys = height / 2 - (np.arange(grid_size) + 0.5) * height / grid_size
    center_x = 0.5 * (left + right)
    center_y = 0.5 * (bottom + top)
    centers = []
    for y in ys:
        source_row = min(
            mask.shape[0] - 1,
            max(
                0,
                int(np.floor((top - (center_y + y)) / height * mask.shape[0])),
            ),
        )
        for x in xs:
            source_col = min(
                mask.shape[1] - 1,
                max(
                    0,
                    int(np.floor(((center_x + x) - left) / width * mask.shape[1])),
                ),
            )
            if clearance_m[source_row, source_col] >= minimum_clearance_m:
                centers.append([float(x), float(y)])
    return centers, grid_size * grid_size


def world_disk_mask(
    center_local: list[float] | np.ndarray,
    radius_m: float,
    bounds: tuple[float, float, float, float],
    size: int,
) -> np.ndarray:
    left, bottom, right, top = bounds
    xs = left + (np.arange(size) + 0.5) / size * (right - left)
    ys = top - (np.arange(size) + 0.5) / size * (top - bottom)
    center_x = 0.5 * (left + right) + float(center_local[0])
    center_y = 0.5 * (bottom + top) + float(center_local[1])
    return (
        (xs[None, :] - center_x) ** 2 + (ys[:, None] - center_y) ** 2
        <= float(radius_m) ** 2
    )


def centered_disk_field(
    center_local: list[float] | np.ndarray,
    radius_m: float,
    offset_m: float,
    grid_size: int,
    half_size_m: float,
    device: torch.device,
) -> torch.Tensor:
    axis = torch.linspace(-1.0, 1.0, grid_size, device=device)
    x = axis[:, None] * half_size_m
    y = -axis[None, :] * half_size_m
    center_x = float(center_local[0])
    center_y = float(center_local[1])
    inside = (x - center_x).square() + (y - center_y).square() <= radius_m**2
    return (inside.to(dtype=torch.float32) * float(offset_m))[None]


def score_change_field(
    bundle: sensitivity.SensitivityBundle,
    change_field: torch.Tensor,
    synthetic_targets: list[torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    epoch = recovery.t2_epoch(bundle)
    epoch_index = bundle.epoch_to_index[epoch]
    means = temporal._epoch_means(
        bundle.state,
        epoch,
        bundle.base_epoch,
        bundle.epoch_to_index,
        change_field,
        float(bundle.config["aoi"]["half_size_m"]),
    )
    background = torch.tensor(
        bundle.config["outputs"]["background"],
        dtype=torch.float32,
        device=bundle.device,
    )
    losses = []
    l1_values = []
    ssim_values = []
    for target_position, (index, view) in enumerate(sensitivity.t2_views(bundle)):
        source_colors = temporal._source_colors(
            bundle.state,
            epoch_index,
            means,
            bundle.appearance_mode,
            bundle.epoch_colors,
            bundle.epoch_color_grids,
            float(bundle.config["aoi"]["half_size_m"]),
        )
        colors = temporal._effective_colors(
            source_colors,
            index,
            bundle.epoch_gain,
            bundle.epoch_bias,
            bundle.camera_gain,
            bundle.camera_bias,
            epoch_index,
        )
        height, width = view.target.shape[:2]
        prediction, _, _ = temporal._render_epoch_view(
            bundle.state,
            means,
            colors,
            view,
            width,
            height,
            background,
        )
        target = synthetic_targets[target_position]
        mask = bundle.masks[index]
        valid = mask[None].expand_as(prediction)
        l1 = torch.abs(prediction - target)[valid].mean()
        dssim = 1.0 - core.ssim_map(prediction, target)[:, mask].mean()
        losses.append(l1 + 0.18 * dssim)
        l1_values.append(l1)
        ssim_values.append(1.0 - dssim)
    return (
        torch.stack(losses).mean(),
        {
            "l1": float(torch.stack(l1_values).mean().detach().item()),
            "ssim": float(torch.stack(ssim_values).mean().detach().item()),
        },
    )


def image_visibility_metrics(
    target_images: list[torch.Tensor],
    baseline_images: list[torch.Tensor],
    masks: list[torch.Tensor],
) -> dict[str, Any]:
    if len(target_images) != len(baseline_images) or len(target_images) != len(masks):
        raise ValueError("Target, baseline and mask counts must match")
    rows = []
    for target, baseline, mask in zip(target_images, baseline_images, masks):
        difference = torch.abs(target - baseline).mean(dim=0)
        values = difference[mask].detach().cpu().numpy()
        if values.size == 0:
            raise ValueError("Visibility mask contains no pixels")
        rows.append(
            {
                "valid_pixels": int(values.size),
                "mean_abs_difference": float(np.mean(values)),
                "p95_abs_difference": float(np.percentile(values, 95)),
                "max_abs_difference": float(np.max(values)),
                "fraction_gt_1e4": float(np.mean(values > 1e-4)),
                "fraction_gt_1e3": float(np.mean(values > 1e-3)),
            }
        )
    return {
        "views": rows,
        "mean_fraction_gt_1e4": float(
            np.mean([row["fraction_gt_1e4"] for row in rows])
        ),
        "mean_fraction_gt_1e3": float(
            np.mean([row["fraction_gt_1e3"] for row in rows])
        ),
    }


def score_candidate(
    zero_loss: float,
    best_loss: float,
    best_center: list[float],
    best_offset: float,
    truth_center: list[float],
    truth_offset: float,
    radius_m: float,
    bounds: tuple[float, float, float, float],
    output_size: int,
    stable_mask: np.ndarray,
    config: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    best_center_array = np.asarray(best_center, dtype=np.float64)
    truth_center_array = np.asarray(truth_center, dtype=np.float64)
    center_error = float(np.linalg.norm(best_center_array - truth_center_array))
    candidate_mask = world_disk_mask(
        best_center_array,
        radius_m,
        bounds,
        output_size,
    )
    truth_mask = world_disk_mask(
        truth_center_array,
        radius_m,
        bounds,
        output_size,
    )
    truth_buffer_m = float(config.get("stable_truth_buffer_m", 0.0))
    excluded_truth_mask = world_disk_mask(
        truth_center_array,
        radius_m + truth_buffer_m,
        bounds,
        output_size,
    )
    intersection = candidate_mask & truth_mask
    union = candidate_mask | truth_mask
    patch_iou = float(intersection.sum() / max(union.sum(), 1))
    stable_fraction = float(
        (candidate_mask & stable_mask).sum() / max(candidate_mask.sum(), 1)
    )
    stable_outside_truth = float(
        (candidate_mask & ~excluded_truth_mask & stable_mask).sum()
        / max((candidate_mask & ~excluded_truth_mask).sum(), 1)
    )
    metrics = {
        "zero_loss": float(zero_loss),
        "best_loss": float(best_loss),
        "loss_improvement": float(zero_loss - best_loss),
        "best_center_local_m": best_center,
        "truth_center_local_m": truth_center,
        "center_error_m": center_error,
        "best_offset_m": float(best_offset),
        "truth_offset_m": float(truth_offset),
        "offset_error_m": float(abs(best_offset - truth_offset)),
        "sign_correct": bool(best_offset * truth_offset > 0.0),
        "patch_iou": patch_iou,
        "stable_fraction": stable_fraction,
        "stable_outside_truth_fraction": stable_outside_truth,
        "stable_truth_buffer_m": truth_buffer_m,
    }
    gate = config["gate"]
    stable_gate_value = (
        stable_outside_truth
        if config.get("stable_gate_mode") == "outside_truth_buffer"
        else stable_fraction
    )
    metrics["gate_pass"] = bool(
        metrics["loss_improvement"] > 0.0
        and center_error <= float(gate["maximum_center_error_m"])
        and metrics["sign_correct"]
        and metrics["offset_error_m"]
        <= float(gate["maximum_offset_error_m"])
        and patch_iou >= float(gate["minimum_patch_iou"])
        and stable_gate_value <= float(gate["maximum_stable_fraction"])
    )
    return metrics, candidate_mask, truth_mask


def save_overview(
    path: Path,
    truth_mask: np.ndarray,
    candidate_mask: np.ndarray,
    search_rows: list[dict[str, Any]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    axes[0].imshow(truth_mask, cmap="gray")
    axes[0].set_title("Known truth patch")
    axes[1].imshow(candidate_mask, cmap="gray")
    axes[1].set_title("Best searched patch")
    for axis in axes:
        axis.axis("off")
    points = np.asarray([row["center_local_m"] for row in search_rows[:200]])
    losses = np.asarray([row["loss"] for row in search_rows[:200]])
    if len(points):
        inset = axes[1].inset_axes([0.02, 0.02, 0.34, 0.30])
        inset.scatter(losses, points[:, 1], s=4, alpha=0.5)
        inset.set_xlabel("loss", fontsize=6)
        inset.set_ylabel("candidate y", fontsize=6)
        inset.tick_params(labelsize=5)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(config_path: Path, force: bool = False) -> dict[str, Any]:
    config = load_config(config_path)
    output_root = Path(config["output"])
    if output_root.exists() and any(output_root.iterdir()) and not force:
        raise FileExistsError(f"Output directory is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(config.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    bundle_config = dict(config)
    bundle_config["patch"] = {"radius_m": float(config["patch"]["radius_m"])}
    bundle = sensitivity.load_run(
        Path(config["base_run"]),
        bundle_config,
        device,
    )
    bounds = tuple(float(value) for value in bundle.scene["aoi"]["bounds_utm"])
    crs = str(bundle.scene["aoi"]["utm_crs"])
    output_size = int(bundle.config["outputs"]["heightmap_size"])
    observability = load_binary_mask(
        Path(config["observability_mask"]),
        bounds,
        crs,
        output_size,
    )
    stable_mask = load_binary_mask(
        Path(config["stable_prior"]),
        bounds,
        crs,
        output_size,
    )
    centers, grid_capacity = build_candidate_centers(
        observability,
        bounds,
        int(config["candidate_grid_size"]),
        float(config["minimum_observability_clearance_m"]),
    )
    if not centers:
        raise ValueError("No candidate centers satisfy the observability constraint")
    with torch.no_grad():
        bundle.change_params.zero_()
    offsets = [float(value) for value in config["candidate_offsets_m"]]
    candidate_rendering = str(
        config.get("candidate_rendering", "local_gaussian_mask")
    )
    if candidate_rendering not in {"local_gaussian_mask", "change_field"}:
        raise ValueError(f"Unsupported candidate_rendering: {candidate_rendering}")
    radius_m = float(config["patch"]["radius_m"])
    truth_centers = config.get("truth_centers_local_m")
    if not truth_centers:
        truth_centers = [
            {
                "id": "C1",
                "center_local_m": bundle.patch_center_local.tolist(),
            }
        ]
    t2_views = sensitivity.t2_views(bundle)
    truth_results = []
    for truth_location in truth_centers:
        truth_center = [
            float(value) for value in truth_location["center_local_m"]
        ]
        bundle.patch_center_local = np.asarray(truth_center, dtype=np.float32)
        for truth_offset in config["signed_changes_m"]:
            truth_offset = float(truth_offset)
            location_id = str(truth_location["id"])
            run_name = (
                f"{location_id}_truth_"
                f"{'plus' if truth_offset > 0 else 'minus'}"
                f"{abs(truth_offset):g}m"
            )
            run_root = output_root / run_name
            run_root.mkdir(parents=True, exist_ok=True)
            truth = recovery.truth_field(
                bundle,
                radius_m,
                truth_offset,
                int(config["change_grid_size"]),
                center_local=truth_center,
            )
            synthetic_targets = recovery.render_synthetic_targets(bundle, truth)
            zero_field = torch.zeros(
                (
                    1,
                    int(config["change_grid_size"]),
                    int(config["change_grid_size"]),
                ),
                dtype=torch.float32,
                device=device,
            )
            with torch.no_grad():
                _, zero_images, _ = recovery.render_t2_views(
                    bundle,
                    zero_field,
                    with_grad=False,
                )
            visibility = image_visibility_metrics(
                synthetic_targets,
                zero_images,
                [bundle.masks[index] for index, _ in t2_views],
            )
            for target_position, (index, view) in enumerate(t2_views):
                bundle.targets[index] = synthetic_targets[target_position]
                recovery.save_rgb_tensor(
                    run_root / f"synthetic_target_{view.spec.name}.png",
                    synthetic_targets[target_position],
                )
            with torch.no_grad():
                if candidate_rendering == "change_field":
                    zero_loss, zero_diagnostics = score_change_field(
                        bundle,
                        zero_field,
                        synthetic_targets,
                    )
                else:
                    zero_loss, zero_diagnostics = sensitivity.render_t2_loss(
                        bundle,
                        torch.tensor(0.0, dtype=torch.float32, device=device),
                        None,
                    )
            rows = []
            with torch.no_grad():
                for center in centers:
                    bundle.patch_center_local = np.asarray(center, dtype=np.float32)
                    local_mask = sensitivity.patch_mask(bundle)
                    gaussian_count = int(local_mask.sum().item())
                    if gaussian_count < int(config["minimum_patch_gaussian_count"]):
                        continue
                    for offset in offsets:
                        if candidate_rendering == "change_field":
                            field = centered_disk_field(
                                center,
                                radius_m,
                                offset,
                                int(config["change_grid_size"]),
                                float(bundle.config["aoi"]["half_size_m"]),
                                device,
                            )
                            loss, diagnostics = score_change_field(
                                bundle,
                                field,
                                synthetic_targets,
                            )
                        else:
                            loss, diagnostics = sensitivity.render_t2_loss(
                                bundle,
                                torch.tensor(
                                    offset,
                                    dtype=torch.float32,
                                    device=device,
                                ),
                                local_mask,
                            )
                        rows.append(
                            {
                                "center_local_m": center,
                                "offset_m": offset,
                                "gaussian_count": gaussian_count,
                                "loss": float(loss.item()),
                                "l1": diagnostics["l1"],
                                "ssim": diagnostics["ssim"],
                            }
                        )
            if not rows:
                raise RuntimeError(f"No candidate patches were evaluated for {run_name}")
            rows.sort(key=lambda row: row["loss"])
            best = rows[0]
            metrics, candidate_mask, truth_mask_grid = score_candidate(
                float(zero_loss.item()),
                float(best["loss"]),
                best["center_local_m"],
                float(best["offset_m"]),
                truth_center,
                truth_offset,
                radius_m,
                bounds,
                output_size,
                stable_mask,
                config,
            )
            metrics["zero_diagnostics"] = zero_diagnostics
            metrics["target_visibility"] = visibility
            metrics["evaluated_candidates"] = len(rows)
            temporal._write_geotiff(
                run_root / "best_candidate_mask.tif",
                candidate_mask.astype(np.uint8) * 255,
                bounds,
                crs,
                np.uint8,
                None,
            )
            temporal._write_geotiff(
                run_root / "truth_mask.tif",
                truth_mask_grid.astype(np.uint8) * 255,
                bounds,
                crs,
                np.uint8,
                None,
            )
            save_overview(
                run_root / "candidate_overview.png",
                truth_mask_grid,
                candidate_mask,
                rows,
            )
            run_report = {
                "name": run_name,
                "location_id": location_id,
                "truth_center_local_m": truth_center,
                "truth_offset_m": truth_offset,
                "metrics": metrics,
                "top_candidates": rows[: int(config["top_k"])],
            }
            (run_root / "candidate_search_report.json").write_text(
                json.dumps(run_report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            truth_results.append(run_report)
    all_passed = all(
        result["metrics"]["gate_pass"] for result in truth_results
    )
    report = {
        "schema": "gf7-candidate-change-search/v1",
        "experiment_id": "E11-candidate-local-recovery",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
        },
        "base_run": config["base_run"],
        "candidate_space": {
            "grid_capacity": grid_capacity,
            "evaluated_centers": len(centers),
            "observed_fraction": float(observability.mean()),
            "minimum_observability_clearance_m": float(
                config["minimum_observability_clearance_m"]
            ),
            "offsets_m": offsets,
            "patch_radius_m": radius_m,
            "candidate_rendering": candidate_rendering,
        },
        "truth_locations": truth_centers,
        "results": truth_results,
        "gate": {
            **config["gate"],
            "all_truth_signs_pass": all_passed,
        },
        "limitations": [
            "Synthetic targets and candidate scoring use the same renderer family.",
            "Candidate centers are a regular high-observability grid, not a learned detector.",
            "The truth patch is a sharp 10 m disk plateau rather than observed terrain deformation.",
            "This positive control does not estimate real-world change accuracy.",
            "A stable weak prior can overlap the synthetic truth patch and must not be treated as independent ground truth.",
        ],
    }
    report_path = output_root / "candidate_search_overall_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    files = []
    for path in sorted(output_root.rglob("*")):
        if path.is_file() and path.name != "candidate_search_manifest.json":
            files.append(
                {
                    "path": path.relative_to(output_root).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    digest = hashlib.sha256()
    for item in files:
        digest.update(item["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(item["size_bytes"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(item["sha256"].encode("ascii"))
        digest.update(b"\n")
    manifest = {
        "schema": "gf7-candidate-search-manifest/v1",
        "file_count": len(files),
        "total_bytes": sum(item["size_bytes"] for item in files),
        "tree_sha256": digest.hexdigest(),
        "files": files,
    }
    (output_root / "candidate_search_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "gate": report["gate"],
                "results": [
                    {
                        "name": result["name"],
                        "pass": result["metrics"]["gate_pass"],
                        "loss_improvement": result["metrics"]["loss_improvement"],
                        "center_error_m": result["metrics"]["center_error_m"],
                        "offset_m": result["metrics"]["best_offset_m"],
                    }
                    for result in truth_results
                ],
                "manifest": manifest,
            },
            indent=2,
        )
    )
    return report


def verify_manifest(path: Path) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent
    failures = []
    for item in manifest["files"]:
        current = root / item["path"]
        if not current.exists():
            failures.append(f"missing: {item['path']}")
        elif sha256_file(current) != item["sha256"]:
            failures.append(f"changed: {item['path']}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(json.dumps({"status": "verified", **manifest}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search candidate local height patches against known synthetic changes."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("create")
    create.add_argument("--config", type=Path, required=True)
    create.add_argument("--force", action="store_true")
    verify = subparsers.add_parser("verify")
    verify.add_argument("manifest", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "create":
        run(args.config.resolve(), args.force)
    else:
        verify_manifest(args.manifest.resolve())


if __name__ == "__main__":
    main()
