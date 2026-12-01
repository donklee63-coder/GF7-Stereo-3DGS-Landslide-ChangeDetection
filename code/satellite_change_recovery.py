from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
    for key in ("output", "base_run", "observability_mask", "stable_prior"):
        config[key] = str(resolve(config[key], base))
    config["_config_path"] = str(path.resolve())
    return config


def truth_field(
    bundle: sensitivity.SensitivityBundle,
    radius_m: float,
    signed_change_m: float,
    grid_size: int,
    center_local: list[float] | np.ndarray | None = None,
) -> torch.Tensor:
    half_size = float(bundle.config["aoi"]["half_size_m"])
    axis = torch.linspace(-1.0, 1.0, grid_size, device=bundle.device)
    x = axis[:, None] * half_size
    y = -axis[None, :] * half_size
    selected_center = (
        bundle.patch_center_local if center_local is None else center_local
    )
    center_x = float(selected_center[0])
    center_y = float(selected_center[1])
    inside = (x - center_x).square() + (y - center_y).square() <= radius_m**2
    return (inside.to(dtype=torch.float32) * float(signed_change_m))[None]


def t2_epoch(bundle: sensitivity.SensitivityBundle) -> str:
    epochs = {view.spec.epoch for _, view in sensitivity.t2_views(bundle)}
    if len(epochs) != 1:
        raise ValueError(f"Expected one target epoch, found {sorted(epochs)}")
    return next(iter(epochs))


def render_t2_views(
    bundle: sensitivity.SensitivityBundle,
    change_field: torch.Tensor,
    with_grad: bool,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    epoch = t2_epoch(bundle)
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
    total_loss = torch.zeros((), dtype=torch.float32, device=bundle.device)
    images: list[torch.Tensor] = []
    coverages: list[torch.Tensor] = []
    active = sensitivity.t2_views(bundle)
    for index, view in active:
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
        context = torch.enable_grad() if with_grad else torch.no_grad()
        with context:
            prediction, alpha, _ = temporal._render_epoch_view(
                bundle.state,
                means,
                colors,
                view,
                width,
                height,
                background,
            )
        images.append(prediction)
        coverages.append((1.0 - alpha[bundle.masks[index]]).mean())
        total_loss = total_loss + coverages[-1]
    return total_loss / max(len(active), 1), images, coverages


def render_synthetic_targets(
    bundle: sensitivity.SensitivityBundle,
    change_field: torch.Tensor,
) -> list[torch.Tensor]:
    with torch.no_grad():
        _, images, _ = render_t2_views(bundle, change_field, with_grad=False)
    return [image.detach().clone() for image in images]


def save_rgb_tensor(path: Path, image: torch.Tensor) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb = image.detach().cpu().permute(1, 2, 0).numpy()
    plt.imsave(path, np.clip(rgb, 0.0, 1.0))


def make_initial_field(
    grid_size: int,
    initial_m: float,
    device: torch.device,
) -> torch.Tensor:
    return torch.full(
        (1, grid_size, grid_size),
        float(initial_m),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )


def train_recovery(
    bundle: sensitivity.SensitivityBundle,
    synthetic_targets: list[torch.Tensor],
    config: dict[str, Any],
    seed: int,
    initial_m: float,
) -> tuple[torch.Tensor, list[dict[str, float]]]:
    torch.manual_seed(seed)
    if bundle.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    grid_size = int(config["change_grid_size"])
    field = make_initial_field(grid_size, initial_m, bundle.device)
    optimizer = torch.optim.Adam(
        [field],
        lr=float(config["training"]["learning_rate"]),
    )
    loss_weights = bundle.config["training"]["loss"]
    regularization = config["regularization"]
    history: list[dict[str, float]] = []
    iterations = int(config["training"]["iterations"])
    log_interval = int(config["training"]["log_interval"])
    epoch = t2_epoch(bundle)
    epoch_index = bundle.epoch_to_index[epoch]
    background = torch.tensor(
        bundle.config["outputs"]["background"],
        dtype=torch.float32,
        device=bundle.device,
    )
    active = sensitivity.t2_views(bundle)
    for iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        means = temporal._epoch_means(
            bundle.state,
            epoch,
            bundle.base_epoch,
            bundle.epoch_to_index,
            field,
            float(bundle.config["aoi"]["half_size_m"]),
        )
        photometric = torch.zeros((), dtype=torch.float32, device=bundle.device)
        view_losses: dict[str, float] = {}
        for target_position, (index, view) in enumerate(active):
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
            prediction, alpha, _ = temporal._render_epoch_view(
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
            coverage = (1.0 - alpha[mask]).mean()
            current = (
                float(loss_weights["l1"]) * l1
                + float(loss_weights["dssim"]) * dssim
                + float(loss_weights["coverage"]) * coverage
            )
            photometric = photometric + current
            view_losses[view.spec.name] = float(current.detach().item())
        photometric = photometric / max(len(active), 1)
        change_reg = (
            float(regularization["change_l1"]) * field.abs().mean()
            + float(regularization["change_tv"])
            * temporal._tv2d_batch(field)
        )
        loss = photometric + change_reg
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            field.clamp_(
                -float(regularization["change_max_m"]),
                float(regularization["change_max_m"]),
            )
        if iteration % log_interval == 0 or iteration == iterations - 1:
            history.append(
                {
                    "iteration": float(iteration),
                    "loss": float(loss.detach().item()),
                    "photometric": float(photometric.detach().item()),
                    "change_reg": float(change_reg.detach().item()),
                    "change_abs_mean_m": float(field.abs().mean().item()),
                    "change_abs_max_m": float(field.abs().max().item()),
                    **{
                        f"view_{name}_loss": value
                        for name, value in view_losses.items()
                    },
                }
            )
    return field.detach(), history


def analytic_truth_mask(
    bundle: sensitivity.SensitivityBundle,
    output_size: int,
    radius_m: float,
) -> np.ndarray:
    bounds = tuple(float(value) for value in bundle.scene["aoi"]["bounds_utm"])
    left, bottom, right, top = bounds
    center_x = 0.5 * (left + right) + float(bundle.patch_center_local[0])
    center_y = 0.5 * (bottom + top) + float(bundle.patch_center_local[1])
    xs = left + (np.arange(output_size) + 0.5) / output_size * (right - left)
    ys = top - (np.arange(output_size) + 0.5) / output_size * (top - bottom)
    return (
        (xs[None, :] - center_x) ** 2 + (ys[:, None] - center_y) ** 2
        <= radius_m**2
    )


def rasterize_recovery(
    bundle: sensitivity.SensitivityBundle,
    field: torch.Tensor,
    output_size: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    base_means = bundle.state.means().detach().cpu().numpy()
    recovered_means = temporal._epoch_means(
        bundle.state,
        t2_epoch(bundle),
        bundle.base_epoch,
        bundle.epoch_to_index,
        field,
        float(bundle.config["aoi"]["half_size_m"]),
    ).detach().cpu().numpy()
    colors = bundle.state.colors.detach().cpu().numpy()
    opacities = bundle.state.opacities().detach().cpu().numpy()
    bounds = tuple(float(value) for value in bundle.scene["aoi"]["bounds_utm"])
    height_origin = float(bundle.scene["aoi"]["height_origin_m"])
    base = temporal._rasterize_layers(
        base_means,
        colors,
        opacities,
        output_size,
        bounds,
        height_origin,
    )
    target = temporal._rasterize_layers(
        recovered_means,
        colors,
        opacities,
        output_size,
        bounds,
        height_origin,
    )
    return base, target


def recovery_metrics(
    bundle: sensitivity.SensitivityBundle,
    base_maps: dict[str, np.ndarray],
    target_maps: dict[str, np.ndarray],
    truth_mask: np.ndarray,
    signed_change_m: float,
    config: dict[str, Any],
    stable_mask: np.ndarray | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    pixel_size = 2.0 * float(bundle.config["aoi"]["half_size_m"]) / truth_mask.shape[0]
    change = temporal._pair_change_metrics(
        base_maps,
        target_maps,
        pixel_size,
        float(config["threshold_sigmas"]),
        float(config["minimum_threshold_m"]),
        stable_mask,
    )
    common = change["common"]
    truth = truth_mask & common
    detected = change["changed"]
    true_positive = truth & detected
    false_positive = (~truth) & detected
    false_negative = truth & (~detected)
    recovered = change["corrected"]
    values = recovered[truth].astype(np.float64)
    inside_median = float(np.median(values)) if values.size else 0.0
    recall = float(true_positive.sum() / max(truth.sum(), 1))
    precision = float(
        true_positive.sum() / max(true_positive.sum() + false_positive.sum(), 1)
    )
    union = truth.sum() + detected.sum()
    iou = float(
        true_positive.sum() / max(union - true_positive.sum(), 1)
    )
    stable_alarm_fraction = None
    if stable_mask is not None:
        stable_common = stable_mask & common
        stable_alarm_fraction = float(
            detected[stable_common].mean() if stable_common.any() else 0.0
        )
    metrics = {
        "truth_patch_cells": int(truth.sum()),
        "detected_cells": int(detected.sum()),
        "true_positive_cells": int(true_positive.sum()),
        "false_positive_cells": int(false_positive.sum()),
        "false_negative_cells": int(false_negative.sum()),
        "patch_recall": recall,
        "precision": precision,
        "iou": iou,
        "inside_median_recovered_m": inside_median,
        "inside_mean_recovered_m": float(np.mean(values)) if values.size else 0.0,
        "inside_median_abs_error_m": (
            float(np.median(np.abs(values - signed_change_m)))
            if values.size
            else float(abs(signed_change_m))
        ),
        "sign_correct": bool(inside_median * signed_change_m > 0.0),
        "stable_alarm_fraction": stable_alarm_fraction,
    }
    gate = config["gate"]
    metrics["gate_pass"] = bool(
        recall >= float(gate["minimum_patch_recall"])
        and precision >= float(gate["minimum_precision"])
        and metrics["inside_median_abs_error_m"]
        <= float(gate["maximum_patch_median_abs_error_m"])
        and metrics["sign_correct"]
        and (
            stable_alarm_fraction is None
            or stable_alarm_fraction
            <= float(gate["maximum_stable_alarm_fraction"])
        )
    )
    return change, metrics


def save_recovery_plot(
    path: Path,
    truth_mask: np.ndarray,
    recovered: np.ndarray,
    signed_change_m: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    finite = np.abs(recovered[np.isfinite(recovered)])
    scale = max(
        float(np.percentile(finite, 99)) if finite.size else 1.0,
        abs(float(signed_change_m)),
        1.0,
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    axes[0].imshow(truth_mask, cmap="gray")
    axes[0].set_title("Synthetic truth patch")
    image = axes[1].imshow(recovered, cmap="coolwarm", vmin=-scale, vmax=scale)
    axes[1].set_title("Recovered height change (m)")
    fig.colorbar(image, ax=axes[1], shrink=0.8)
    for axis in axes:
        axis.axis("off")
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
    output_size = int(bundle.config["outputs"]["heightmap_size"])
    stable_tensor, stable_metadata = temporal._load_stable_grid(
        Path(config["stable_prior"]),
        bounds,
        str(bundle.scene["aoi"]["utm_crs"]),
        output_size,
    )
    stable_mask = stable_tensor.numpy() >= 0.5
    truth_mask = analytic_truth_mask(
        bundle,
        output_size,
        float(config["patch"]["radius_m"]),
    )
    runs = []
    all_passed = True
    initializations = [
        float(value) for value in config.get("initializations_m", [0.0])
    ]
    for signed_change in config["signed_changes_m"]:
        for initial_m in initializations:
            for seed in config["seeds"]:
                signed_change = float(signed_change)
                initial_m = float(initial_m)
                seed = int(seed)
                initialization_tag = (
                    f"_init{'+' if initial_m >= 0 else ''}{initial_m:g}m"
                    if initial_m != 0.0
                    else ""
                )
                run_name = (
                    f"change_{'plus' if signed_change > 0 else 'minus'}"
                    f"{abs(signed_change):g}m{initialization_tag}_s{seed}"
                )
                run_root = output_root / run_name
                run_root.mkdir(parents=True, exist_ok=True)
                truth = truth_field(
                    bundle,
                    float(config["patch"]["radius_m"]),
                    signed_change,
                    int(config["change_grid_size"]),
                )
                synthetic_targets = render_synthetic_targets(bundle, truth)
                target_paths = []
                for target_position, (index, view) in enumerate(
                    sensitivity.t2_views(bundle)
                ):
                    target_path = run_root / f"synthetic_target_{view.spec.name}.png"
                    save_rgb_tensor(target_path, synthetic_targets[target_position])
                    target_paths.append(str(target_path))
                recovered_field, history = train_recovery(
                    bundle,
                    synthetic_targets,
                    config,
                    seed,
                    initial_m,
                )
                base_maps, recovered_maps = rasterize_recovery(
                    bundle,
                    recovered_field,
                    output_size,
                )
                change, metrics = recovery_metrics(
                    bundle,
                    base_maps,
                    recovered_maps,
                    truth_mask,
                    signed_change,
                    config,
                    stable_mask,
                )
                temporal._write_geotiff(
                    run_root / "recovered_height_change.tif",
                    change["corrected"],
                    bounds,
                    str(bundle.scene["aoi"]["utm_crs"]),
                    np.float32,
                    np.nan,
                )
                temporal._write_geotiff(
                    run_root / "recovered_change_mask.tif",
                    change["changed"].astype(np.uint8) * 255,
                    bounds,
                    str(bundle.scene["aoi"]["utm_crs"]),
                    np.uint8,
                    None,
                )
                temporal._write_geotiff(
                    run_root / "truth_mask.tif",
                    truth_mask.astype(np.uint8) * 255,
                    bounds,
                    str(bundle.scene["aoi"]["utm_crs"]),
                    np.uint8,
                    None,
                )
                save_recovery_plot(
                    run_root / "recovery_overview.png",
                    truth_mask,
                    change["corrected"],
                    signed_change,
                )
                run_report = {
                    "name": run_name,
                    "signed_change_m": signed_change,
                    "initialization_m": initial_m,
                    "seed": seed,
                    "target_paths": target_paths,
                    "metrics": metrics,
                    "change_metrics": change["metrics"],
                    "history": history,
                }
                (run_root / "recovery_report.json").write_text(
                    json.dumps(run_report, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                runs.append(run_report)
                all_passed = all_passed and metrics["gate_pass"]
    report = {
        "schema": "gf7-known-change-recovery/v1",
        "experiment_id": "E9-known-change-recovery",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
        },
        "base_run": config["base_run"],
        "patch": {
            "radius_m": float(config["patch"]["radius_m"]),
            "center_local_m": bundle.patch_center_local.tolist(),
            "truth_cells": int(truth_mask.sum()),
        },
        "initializations_m": initializations,
        "stable_prior": stable_metadata,
        "runs": runs,
        "gate": {
            **config["gate"],
            "all_runs_pass": all_passed,
        },
        "limitations": [
            "Synthetic targets are rendered by the same 3DGS model and renderer family used for recovery.",
            "This is a positive-control identifiability test, not real-world change-detection accuracy.",
            "The known change is a sharp 10 m disk plateau rather than observed terrain deformation.",
            f"Only {len(config['seeds'])} random seed(s) were used: "
            + ", ".join(str(seed) for seed in config["seeds"])
            + ".",
            "Uniform initialization can satisfy the global median-offset correction while leaving no localized structure.",
        ],
    }
    report_path = output_root / "known_change_recovery_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    files = []
    for path in sorted(output_root.rglob("*")):
        if path.is_file() and path.name != "known_change_recovery_manifest.json":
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
        "schema": "gf7-known-change-recovery-manifest/v1",
        "file_count": len(files),
        "total_bytes": sum(item["size_bytes"] for item in files),
        "tree_sha256": digest.hexdigest(),
        "files": files,
    }
    (output_root / "known_change_recovery_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"gate": report["gate"], "manifest": manifest}, indent=2))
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
        description="Test recovery of known synthetic satellite 3DGS height changes."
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
