from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr

import satellite_3dgs_reconstruct as core
import satellite_3dgs_temporal as temporal


@dataclass
class SensitivityBundle:
    name: str
    config: dict[str, Any]
    scene: dict[str, Any]
    views: list[core.PreparedView]
    targets: list[torch.Tensor]
    masks: list[torch.Tensor]
    state: core.geo3d.GaussianState
    change_params: torch.Tensor
    epoch_gain: torch.Tensor
    epoch_bias: torch.Tensor
    camera_gain: torch.Tensor
    camera_bias: torch.Tensor
    epoch_colors: torch.Tensor | None
    epoch_color_grids: torch.Tensor | None
    appearance_mode: str
    epoch_order: list[str]
    base_epoch: str
    epoch_to_index: dict[str, int]
    patch_center_local: np.ndarray
    patch_radius_m: float
    device: torch.device


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(value: str, base: Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    for key in ("output", "observability_mask"):
        config[key] = str(resolve(config[key], base))
    config["runs"] = [str(resolve(value, base)) for value in config["runs"]]
    config["_config_path"] = str(path.resolve())
    return config


def load_run(
    run_root: Path,
    config: dict[str, Any],
    device: torch.device,
) -> SensitivityBundle:
    run_config = json.loads(
        (run_root / config["run_config"]).read_text(encoding="utf-8")
    )
    scene = json.loads(
        (run_root / config["prepared_scene"]).read_text(encoding="utf-8")
    )
    cache = np.load(run_root / config["prepared_dataset"])
    checkpoint = torch.load(
        run_root / config["checkpoint"],
        map_location=device,
        weights_only=False,
    )
    views = []
    targets = []
    masks = []
    points = cache["initial_points"]
    for index, view_config in enumerate(run_config["views"]):
        params = np.asarray(cache[f"params{index}"], dtype=np.float64)
        viewmat, intrinsic = core.geo3d.viewmat_from_params(params)
        target = np.asarray(cache[f"target{index}"], dtype=np.float32)
        valid = np.asarray(cache[f"valid{index}"], dtype=bool)
        camera = core.geo3d.Camera(
            params=params,
            viewmat=torch.tensor(viewmat, dtype=torch.float32, device=device),
            intrinsic=torch.tensor(intrinsic, dtype=torch.float32, device=device),
            fit_report={},
            validation={},
        )
        spec = core.ViewSpec(
            name=view_config["name"],
            image_path=Path(view_config["image"]),
            rpc_path=Path(view_config["rpc"]),
            rpc_format=view_config.get("rpc_format", "auto"),
            bands=view_config.get("band"),
            epoch=view_config["epoch"],
        )
        height, width = target.shape[:2]
        mask = core.build_view_mask(
            camera,
            points,
            valid,
            width,
            height,
            int(run_config["preprocess"]["mask_erode_px"]),
        )
        views.append(
            core.PreparedView(
                spec=spec,
                rpc=None,
                rpc_metadata={},
                camera=camera,
                target=target,
                valid=valid,
                crop=[0, 0, height, width],
                source_size=(height, width),
                target_size=(height, width),
            )
        )
        targets.append(
            torch.tensor(target, dtype=torch.float32, device=device)
            .permute(2, 0, 1)
            .contiguous()
        )
        masks.append(torch.tensor(mask, dtype=torch.bool, device=device))

    state = core.geo3d.GaussianState(
        means_base=checkpoint["means_base"].to(device).requires_grad_(False),
        mean_delta=checkpoint["mean_delta"].to(device).requires_grad_(False),
        colors=checkpoint["colors"].to(device).requires_grad_(False),
        log_scales=checkpoint["log_scales"].to(device).requires_grad_(False),
        raw_quats=checkpoint["raw_quats"].to(device).requires_grad_(False),
        opacity_logits=checkpoint["opacity_logits"].to(device).requires_grad_(False),
        prior_strength=checkpoint["prior_strength"].to(device),
    )
    appearance_mode = checkpoint.get("appearance_mode", "per_gaussian")
    epoch_colors = (
        checkpoint["epoch_colors"].to(device).requires_grad_(False)
        if checkpoint.get("epoch_colors") is not None
        else None
    )
    epoch_color_grids = (
        checkpoint["epoch_color_grids"].to(device).requires_grad_(False)
        if checkpoint.get("epoch_color_grids") is not None
        else None
    )
    patch_center = select_patch_center(
        Path(config["observability_mask"]),
        tuple(scene["aoi"]["bounds_utm"]),
    )
    return SensitivityBundle(
        name=run_root.name,
        config=run_config,
        scene=scene,
        views=views,
        targets=targets,
        masks=masks,
        state=state,
        change_params=checkpoint["change_grid"].to(device).requires_grad_(False),
        epoch_gain=checkpoint["epoch_gain"].to(device).requires_grad_(False),
        epoch_bias=checkpoint["epoch_bias"].to(device).requires_grad_(False),
        camera_gain=checkpoint["camera_gain"].to(device).requires_grad_(False),
        camera_bias=checkpoint["camera_bias"].to(device).requires_grad_(False),
        epoch_colors=epoch_colors,
        epoch_color_grids=epoch_color_grids,
        appearance_mode=appearance_mode,
        epoch_order=checkpoint["epochs"],
        base_epoch=checkpoint["base_epoch"],
        epoch_to_index={
            epoch: index for index, epoch in enumerate(checkpoint["epochs"])
        },
        patch_center_local=patch_center,
        patch_radius_m=float(config["patch"]["radius_m"]),
        device=device,
    )


def select_patch_center(
    mask_path: Path,
    bounds: tuple[float, float, float, float],
) -> np.ndarray:
    with rasterio.open(mask_path) as source:
        mask = source.read(1) > 0
        if not mask.any():
            raise ValueError("Observability mask contains no valid cells")
        distance = ndimage.distance_transform_edt(mask)
        row, col = np.unravel_index(np.argmax(distance), distance.shape)
        height, width = mask.shape
        x = bounds[0] + (col + 0.5) / width * (bounds[2] - bounds[0])
        y = bounds[3] - (row + 0.5) / height * (bounds[3] - bounds[1])
        center_x = 0.5 * (bounds[0] + bounds[2])
        center_y = 0.5 * (bounds[1] + bounds[3])
        return np.asarray([x - center_x, y - center_y], dtype=np.float32)


def t2_views(bundle: SensitivityBundle) -> list[tuple[int, core.PreparedView]]:
    return [
        (index, view)
        for index, view in enumerate(bundle.views)
        if view.spec.epoch != bundle.base_epoch
    ]


def patch_mask(bundle: SensitivityBundle) -> torch.Tensor:
    means = bundle.state.means().detach()
    dx = means[:, 0] - float(bundle.patch_center_local[0])
    dy = means[:, 1] - float(bundle.patch_center_local[1])
    return dx.square() + dy.square() <= bundle.patch_radius_m**2


def render_t2_loss(
    bundle: SensitivityBundle,
    height_offset: torch.Tensor,
    local_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    epoch = next(iter(view.spec.epoch for _, view in t2_views(bundle)))
    epoch_index = bundle.epoch_to_index[epoch]
    means_base = temporal._epoch_means(
        bundle.state,
        epoch,
        bundle.base_epoch,
        bundle.epoch_to_index,
        bundle.change_params,
        float(bundle.config["aoi"]["half_size_m"]),
    )
    offset_vector = torch.zeros_like(means_base)
    if local_mask is None:
        offset_vector[:, 2] = height_offset
    else:
        offset_vector[:, 2] = torch.where(
            local_mask,
            height_offset.expand_as(offset_vector[:, 2]),
            torch.zeros_like(offset_vector[:, 2]),
        )
    means = means_base + offset_vector
    background = torch.tensor(
        bundle.config["outputs"]["background"],
        dtype=torch.float32,
        device=bundle.device,
    )
    losses = []
    l1_values = []
    ssim_values = []
    for index, view in t2_views(bundle):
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
        target = bundle.targets[index]
        mask = bundle.masks[index]
        l1 = torch.abs(prediction - target)[mask[None].expand_as(prediction)].mean()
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


def evaluate_curve(
    bundle: SensitivityBundle,
    offsets: list[float],
    local_mask: torch.Tensor | None,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    values = []
    with torch.no_grad():
        for offset in offsets:
            parameter = torch.tensor(offset, dtype=torch.float32, device=bundle.device)
            loss, diagnostics = render_t2_loss(bundle, parameter, local_mask)
            values.append(
                {
                    "offset_m": float(offset),
                    "loss": float(loss.item()),
                    "l1": diagnostics["l1"],
                    "ssim": diagnostics["ssim"],
                }
            )
    zero = next(row for row in values if abs(row["offset_m"]) < 1e-9)
    derivative = torch.tensor(0.0, dtype=torch.float32, device=bundle.device)
    with torch.enable_grad():
        parameter = torch.tensor(
            0.0,
            dtype=torch.float32,
            device=bundle.device,
            requires_grad=True,
        )
        loss, _ = render_t2_loss(bundle, parameter, local_mask)
        derivative = torch.autograd.grad(loss, parameter)[0].detach()
    plus_10 = next(row for row in values if abs(row["offset_m"] - 10.0) < 1e-9)
    minus_10 = next(row for row in values if abs(row["offset_m"] + 10.0) < 1e-9)
    symmetric_increase = 0.5 * (
        plus_10["loss"] + minus_10["loss"]
    ) - zero["loss"]
    summary = {
        "zero_loss": float(zero["loss"]),
        "gradient_at_zero": float(derivative.item()),
        "symmetric_loss_increase_at_10m": float(symmetric_increase),
        "symmetric_relative_increase_at_10m": float(
            symmetric_increase / max(zero["loss"], 1e-12)
        ),
        "best_offset_m": float(
            min(values, key=lambda row: row["loss"])["offset_m"]
        ),
        "offset_loss_spearman": float(
            spearmanr(
                [abs(row["offset_m"]) for row in values],
                [row["loss"] for row in values],
            ).statistic
        ),
    }
    return values, summary


def save_curve_plot(
    path: Path,
    global_curve: list[dict[str, float]],
    local_curve: list[dict[str, float]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for axis, curve, title in (
        (axes[0], global_curve, "Global T2 height offset"),
        (axes[1], local_curve, "Local 40 m patch height offset"),
    ):
        axis.plot(
            [row["offset_m"] for row in curve],
            [row["loss"] for row in curve],
            marker="o",
        )
        axis.axvline(0, color="gray", linewidth=0.8, linestyle="--")
        axis.set_xlabel("Height offset (m)")
        axis.set_ylabel("Masked L1 + 0.18 D-SSIM")
        axis.set_title(title)
        axis.grid(alpha=0.25)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(config_path: Path, force: bool = False) -> dict[str, Any]:
    config = load_config(config_path)
    output_root = Path(config["output"])
    if output_root.exists() and any(output_root.iterdir()) and not force:
        raise FileExistsError(f"Output directory is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs: dict[str, Any] = {}
    all_global_curves = []
    all_local_curves = []
    for run_root_value in config["runs"]:
        run_root = Path(run_root_value)
        bundle = load_run(run_root, config, device)
        local_mask = patch_mask(bundle)
        if int(local_mask.sum()) < 10:
            raise ValueError(f"Too few Gaussians in local patch for {bundle.name}")
        global_curve, global_summary = evaluate_curve(
            bundle, [float(v) for v in config["offsets_m"]], None
        )
        local_curve, local_summary = evaluate_curve(
            bundle, [float(v) for v in config["offsets_m"]], local_mask
        )
        runs[bundle.name] = {
            "run_root": str(run_root),
            "checkpoint_sha256": sha256_file(run_root / config["checkpoint"]),
            "patch_center_local_m": bundle.patch_center_local.round(4).tolist(),
            "patch_radius_m": bundle.patch_radius_m,
            "patch_gaussian_count": int(local_mask.sum().item()),
            "global": {"summary": global_summary, "curve": global_curve},
            "local": {"summary": local_summary, "curve": local_curve},
        }
        all_global_curves.append(global_curve)
        all_local_curves.append(local_curve)
        save_curve_plot(
            output_root / f"{bundle.name}_height_sensitivity.png",
            global_curve,
            local_curve,
        )

    aggregate_global = []
    aggregate_local = []
    for index, offset in enumerate(config["offsets_m"]):
        global_rows = [curve[index] for curve in all_global_curves]
        local_rows = [curve[index] for curve in all_local_curves]
        aggregate_global.append(
            {
                "offset_m": float(offset),
                "loss": float(np.mean([row["loss"] for row in global_rows])),
                "l1": float(np.mean([row["l1"] for row in global_rows])),
                "ssim": float(np.mean([row["ssim"] for row in global_rows])),
            }
        )
        aggregate_local.append(
            {
                "offset_m": float(offset),
                "loss": float(np.mean([row["loss"] for row in local_rows])),
                "l1": float(np.mean([row["l1"] for row in local_rows])),
                "ssim": float(np.mean([row["ssim"] for row in local_rows])),
            }
        )
    save_curve_plot(
        output_root / "aggregate_height_sensitivity.png",
        aggregate_global,
        aggregate_local,
    )

    keys = sorted(next(iter(runs.values()))["global"]["summary"])
    aggregate = {}
    for region in ("global", "local"):
        aggregate[region] = {}
        for key in keys:
            samples = [run[region]["summary"][key] for run in runs.values()]
            aggregate[region][key] = {
                "mean": float(np.mean(samples)),
                "std": float(np.std(samples)),
                "min": float(np.min(samples)),
                "max": float(np.max(samples)),
            }
    gate = {
        "minimum_symmetric_loss_increase_at_10m": float(
            config["gate"]["minimum_symmetric_loss_increase_at_10m"]
        ),
        "minimum_absolute_gradient": float(
            config["gate"]["minimum_absolute_gradient"]
        ),
        "global_pass": bool(
            aggregate["global"]["symmetric_relative_increase_at_10m"]["mean"]
            >= float(config["gate"]["minimum_symmetric_loss_increase_at_10m"])
        ),
        "local_pass": bool(
            aggregate["local"]["symmetric_relative_increase_at_10m"]["mean"]
            >= float(config["gate"]["minimum_symmetric_loss_increase_at_10m"])
        ),
    }
    gate["overall_pass"] = bool(gate["global_pass"] and gate["local_pass"])
    report = {
        "schema": "gf7-height-sensitivity/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
        },
        "offsets_m": config["offsets_m"],
        "runs": runs,
        "aggregate": aggregate,
        "aggregate_curves": {
            "global": aggregate_global,
            "local": aggregate_local,
        },
        "gate": gate,
        "limitations": [
            "The local patch target is the unchanged real T2 image; this tests sensitivity, not real change recovery.",
            "The diagnostic uses the same renderer used for training.",
            "Training-view losses do not prove novel-view geometry accuracy.",
        ],
    }
    report_path = output_root / "height_sensitivity_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    files = []
    for path in sorted(output_root.glob("*")):
        if path.is_file() and path.name != "height_sensitivity_manifest.json":
            files.append(
                {
                    "path": path.name,
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    digest = hashlib.sha256()
    for item in files:
        digest.update(item["path"].encode())
        digest.update(b"\0")
        digest.update(str(item["size_bytes"]).encode())
        digest.update(b"\0")
        digest.update(item["sha256"].encode())
        digest.update(b"\n")
    manifest = {
        "schema": "gf7-height-sensitivity-manifest/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "file_count": len(files),
        "total_bytes": sum(item["size_bytes"] for item in files),
        "tree_sha256": digest.hexdigest(),
        "files": files,
    }
    (output_root / "height_sensitivity_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"gate": gate, "manifest": manifest}, ensure_ascii=False, indent=2))
    return manifest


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
    print(json.dumps({"status": "verified", **manifest}, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test whether satellite 3DGS rendering is sensitive to height changes."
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
