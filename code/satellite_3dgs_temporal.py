from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

import satellite_3dgs_reconstruct as core


class _EpochRenderState:
    """Minimal state proxy consumed by the existing gsplat renderer."""

    def __init__(
        self,
        base: core.geo3d.GaussianState,
        means: torch.Tensor,
        colors: torch.Tensor,
    ) -> None:
        self._base = base
        self._means = means
        self.colors = colors

    @property
    def count(self) -> int:
        return self._base.count

    def means(self) -> torch.Tensor:
        return self._means

    def scales(self) -> torch.Tensor:
        return self._base.scales()

    def quats(self) -> torch.Tensor:
        return self._base.quats()

    def opacities(self) -> torch.Tensor:
        return self._base.opacities()


def _copy_config(config: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(config)


def _ordered_epochs(items: list[Any]) -> list[str]:
    epochs: list[str] = []
    for item in items:
        epoch = str(item.spec.epoch if hasattr(item, "spec") else item.epoch)
        if epoch not in epochs:
            epochs.append(epoch)
    return epochs


def _grouped_views(
    views: list[core.PreparedView],
    epochs: list[str],
) -> dict[str, list[core.PreparedView]]:
    return {
        epoch: [view for view in views if view.spec.epoch == epoch]
        for epoch in epochs
    }


def _validate_temporal_inputs(specs: list[core.ViewSpec]) -> list[str]:
    epochs = _ordered_epochs(specs)
    if len(epochs) < 2:
        raise ValueError(
            "Temporal pipelines require at least two epochs. "
            "Set views[].epoch to values such as T1 and T2."
        )
    if any(epoch == "single" for epoch in epochs):
        raise ValueError("Temporal pipelines require explicit view epochs, not 'single'.")
    for epoch in epochs:
        count = sum(spec.epoch == epoch for spec in specs)
        if count < 2:
            raise ValueError(
                f"Epoch {epoch!r} has only {count} view(s); at least two are required."
            )
    return epochs


def _select_base_epoch(config: dict[str, Any], epochs: list[str]) -> str:
    requested = config["temporal"].get("base_epoch")
    base_epoch = str(requested) if requested is not None else epochs[0]
    if base_epoch not in epochs:
        raise ValueError(
            f"temporal.base_epoch={base_epoch!r} is not present in epochs {epochs}"
        )
    return base_epoch


def _set_render_globals(scene: dict[str, Any]) -> None:
    aoi = scene["aoi"]
    core.geo3d.UTM_CRS = aoi["utm_crs"]
    core.geo3d.CENTER_LON = float(aoi["center_lon"])
    core.geo3d.CENTER_LAT = float(aoi["center_lat"])
    core.geo3d.HEIGHT_ORIGIN_M = float(aoi["height_origin_m"])
    core.geo3d.AOI_HALF_M = float(aoi["half_size_m"])


def _sample_change_field(
    field: torch.Tensor,
    means: torch.Tensor,
    half_size_m: float,
) -> torch.Tensor:
    x = means[:, 0] / max(half_size_m, 1e-6)
    y = means[:, 1] / max(half_size_m, 1e-6)
    grid = torch.stack((x, -y), dim=-1).reshape(1, 1, -1, 2)
    sampled = F.grid_sample(
        field[None, None],
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.reshape(-1)


def _effective_colors(
    source_colors: torch.Tensor,
    view_index: int,
    epoch_gain: torch.Tensor,
    epoch_bias: torch.Tensor,
    camera_gain: torch.Tensor,
    camera_bias: torch.Tensor,
    epoch_index: int,
) -> torch.Tensor:
    gain = epoch_gain[epoch_index] * camera_gain[view_index]
    bias = epoch_bias[epoch_index] + camera_bias[view_index]
    return (source_colors * gain + bias).clamp(0.001, 0.999)


def _sample_color_grid(
    color_grid: torch.Tensor,
    means: torch.Tensor,
    half_size_m: float,
) -> torch.Tensor:
    x = means[:, 0] / max(half_size_m, 1e-6)
    y = means[:, 1] / max(half_size_m, 1e-6)
    sample_grid = torch.stack((x, -y), dim=-1).reshape(1, 1, -1, 2)
    sampled = F.grid_sample(
        color_grid[None],
        sample_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled[0, :, 0, :].transpose(0, 1)


def _source_colors(
    state: core.geo3d.GaussianState,
    epoch_index: int,
    means: torch.Tensor,
    appearance_mode: str,
    epoch_colors: torch.Tensor | None,
    epoch_color_grids: torch.Tensor | None,
    half_size_m: float,
) -> torch.Tensor:
    if appearance_mode == "per_gaussian":
        if epoch_colors is None:
            raise RuntimeError("Missing per-Gaussian epoch colors")
        return epoch_colors[epoch_index]
    if appearance_mode == "color_grid":
        if epoch_color_grids is None:
            raise RuntimeError("Missing epoch color grids")
        return state.colors + _sample_color_grid(
            epoch_color_grids[epoch_index], means, half_size_m
        )
    raise ValueError(f"Unsupported temporal appearance mode: {appearance_mode}")


def _epoch_means(
    state: core.geo3d.GaussianState,
    epoch: str,
    base_epoch: str,
    epoch_to_index: dict[str, int],
    change_params: torch.Tensor,
    half_size_m: float,
) -> torch.Tensor:
    means = state.means()
    if epoch == base_epoch:
        return means
    change_index = epoch_to_index[epoch] - 1
    height_delta = _sample_change_field(
        change_params[change_index],
        means.detach(),
        half_size_m,
    )
    result = means.clone()
    result[:, 2] = result[:, 2] + height_delta
    return result


def _render_epoch_view(
    state: core.geo3d.GaussianState,
    means: torch.Tensor,
    colors: torch.Tensor,
    view: core.PreparedView,
    width: int,
    height: int,
    background: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    proxy = _EpochRenderState(state, means, colors)
    return core.geo3d.render_view(proxy, view.camera, width, height, background)


def _target_color_statistics(
    views: list[core.PreparedView],
    masks: list[np.ndarray],
) -> np.ndarray:
    values = []
    for view, mask in zip(views, masks):
        pixels = view.target[mask]
        if len(pixels):
            values.append(np.median(pixels, axis=0))
    if not values:
        return np.full(3, 0.2, dtype=np.float32)
    return np.asarray(values, dtype=np.float32).mean(axis=0)


def _tv2d(value: torch.Tensor) -> torch.Tensor:
    return (
        (value[1:, :] - value[:-1, :]).abs().mean()
        + (value[:, 1:] - value[:, :-1]).abs().mean()
    )


def _tv2d_batch(value: torch.Tensor) -> torch.Tensor:
    return (
        (value[:, 1:, :] - value[:, :-1, :]).abs().mean()
        + (value[:, :, 1:] - value[:, :, :-1]).abs().mean()
    )


def _tv4d(value: torch.Tensor) -> torch.Tensor:
    return (
        (value[..., 1:, :] - value[..., :-1, :]).abs().mean()
        + (value[..., :, 1:] - value[..., :, :-1]).abs().mean()
    )


def _load_stable_grid(
    path: Path,
    bounds: tuple[float, float, float, float],
    crs: str,
    size: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    with rasterio.open(path) as source:
        if source.crs is None:
            raise ValueError(f"Stable prior has no CRS: {path}")
        destination = np.zeros((size, size), dtype=np.float32)
        reproject(
            source=rasterio.band(source, 1),
            destination=destination,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=from_bounds(*bounds, size, size),
            dst_crs=crs,
            dst_nodata=0.0,
            resampling=Resampling.bilinear,
        )
    if float(np.max(destination)) > 1.5:
        destination /= 255.0
    destination = np.clip(destination, 0.0, 1.0)
    metadata = {
        "path": str(path),
        "sha256": core.sha256_file(path),
        "valid_fraction": float((destination > 0.5).mean()),
        "mean_weight": float(destination.mean()),
    }
    return torch.tensor(destination, dtype=torch.float32), metadata


def _save_shared_checkpoint(
    path: Path,
    state: core.geo3d.GaussianState,
    appearance_mode: str,
    epoch_colors: torch.Tensor | None,
    epoch_color_grids: torch.Tensor | None,
    change_params: torch.Tensor,
    epoch_gain: torch.Tensor,
    epoch_bias: torch.Tensor,
    camera_gain: torch.Tensor,
    camera_bias: torch.Tensor,
    epochs: list[str],
    base_epoch: str,
    iteration: int,
    config: dict[str, Any],
) -> None:
    torch.save(
        {
            "schema": "satellite-3dgs-shared-temporal/v1",
            "base_epoch": base_epoch,
            "epochs": epochs,
            "iteration": iteration,
            "appearance_mode": appearance_mode,
            "means_base": state.means_base.detach().cpu(),
            "mean_delta": state.mean_delta.detach().cpu(),
            "colors": state.colors.detach().cpu(),
            "epoch_colors": (
                epoch_colors.detach().cpu()
                if epoch_colors is not None
                else None
            ),
            "epoch_color_grids": (
                epoch_color_grids.detach().cpu()
                if epoch_color_grids is not None
                else None
            ),
            "log_scales": state.log_scales.detach().cpu(),
            "raw_quats": state.raw_quats.detach().cpu(),
            "opacity_logits": state.opacity_logits.detach().cpu(),
            "prior_strength": state.prior_strength.detach().cpu(),
            "change_grid": change_params.detach().cpu(),
            "epoch_gain": epoch_gain.detach().cpu(),
            "epoch_bias": epoch_bias.detach().cpu(),
            "camera_gain": camera_gain.detach().cpu(),
            "camera_bias": camera_bias.detach().cpu(),
            "config": config,
        },
        path,
    )


def _train_shared_temporal(
    config: dict[str, Any],
    prepared: list[core.PreparedView],
    points: np.ndarray,
    colors: np.ndarray,
    prior_strength: np.ndarray,
    scene: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    temporal = config["temporal"]
    training = config["training"]
    output_root = Path(config["output"])
    output_root.mkdir(parents=True, exist_ok=True)
    _set_render_globals(scene)

    epochs = _ordered_epochs(prepared)
    base_epoch = _select_base_epoch(config, epochs)
    if epochs[0] == base_epoch:
        epoch_order = [base_epoch] + [epoch for epoch in epochs if epoch != base_epoch]
    else:
        epoch_order = [base_epoch] + [epoch for epoch in epochs if epoch != base_epoch]
    epoch_to_index = {epoch: index for index, epoch in enumerate(epoch_order)}
    grouped = _grouped_views(prepared, epoch_order)

    torch.manual_seed(int(training["seed"]))
    np.random.seed(int(training["seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(training["seed"]))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    height, width = prepared[0].target.shape[:2]
    if any(view.target.shape[:2] != (height, width) for view in prepared):
        raise ValueError("All temporal training views must have the same image size")

    masks_np = [
        core.build_view_mask(
            view.camera,
            points,
            view.valid,
            width,
            height,
            int(config["preprocess"]["mask_erode_px"]),
        )
        for view in prepared
    ]
    targets = [
        torch.tensor(view.target, dtype=torch.float32, device=device)
        .permute(2, 0, 1)
        .contiguous()
        for view in prepared
    ]
    masks = [torch.tensor(mask, dtype=torch.bool, device=device) for mask in masks_np]
    view_index = {view.spec.name: index for index, view in enumerate(prepared)}

    state = core.make_state(points, colors, prior_strength, config, device)
    appearance_mode = str(
        temporal.get("appearance_mode", "per_gaussian")
    )
    epoch_colors: torch.Tensor | None = None
    epoch_color_grids: torch.Tensor | None = None
    if appearance_mode == "per_gaussian":
        state.colors.requires_grad_(False)
        epoch_color_values = np.stack(
            [
                core.colors_from_views(points, grouped[epoch]).astype(np.float32)
                for epoch in epoch_order
            ],
            axis=0,
        )
        epoch_colors = torch.tensor(
            epoch_color_values,
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
    elif appearance_mode == "color_grid":
        color_grid_size = int(temporal["color_grid_size"])
        if color_grid_size < 2:
            raise ValueError("temporal.color_grid_size must be at least 2")
        epoch_color_grids = torch.zeros(
            (len(epoch_order), 3, color_grid_size, color_grid_size),
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
    else:
        raise ValueError(
            f"Unsupported temporal.appearance_mode: {appearance_mode}"
        )
    change_grid_size = int(temporal["change_grid_size"])
    if change_grid_size < 2:
        raise ValueError("temporal.change_grid_size must be at least 2")
    change_params = torch.zeros(
        (len(epoch_order) - 1, change_grid_size, change_grid_size),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    stable_grid: torch.Tensor | None = None
    stable_metadata: dict[str, Any] | None = None
    stable_mask_path = temporal.get("stable_mask")
    if stable_mask_path:
        stable_grid_cpu, stable_metadata = _load_stable_grid(
            Path(stable_mask_path),
            tuple(scene["aoi"]["bounds_utm"]),
            str(scene["aoi"]["utm_crs"]),
            change_grid_size,
        )
        stable_grid = stable_grid_cpu.to(device)
        if float(stable_grid.sum()) <= 0:
            raise ValueError("Stable prior contains no positive weight")

    base_color_source = (
        epoch_colors[0]
        if epoch_colors is not None
        else state.colors
    )
    base_color = base_color_source.detach().mean(dim=0).clamp_min(0.02)
    initial_epoch_gain = []
    for epoch in epoch_order:
        epoch_views = grouped[epoch]
        epoch_masks = [masks_np[view_index[view.spec.name]] for view in epoch_views]
        target_color = _target_color_statistics(epoch_views, epoch_masks)
        initial_epoch_gain.append(
            np.clip(target_color / base_color.detach().cpu().numpy(), 0.15, 8.0)
        )
    epoch_gain = torch.tensor(
        np.asarray(initial_epoch_gain, dtype=np.float32),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    epoch_bias = torch.zeros(
        (len(epoch_order), 3), dtype=torch.float32, device=device, requires_grad=True
    )
    camera_gain = torch.ones(
        (len(prepared), 3), dtype=torch.float32, device=device, requires_grad=True
    )
    camera_bias = torch.zeros(
        (len(prepared), 3), dtype=torch.float32, device=device, requires_grad=True
    )

    learning = training["learning_rates"]
    optimizer_parameters = [
        {"params": [state.mean_delta], "lr": float(learning["mean"])},
        {"params": [state.log_scales], "lr": float(learning["log_scale"])},
        {"params": [state.raw_quats], "lr": float(learning["quaternion"])},
        {"params": [state.opacity_logits], "lr": float(learning["opacity"])},
        {"params": [change_params], "lr": float(temporal["change_lr"])},
        {
            "params": [epoch_gain, epoch_bias],
            "lr": float(temporal["epoch_color_lr"]),
        },
        {
            "params": [camera_gain, camera_bias],
            "lr": float(temporal["camera_color_lr"]),
        },
    ]
    if epoch_colors is not None:
        optimizer_parameters.append(
            {"params": [epoch_colors], "lr": float(learning["color"])}
        )
    if epoch_color_grids is not None:
        optimizer_parameters.append(
            {"params": [state.colors], "lr": float(learning["color"])}
        )
        optimizer_parameters.append(
            {"params": [epoch_color_grids], "lr": float(temporal["color_grid_lr"])}
        )
    optimizer = torch.optim.Adam(optimizer_parameters)

    background = torch.tensor(
        config["outputs"]["background"], dtype=torch.float32, device=device
    )
    iterations = int(training["iterations"])
    warmup_iterations = min(
        iterations,
        max(0, int(round(iterations * float(temporal["warmup_fraction"])))),
    )
    loss_weights = training["loss"]
    clamps = training["clamps"]
    history: list[dict[str, Any]] = []
    checkpoint_iterations = {
        int(value) for value in training.get("checkpoint_iterations", [])
    }
    checkpoint_root = output_root / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    half_size = float(config["aoi"]["half_size_m"])
    start_time = time.perf_counter()

    def active_indices(iteration: int) -> list[int]:
        active_views = (
            grouped[base_epoch] if iteration < warmup_iterations else prepared
        )
        return [view_index[view.spec.name] for view in active_views]

    for iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        if iteration == warmup_iterations:
            if bool(temporal.get("freeze_shared_geometry_after_warmup", True)):
                state.mean_delta.requires_grad_(False)
                state.log_scales.requires_grad_(False)
                state.raw_quats.requires_grad_(False)
                state.opacity_logits.requires_grad_(False)
            if (
                appearance_mode == "color_grid"
                and bool(temporal.get("freeze_shared_color_after_warmup", True))
            ):
                state.colors.requires_grad_(False)
            change_params.requires_grad_(True)
        active = active_indices(iteration)
        photometric = torch.zeros((), dtype=torch.float32, device=device)
        view_losses: dict[str, float] = {}
        for index in active:
            view = prepared[index]
            epoch_index = epoch_to_index[view.spec.epoch]
            means = _epoch_means(
                state,
                view.spec.epoch,
                base_epoch,
                epoch_to_index,
                change_params,
                half_size,
            )
            source_colors = _source_colors(
                state,
                epoch_index,
                means,
                appearance_mode,
                epoch_colors,
                epoch_color_grids,
                half_size,
            )
            view_colors = _effective_colors(
                source_colors,
                index,
                epoch_gain,
                epoch_bias,
                camera_gain,
                camera_bias,
                epoch_index,
            )
            prediction, alpha, _ = _render_epoch_view(
                state, means, view_colors, view, width, height, background
            )
            valid = masks[index][None].expand_as(prediction)
            l1 = torch.abs(prediction - targets[index])[valid].mean()
            dssim = 1.0 - core.ssim_map(prediction, targets[index])[:, masks[index]].mean()
            coverage = (1.0 - alpha[masks[index]]).mean()
            current = (
                float(loss_weights["l1"]) * l1
                + float(loss_weights["dssim"]) * dssim
                + float(loss_weights["coverage"]) * coverage
            )
            photometric = photometric + current
            view_losses[view.spec.name] = float(current.detach().item())
        photometric = photometric / max(len(active), 1)

        xy_prior, z_prior = core.geo3d.weighted_prior_loss(state)
        scale_center = torch.log(
            torch.tensor(
                training["initial_scale_m"], dtype=torch.float32, device=device
            )
        )
        scale_prior = (state.log_scales - scale_center).abs().mean()
        change_reg = (
            float(temporal["change_l1"]) * change_params.abs().mean()
            + float(temporal["change_tv"]) * _tv2d_batch(change_params)
        )
        stable_change_penalty = torch.zeros(
            (), dtype=torch.float32, device=device
        )
        if stable_grid is not None:
            stable_denominator = stable_grid.sum().clamp_min(1e-6)
            stable_change = (
                change_params.square()
                * stable_grid[None]
            ).sum() / (
                stable_denominator * change_params.shape[0]
            )
            stable_change_penalty = float(
                temporal.get("stable_change_weight", 0.0)
            ) * stable_change
            change_reg = change_reg + stable_change_penalty
        color_grid_reg = torch.zeros((), dtype=torch.float32, device=device)
        if epoch_color_grids is not None:
            color_grid_reg = (
                float(temporal.get("color_grid_l1", 0.002))
                * epoch_color_grids.abs().mean()
                + float(temporal.get("color_grid_tv", 0.010))
                * _tv4d(epoch_color_grids)
            )
        camera_reg = (
            (camera_gain - 1.0).square().mean()
            + camera_bias.square().mean()
        )
        loss = (
            photometric
            + float(loss_weights["xy_prior"]) * xy_prior
            + float(loss_weights["z_prior"]) * z_prior
            + float(loss_weights["scale_prior"]) * scale_prior
            + change_reg
            + color_grid_reg
            + 0.001 * camera_reg
        )
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            if epoch_colors is not None:
                epoch_colors.clamp_(
                    float(clamps["color_min"]), float(clamps["color_max"])
                )
            if epoch_color_grids is not None:
                epoch_color_grids.clamp_(
                    -float(temporal.get("color_residual_max", 0.35)),
                    float(temporal.get("color_residual_max", 0.35)),
                )
            state.log_scales.clamp_(
                math.log(float(clamps["scale_min_m"])),
                math.log(float(clamps["scale_max_m"])),
            )
            state.opacity_logits.clamp_(
                float(clamps["opacity_logit_min"]),
                float(clamps["opacity_logit_max"]),
            )
            state.mean_delta[:, :2].clamp_(
                -float(clamps["xy_delta_max_m"]),
                float(clamps["xy_delta_max_m"]),
            )
            state.mean_delta[:, 2].clamp_(
                -float(clamps["z_delta_max_m"]),
                float(clamps["z_delta_max_m"]),
            )
            change_params.clamp_(
                -float(temporal["change_max_m"]),
                float(temporal["change_max_m"]),
            )
            epoch_gain.clamp_(0.1, 10.0)
            epoch_bias.clamp_(-0.5, 0.5)
            camera_gain.clamp_(0.5, 2.0)
            camera_bias.clamp_(-0.25, 0.25)

        if iteration % int(training["log_interval"]) == 0 or iteration == iterations - 1:
            record = {
                "iteration": iteration,
                "stage": "base_warmup" if iteration < warmup_iterations else "four_view_joint",
                "active_views": [prepared[index].spec.name for index in active],
                "loss": float(loss.detach().item()),
                "photometric": float(photometric.detach().item()),
                "change_abs_mean_m": float(change_params.detach().abs().mean().item()),
                "change_abs_max_m": float(change_params.detach().abs().max().item()),
                "color_grid_abs_mean": (
                    float(epoch_color_grids.detach().abs().mean().item())
                    if epoch_color_grids is not None
                    else 0.0
                ),
                "stable_change_penalty": float(
                    stable_change_penalty.detach().item()
                ),
                "mean_abs_xy_delta_m": float(
                    state.mean_delta[:, :2].detach().abs().mean().item()
                ),
                "mean_abs_z_delta_m": float(
                    state.mean_delta[:, 2].detach().abs().mean().item()
                ),
                "gaussian_count": state.count,
                "views": view_losses,
                "allocated_gib": (
                    torch.cuda.memory_allocated() / 1024**3
                    if device.type == "cuda"
                    else 0.0
                ),
                "reserved_gib": (
                    torch.cuda.memory_reserved() / 1024**3
                    if device.type == "cuda"
                    else 0.0
                ),
            }
            history.append(record)
            print(
                f"shared {iteration:04d}/{iterations} "
                f"stage={record['stage']} n={state.count} "
                f"loss={record['loss']:.5f} "
                f"change|mean|={record['change_abs_mean_m']:.3f}m"
            )
        if (iteration + 1) in checkpoint_iterations and iteration + 1 < iterations:
            _save_shared_checkpoint(
                checkpoint_root / f"shared_iter_{iteration + 1:05d}.pt",
                state,
                appearance_mode,
                epoch_colors,
                epoch_color_grids,
                change_params,
                epoch_gain,
                epoch_bias,
                camera_gain,
                camera_bias,
                epoch_order,
                base_epoch,
                iteration + 1,
                config,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    peak_allocated = (
        torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    )
    peak_reserved = (
        torch.cuda.max_memory_reserved() / 1024**3 if device.type == "cuda" else 0.0
    )

    _save_shared_checkpoint(
        checkpoint_root / "shared_final.pt",
        state,
        appearance_mode,
        epoch_colors,
        epoch_color_grids,
        change_params,
        epoch_gain,
        epoch_bias,
        camera_gain,
        camera_bias,
        epoch_order,
        base_epoch,
        iterations,
        config,
    )

    canonical_npz = output_root / "gaussians_shared.npz"
    base_means = state.means().detach()
    base_source_colors = _source_colors(
        state,
        epoch_to_index[base_epoch],
        base_means,
        appearance_mode,
        epoch_colors,
        epoch_color_grids,
        half_size,
    )
    np.savez_compressed(
        canonical_npz,
        means=base_means.cpu().numpy().astype(np.float32),
        colors=base_source_colors
        .detach()
        .clamp(0.0, 1.0)
        .cpu()
        .numpy()
        .astype(np.float32),
        scales=state.scales().detach().cpu().numpy().astype(np.float32),
        quats=state.quats().detach().cpu().numpy().astype(np.float32),
        opacities=state.opacities().detach().cpu().numpy().astype(np.float32),
    )

    metrics: dict[str, Any] = {}
    for index, view in enumerate(prepared):
        epoch_index = epoch_to_index[view.spec.epoch]
        means = _epoch_means(
            state,
            view.spec.epoch,
            base_epoch,
            epoch_to_index,
            change_params,
            half_size,
        )
        source_colors = _source_colors(
            state,
            epoch_index,
            means,
            appearance_mode,
            epoch_colors,
            epoch_color_grids,
            half_size,
        )
        view_colors = _effective_colors(
            source_colors,
            index,
            epoch_gain,
            epoch_bias,
            camera_gain,
            camera_bias,
            epoch_index,
        )
        with torch.no_grad():
            prediction, alpha, meta = _render_epoch_view(
                state, means, view_colors, view, width, height, background
            )
        target = targets[index]
        mask = masks[index]
        metrics[view.spec.name] = {
            "epoch": view.spec.epoch,
            "masked_psnr_db": core.psnr(prediction, target, mask),
            "masked_ssim": float(
                core.ssim_map(prediction, target)[:, mask].mean().item()
            ),
            "masked_l1": float(
                torch.abs(prediction - target)[mask[None].expand_as(prediction)]
                .mean()
                .item()
            ),
            "mean_alpha": float(alpha.mean().item()),
            "visible_gaussians": int(
                (meta["radii"] > 0).all(dim=-1).sum().item()
                if meta.get("radii") is not None
                else 0
            ),
            "mask_fraction": float(mask.float().mean().item()),
        }
        core.save_comparison(
            target,
            prediction,
            mask,
            output_root / f"{view.spec.name}_comparison.png",
        )

    epoch_maps = {}
    for epoch in epoch_order:
        epoch_index = epoch_to_index[epoch]
        means = _epoch_means(
            state,
            epoch,
            base_epoch,
            epoch_to_index,
            change_params,
            half_size,
        )
        epoch_view_colors = [
            _effective_colors(
                _source_colors(
                    state,
                    epoch_index,
                    means,
                    appearance_mode,
                    epoch_colors,
                    epoch_color_grids,
                    half_size,
                ),
                view_index[view.spec.name],
                epoch_gain,
                epoch_bias,
                camera_gain,
                camera_bias,
                epoch_index,
            )
            .detach()
            .cpu()
            .numpy()
            for view in grouped[epoch]
        ]
        mean_epoch_colors = np.mean(np.stack(epoch_view_colors), axis=0)
        means_np = means.detach().cpu().numpy()
        opacities_np = state.opacities().detach().cpu().numpy()
        maps = _rasterize_layers(
            means_np,
            mean_epoch_colors,
            opacities_np,
            int(config["outputs"]["heightmap_size"]),
            tuple(scene["aoi"]["bounds_utm"]),
            float(scene["aoi"]["height_origin_m"]),
        )
        epoch_maps[epoch] = maps
        _write_geotiff(
            output_root / f"{epoch}_heightmap.tif",
            maps["height"],
            tuple(scene["aoi"]["bounds_utm"]),
            scene["aoi"]["utm_crs"],
            np.float32,
            np.nan,
        )
        _write_color_geotiff(
            output_root / f"{epoch}_ortho_rgb.tif",
            maps["color"],
            tuple(scene["aoi"]["bounds_utm"]),
            scene["aoi"]["utm_crs"],
        )
        core.write_gaussian_ply(
            output_root / f"{epoch}_gaussians.ply",
            means_np.astype(np.float32),
            mean_epoch_colors.astype(np.float32),
            state.scales().detach().cpu().numpy().astype(np.float32),
            state.quats().detach().cpu().numpy().astype(np.float32),
            opacities_np.astype(np.float32),
        )
        core.render_orbit(
            output_root / f"{epoch}_orbit.gif",
            means,
            state.quats(),
            state.scales(),
            state.opacities(),
            torch.tensor(mean_epoch_colors, dtype=torch.float32, device=device),
            frame_count=int(config["outputs"]["orbit_frames"]),
            size=int(config["outputs"]["orbit_size"]),
        )

    change_reports = _write_change_bundle(
        config,
        output_root / str(temporal["change_output"]),
        scene,
        epoch_maps,
        base_epoch,
    )

    report = {
        "schema": "satellite-3dgs-shared-temporal-report/v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": str(device),
        "epochs": epoch_order,
        "base_epoch": base_epoch,
        "view_count": len(prepared),
        "gaussian_count": state.count,
        "iterations": iterations,
        "warmup_iterations": warmup_iterations,
        "joint_iterations": iterations - warmup_iterations,
        "elapsed_seconds": elapsed,
        "appearance": {
            "mode": appearance_mode,
            "color_grid_size": (
                int(epoch_color_grids.shape[-1])
                if epoch_color_grids is not None
                else None
            ),
            "color_grid_abs_mean": (
                float(epoch_color_grids.detach().abs().mean().item())
                if epoch_color_grids is not None
                else None
            ),
            "color_grid_abs_p95": (
                float(
                    torch.quantile(
                        epoch_color_grids.detach().abs().flatten(), 0.95
                    ).item()
                )
                if epoch_color_grids is not None
                else None
            ),
        },
        "stable_prior": stable_metadata,
        "stable_change_weight": float(
            temporal.get("stable_change_weight", 0.0)
        ),
        "change_grid_size": change_grid_size,
        "change_parameters": change_reports,
        "epoch_color_gain": epoch_gain.detach().cpu().numpy().round(6).tolist(),
        "epoch_color_bias": epoch_bias.detach().cpu().numpy().round(6).tolist(),
        "camera_color_gain": {
            view.spec.name: camera_gain[index].detach().cpu().numpy().round(6).tolist()
            for index, view in enumerate(prepared)
        },
        "camera_color_bias": {
            view.spec.name: camera_bias[index].detach().cpu().numpy().round(6).tolist()
            for index, view in enumerate(prepared)
        },
        "metrics": metrics,
        "history": history,
        "peak_allocated_gib": peak_allocated,
        "peak_reserved_gib": peak_reserved,
        "scene": scene,
        "limitations": [
            "Only two same-track views are available per epoch.",
            "The shared temporal model uses a fixed Gaussian count; densification is disabled.",
            "No LiDAR or surveyed checkpoints are used.",
            "Change is relative to the selected base epoch after robust vertical bias removal.",
            "Training-view image metrics do not establish novel-view generalization.",
        ],
    }
    (output_root / "shared_temporal_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def _rasterize_layers(
    means: np.ndarray,
    colors: np.ndarray,
    opacities: np.ndarray,
    size: int,
    bounds_utm: tuple[float, float, float, float],
    height_origin_m: float,
) -> dict[str, np.ndarray]:
    means = np.asarray(means, dtype=np.float64)
    colors = np.asarray(colors, dtype=np.float64)
    opacities = np.asarray(opacities, dtype=np.float64)
    left, bottom, right, top = bounds_utm
    center_x = 0.5 * (left + right)
    center_y = 0.5 * (bottom + top)
    x = center_x + means[:, 0]
    y = center_y + means[:, 1]
    z = height_origin_m + means[:, 2]
    col = np.floor((x - left) / (right - left) * size).astype(np.int64)
    row = np.floor((top - y) / (top - bottom) * size).astype(np.int64)
    valid = (
        np.isfinite(z)
        & np.isfinite(colors).all(axis=1)
        & (opacities > 1e-4)
        & (col >= 0)
        & (col < size)
        & (row >= 0)
        & (row < size)
    )
    height_sum = np.zeros((size, size), dtype=np.float64)
    color_sum = np.zeros((size, size, 3), dtype=np.float64)
    weight = np.zeros((size, size), dtype=np.float64)
    np.add.at(height_sum, (row[valid], col[valid]), z[valid] * opacities[valid])
    np.add.at(weight, (row[valid], col[valid]), opacities[valid])
    for channel in range(3):
        np.add.at(
            color_sum[..., channel],
            (row[valid], col[valid]),
            colors[valid, channel] * opacities[valid],
        )
    occupied = weight > 1e-6
    height = np.full((size, size), np.nan, dtype=np.float32)
    color = np.full((size, size, 3), np.nan, dtype=np.float32)
    height[occupied] = (height_sum[occupied] / weight[occupied]).astype(np.float32)
    for channel in range(3):
        channel_values = color_sum[..., channel]
        color[..., channel][occupied] = (
            channel_values[occupied] / weight[occupied]
        ).astype(np.float32)
    valid_count = np.zeros((size, size), dtype=np.int32)
    np.add.at(valid_count, (row[valid], col[valid]), 1)
    return {
        "height": height,
        "color": color,
        "occupied": occupied,
        "count": valid_count,
        "weight": weight.astype(np.float32),
    }


def _write_geotiff(
    path: Path,
    array: np.ndarray,
    bounds_utm: tuple[float, float, float, float],
    crs: str,
    dtype: Any,
    nodata: float | int | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(array, dtype=dtype)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=from_bounds(*bounds_utm, data.shape[1], data.shape[0]),
        compress="deflate",
        nodata=nodata,
    ) as destination:
        destination.write(data, 1)


def _write_color_geotiff(
    path: Path,
    color: np.ndarray,
    bounds_utm: tuple[float, float, float, float],
    crs: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.moveaxis(np.asarray(color, dtype=np.float32), -1, 0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=3,
        dtype="float32",
        crs=crs,
        transform=from_bounds(*bounds_utm, data.shape[2], data.shape[1]),
        compress="deflate",
        nodata=np.nan,
    ) as destination:
        destination.write(data)


def _pair_change_metrics(
    base_maps: dict[str, np.ndarray],
    target_maps: dict[str, np.ndarray],
    pixel_size_m: float,
    threshold_sigmas: float,
    minimum_threshold_m: float,
    stable_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    common = base_maps["occupied"] & target_maps["occupied"]
    if common.sum() < 10:
        raise ValueError("Too few common occupied cells for temporal change analysis")
    raw = np.full_like(base_maps["height"], np.nan, dtype=np.float32)
    raw[common] = target_maps["height"][common] - base_maps["height"][common]
    raw_values = raw[common].astype(np.float64)
    bias = float(np.median(raw_values))
    centered = raw_values - bias
    robust_sigma = float(1.4826 * np.median(np.abs(centered - np.median(centered))))
    threshold = max(minimum_threshold_m, threshold_sigmas * robust_sigma)
    corrected = np.full_like(raw, np.nan, dtype=np.float32)
    corrected[common] = (raw[common] - bias).astype(np.float32)
    changed = common & (np.abs(corrected) >= threshold)
    color_diff = np.full_like(base_maps["height"], np.nan, dtype=np.float32)
    color_diff[common] = np.mean(
        np.abs(target_maps["color"][common] - base_maps["color"][common]),
        axis=1,
    ).astype(np.float32)
    stable_metrics: dict[str, Any] = {}
    if stable_mask is not None:
        stable_common = common & stable_mask
        if stable_common.any():
            stable_abs = np.abs(corrected[stable_common])
            stable_metrics = {
                "stable_cells": int(stable_common.sum()),
                "stable_fraction_of_common": float(
                    stable_common.sum() / max(common.sum(), 1)
                ),
                "stable_rms_m": float(
                    np.sqrt(np.mean(corrected[stable_common].astype(np.float64) ** 2))
                ),
                "stable_abs_median_m": float(np.median(stable_abs)),
                "stable_abs_p95_m": float(np.percentile(stable_abs, 95)),
                "stable_changed_cells": int(changed[stable_common].sum()),
                "stable_changed_fraction": float(changed[stable_common].mean()),
            }
    return {
        "common": common,
        "raw": raw,
        "corrected": corrected,
        "changed": changed,
        "color_difference": color_diff,
        "metrics": {
            "common_cells": int(common.sum()),
            "common_fraction": float(common.mean()),
            "raw_median_m": bias,
            "robust_sigma_m": robust_sigma,
            "change_threshold_m": threshold,
            "threshold_sigmas": threshold_sigmas,
            "changed_cells": int(changed.sum()),
            "changed_fraction_of_common": float(changed.sum() / max(common.sum(), 1)),
            "changed_area_m2": float(changed.sum() * pixel_size_m**2),
            "corrected_abs_median_m": float(np.median(np.abs(corrected[common]))),
            "corrected_abs_p95_m": float(np.percentile(np.abs(corrected[common]), 95)),
            "color_l1_median": float(np.median(color_diff[common])),
            "color_l1_p95": float(np.percentile(color_diff[common], 95)),
            "pixel_size_m": pixel_size_m,
            **stable_metrics,
        },
    }


def _save_change_overview(
    path: Path,
    base_maps: dict[str, np.ndarray],
    target_maps: dict[str, np.ndarray],
    change: dict[str, Any],
    base_epoch: str,
    target_epoch: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    finite = np.abs(change["corrected"][np.isfinite(change["corrected"])])
    scale = float(np.percentile(finite, 98)) if finite.size else 1.0
    scale = max(scale, float(change["metrics"]["change_threshold_m"]), 1.0)
    base_color = np.clip(np.nan_to_num(base_maps["color"], nan=0.0), 0, 1)
    target_color = np.clip(np.nan_to_num(target_maps["color"], nan=0.0), 0, 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    axes[0].imshow(base_color)
    axes[0].set_title(f"{base_epoch} 3DGS orthographic color")
    axes[1].imshow(target_color)
    axes[1].set_title(f"{target_epoch} 3DGS orthographic color")
    image = axes[2].imshow(
        change["corrected"],
        cmap="coolwarm",
        vmin=-scale,
        vmax=scale,
    )
    axes[2].set_title(f"{target_epoch} - {base_epoch} height (m)")
    fig.colorbar(image, ax=axes[2], shrink=0.8)
    for axis in axes:
        axis.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_change_bundle(
    config: dict[str, Any],
    output_root: Path,
    scene: dict[str, Any],
    epoch_maps: dict[str, dict[str, np.ndarray]],
    base_epoch: str,
) -> dict[str, Any]:
    temporal = config["temporal"]
    output_root.mkdir(parents=True, exist_ok=True)
    bounds = tuple(scene["aoi"]["bounds_utm"])
    crs = scene["aoi"]["utm_crs"]
    size = int(config["outputs"]["heightmap_size"])
    pixel_size = 2.0 * float(config["aoi"]["half_size_m"]) / size
    stable_mask = None
    stable_metadata = None
    stable_path = temporal.get("stable_mask")
    if stable_path:
        stable_tensor, stable_metadata = _load_stable_grid(
            Path(stable_path), bounds, crs, size
        )
        stable_mask = stable_tensor.numpy() >= 0.5
    reports: dict[str, Any] = {}
    for target_epoch, target_maps in epoch_maps.items():
        if target_epoch == base_epoch:
            continue
        pair_id = f"{base_epoch}_to_{target_epoch}"
        pair_root = output_root / pair_id
        pair_root.mkdir(parents=True, exist_ok=True)
        change = _pair_change_metrics(
            epoch_maps[base_epoch],
            target_maps,
            pixel_size,
            float(temporal.get("change_threshold_sigmas", 3.0)),
            float(temporal.get("min_change_threshold_m", 1.0)),
            stable_mask,
        )
        _write_geotiff(
            pair_root / "height_change_raw.tif",
            change["raw"],
            bounds,
            crs,
            np.float32,
            np.nan,
        )
        _write_geotiff(
            pair_root / "height_change.tif",
            change["corrected"],
            bounds,
            crs,
            np.float32,
            np.nan,
        )
        _write_geotiff(
            pair_root / "change_mask.tif",
            change["changed"].astype(np.uint8) * 255,
            bounds,
            crs,
            np.uint8,
            None,
        )
        _write_geotiff(
            pair_root / "common_mask.tif",
            change["common"].astype(np.uint8) * 255,
            bounds,
            crs,
            np.uint8,
            None,
        )
        _write_geotiff(
            pair_root / "image_change_l1.tif",
            change["color_difference"],
            bounds,
            crs,
            np.float32,
            np.nan,
        )
        _save_change_overview(
            pair_root / "change_overview.png",
            epoch_maps[base_epoch],
            target_maps,
            change,
            base_epoch,
            target_epoch,
        )
        report = {
            "schema": "satellite-3dgs-change-pair/v1",
            "base_epoch": base_epoch,
            "target_epoch": target_epoch,
            "bounds_utm": list(bounds),
            "crs": crs,
            "size": size,
            "metrics": change["metrics"],
            "stable_prior": stable_metadata,
            "limitations": [
                "Relative height change after robust median removal.",
                "No LiDAR, GCP, or independent geodetic truth is present.",
                "Image differences include illumination, season, and registration effects.",
            ],
        }
        (pair_root / "change_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        reports[pair_id] = report
    (output_root / "change_report.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return reports


def _reference_grid(
    config: dict[str, Any],
    scene: dict[str, Any],
) -> np.ndarray | None:
    path = config["geometry"].get("reference_dem")
    if not path:
        return None
    grid, _, _ = core.read_raster_grid(
        Path(path),
        tuple(scene["aoi"]["bounds_utm"]),
        scene["aoi"]["utm_crs"],
        int(config["geometry"]["prior_grid_size"]),
    )
    return grid


def run_shared_temporal(
    config: dict[str, Any],
    specs: list[core.ViewSpec],
    device: torch.device,
    prepare_only: bool = False,
) -> dict[str, Any]:
    epochs = _validate_temporal_inputs(specs)
    shared_config = _copy_config(config)
    shared_config["output"] = str(
        Path(config["output"]) / str(config["temporal"]["shared_output"])
    )
    shared_geometry = config["temporal"].get("shared_geometry")
    if isinstance(shared_geometry, dict):
        shared_config["geometry"] = core.deep_update(
            shared_config["geometry"], shared_geometry
        )
    shared_config["pipeline"] = "shared_temporal"
    Path(shared_config["output"]).mkdir(parents=True, exist_ok=True)
    (Path(shared_config["output"]) / "run_config.json").write_text(
        json.dumps(shared_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    prepared, points, colors, prior_strength, scene = core.prepare_scene(
        shared_config, specs, device
    )
    if prepare_only:
        return {
            "pipeline": "shared_temporal",
            "epochs": epochs,
            "prepared_views": len(prepared),
            "initial_gaussians": int(len(points)),
            "output": shared_config["output"],
        }
    report = _train_shared_temporal(
        shared_config,
        prepared,
        points,
        colors,
        prior_strength,
        scene,
        device,
    )
    return {
        "pipeline": "shared_temporal",
        "epochs": report["epochs"],
        "view_count": report["view_count"],
        "gaussian_count": report["gaussian_count"],
        "change": report["change_parameters"],
        "output": shared_config["output"],
    }


def _load_independent_maps(
    config: dict[str, Any],
    epoch_root: Path,
    mode: str,
    scene: dict[str, Any],
) -> dict[str, np.ndarray]:
    model_path = epoch_root / mode / f"gaussians_{mode}.npz"
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    with np.load(model_path) as model:
        return _rasterize_layers(
            model["means"],
            model["colors"],
            model["opacities"],
            int(config["outputs"]["heightmap_size"]),
            tuple(scene["aoi"]["bounds_utm"]),
            float(scene["aoi"]["height_origin_m"]),
        )


def run_independent_change(
    config: dict[str, Any],
    specs: list[core.ViewSpec],
    device: torch.device,
    prepare_only: bool = False,
) -> dict[str, Any]:
    epochs = _validate_temporal_inputs(specs)
    base_epoch = _select_base_epoch(config, epochs)
    independent_root = (
        Path(config["output"]) / str(config["temporal"]["independent_output"])
    )
    independent_root.mkdir(parents=True, exist_ok=True)
    mode = str(config["temporal"].get("independent_mode", "static"))
    if mode not in {"static", "dynamic"}:
        raise ValueError("temporal.independent_mode must be 'static' or 'dynamic'")
    geometry_overrides = config["temporal"].get("independent_geometry", {})

    epoch_maps: dict[str, dict[str, np.ndarray]] = {}
    epoch_reports: dict[str, Any] = {}
    common_scene: dict[str, Any] | None = None
    for epoch in epochs:
        epoch_config = _copy_config(config)
        epoch_config["pipeline"] = "single"
        epoch_config["training"]["modes"] = [mode]
        epoch_root = independent_root / epoch
        epoch_config["output"] = str(epoch_root)
        override = geometry_overrides.get(epoch, {})
        if override:
            epoch_config["geometry"] = core.deep_update(
                epoch_config["geometry"], override
            )
        epoch_root.mkdir(parents=True, exist_ok=True)
        (epoch_root / "run_config.json").write_text(
            json.dumps(epoch_config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        epoch_specs = [spec for spec in specs if spec.epoch == epoch]
        prepared, points, colors, prior_strength, scene = core.prepare_scene(
            epoch_config, epoch_specs, device
        )
        if common_scene is None:
            common_scene = scene
        else:
            if not np.allclose(
                scene["aoi"]["bounds_utm"],
                common_scene["aoi"]["bounds_utm"],
                rtol=0.0,
                atol=1e-6,
            ):
                raise ValueError("Independent epoch preparations produced different AOI bounds")
            if not math.isclose(
                float(scene["aoi"]["height_origin_m"]),
                float(common_scene["aoi"]["height_origin_m"]),
                rel_tol=0.0,
                abs_tol=1e-6,
            ):
                raise ValueError(
                    "Independent epochs require one explicit aoi.height_origin_m"
                )
        epoch_reports[epoch] = {
            "prepared_views": len(prepared),
            "initial_gaussians": int(len(points)),
        }
        if prepare_only:
            continue
        reference_grid = _reference_grid(epoch_config, scene)
        report = core.run_training_mode(
            mode,
            epoch_config,
            prepared,
            points,
            colors,
            prior_strength,
            float(scene["aoi"]["height_origin_m"]),
            tuple(scene["aoi"]["bounds_utm"]),
            reference_grid,
            scene,
            device,
        )
        epoch_reports[epoch].update(
            {
                "gaussian_count": report["gaussian_count"],
                "elapsed_seconds": report["elapsed_seconds"],
                "metrics": report["metrics"],
            }
        )
        epoch_maps[epoch] = _load_independent_maps(
            epoch_config, epoch_root, mode, scene
        )
        _write_geotiff(
            epoch_root / f"{epoch}_heightmap.tif",
            epoch_maps[epoch]["height"],
            tuple(scene["aoi"]["bounds_utm"]),
            scene["aoi"]["utm_crs"],
            np.float32,
            np.nan,
        )
        _write_color_geotiff(
            epoch_root / f"{epoch}_ortho_rgb.tif",
            epoch_maps[epoch]["color"],
            tuple(scene["aoi"]["bounds_utm"]),
            scene["aoi"]["utm_crs"],
        )

    if prepare_only:
        return {
            "pipeline": "independent_change",
            "epochs": epochs,
            "mode": mode,
            "prepared": epoch_reports,
            "output": str(independent_root),
        }
    if common_scene is None:
        raise RuntimeError("No independent epoch scene was prepared")
    change_reports = _write_change_bundle(
        config,
        independent_root / str(config["temporal"]["change_output"]),
        common_scene,
        epoch_maps,
        base_epoch,
    )
    report = {
        "schema": "satellite-3dgs-independent-change-report/v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "epochs": epochs,
        "base_epoch": base_epoch,
        "mode": mode,
        "models": epoch_reports,
        "change": change_reports,
        "limitations": [
            "Independent reconstructions can drift in geometry and Gaussian placement.",
            "The change map uses robust median offset removal but no external truth.",
            "This baseline is intended for comparison with shared temporal training.",
        ],
    }
    (independent_root / "independent_change_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "pipeline": "independent_change",
        "epochs": epochs,
        "mode": mode,
        "change": change_reports,
        "output": str(independent_root),
    }


def _compare_change_methods(
    root: Path,
    shared_reports: dict[str, Any],
    independent_reports: dict[str, Any],
) -> dict[str, Any]:
    comparison: dict[str, Any] = {
        "schema": "satellite-3dgs-change-method-comparison/v1",
        "pairs": {},
    }
    shared_root = root / "shared_temporal" / "change"
    independent_root = root / "independent_change" / "change"
    for pair_id in sorted(set(shared_reports) & set(independent_reports)):
        shared_tif = shared_root / pair_id / "height_change.tif"
        independent_tif = independent_root / pair_id / "height_change.tif"
        if not shared_tif.exists() or not independent_tif.exists():
            continue
        with rasterio.open(shared_tif) as source:
            shared = source.read(1)
            transform = source.transform
        with rasterio.open(independent_tif) as source:
            independent = source.read(
                1,
                out_shape=shared.shape,
                resampling=Resampling.bilinear,
            )
        common = np.isfinite(shared) & np.isfinite(independent)
        if common.sum() < 10:
            continue
        a = shared[common].astype(np.float64)
        b = independent[common].astype(np.float64)
        correlation = (
            float(np.corrcoef(a, b)[0, 1])
            if np.std(a) > 1e-9 and np.std(b) > 1e-9
            else None
        )
        comparison["pairs"][pair_id] = {
            "common_cells": int(common.sum()),
            "shared_abs_median_m": float(np.median(np.abs(a))),
            "independent_abs_median_m": float(np.median(np.abs(b))),
            "difference_mae_m": float(np.mean(np.abs(a - b))),
            "pearson": correlation,
            "transform": list(transform)[:6],
        }
    path = root / "change_method_comparison.json"
    path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return comparison


def run_temporal_pipeline(
    config: dict[str, Any],
    specs: list[core.ViewSpec],
    device: torch.device,
    prepare_only: bool = False,
) -> dict[str, Any]:
    _validate_temporal_inputs(specs)
    if config["aoi"].get("height_origin_m") is None:
        raise ValueError(
            "Temporal pipelines require aoi.height_origin_m so all epochs share one frame."
        )
    pipeline = config["pipeline"]
    summary: dict[str, Any] = {
        "pipeline": pipeline,
        "output": config["output"],
    }
    shared_reports = None
    independent_reports = None
    if pipeline in {"shared_temporal", "temporal_suite"}:
        shared = run_shared_temporal(config, specs, device, prepare_only)
        summary["shared_temporal"] = shared
        shared_reports = shared.get("change")
    if pipeline in {"independent_change", "temporal_suite"}:
        independent = run_independent_change(config, specs, device, prepare_only)
        summary["independent_change"] = independent
        independent_reports = independent.get("change")
    if (
        pipeline == "temporal_suite"
        and not prepare_only
        and shared_reports is not None
        and independent_reports is not None
    ):
        summary["method_comparison"] = _compare_change_methods(
            Path(config["output"]), shared_reports, independent_reports
        )
    return summary
