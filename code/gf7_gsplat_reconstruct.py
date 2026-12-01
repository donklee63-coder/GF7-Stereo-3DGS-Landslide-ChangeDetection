from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import cv2
import gsplat
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from PIL import Image
from pyproj import Transformer
from rasterio.transform import from_bounds
from scipy import ndimage


PROJECT_ROOT = Path(__file__).resolve().parent
REPRO_ROOT = Path(os.environ.get("GF7_REPRO_ROOT", PROJECT_ROOT.parent / "reproduction")).resolve()
CACHE_ROOT = REPRO_ROOT / "inputs" / "poc_run"
PREP_SUMMARY = CACHE_ROOT / "prep_summary.json"
DEFAULT_OUTPUT = REPRO_ROOT / "outputs" / "gf7_3dgs_2026-11-22"

EPOCHS = {
    "T1": {
        "date": "2020-03-21",
        "product_id": "L1A0000068105",
        "product_status": "SUSPECT",
    },
    "T2": {
        "date": "2021-01-10",
        "product_id": "L1A0000300248",
        "product_status": "USABLE_PAN_GEOMETRY",
    },
}

SEED = 20261122
DEVICE = torch.device("cuda")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rodrigues(values: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(values))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = values / theta
    cross = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return (
        np.eye(3)
        + math.sin(theta) * cross
        + (1.0 - math.cos(theta)) * (cross @ cross)
    )


def camera_from_params(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy, rx, ry, rz, tx, ty, tz = params
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :3] = rodrigues(np.asarray([rx, ry, rz], dtype=np.float64))
    viewmat[:3, 3] = np.asarray([tx, ty, tz], dtype=np.float32)
    intrinsic = np.asarray(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return viewmat, intrinsic


def project_local_points(
    points: np.ndarray,
    params: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fx, fy, cx, cy, rx, ry, rz, tx, ty, tz = params
    rotation = rodrigues(np.asarray([rx, ry, rz], dtype=np.float64))
    camera_points = points @ rotation.T + np.asarray([tx, ty, tz])
    u = fx * camera_points[:, 0] / camera_points[:, 2] + cx
    v = fy * camera_points[:, 1] / camera_points[:, 2] + cy
    return u, v, camera_points[:, 2]


def reconstruction_mask(
    cache: np.lib.npyio.NpzFile,
    params_index: int,
    width: int,
    height: int,
) -> np.ndarray:
    points = np.stack(
        [
            cache["grid_x"].ravel(),
            cache["grid_y"].ravel(),
            cache["heights"].ravel(),
        ],
        axis=1,
    ).astype(np.float64)
    params = cache[f"params{params_index}"]
    u, v, depth = project_local_points(points, params)
    finite = np.isfinite(u) & np.isfinite(v) & (depth > 0)
    uv = np.stack([u[finite], v[finite]], axis=1)
    uv = np.round(uv).astype(np.int32)
    uv[:, 0] = np.clip(uv[:, 0], 0, width - 1)
    uv[:, 1] = np.clip(uv[:, 1], 0, height - 1)
    hull = cv2.convexHull(uv)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    mask = cv2.erode(mask, np.ones((9, 9), dtype=np.uint8), iterations=1)
    if mask.mean() < 0.25:
        raise RuntimeError(f"Reconstruction mask covers only {mask.mean():.3%}")
    return mask.astype(bool)


def ssim_map(
    prediction: torch.Tensor,
    target: torch.Tensor,
    radius: int = 5,
) -> torch.Tensor:
    channels = prediction.shape[0]
    window_size = radius * 2 + 1
    coords = torch.arange(
        window_size, device=prediction.device, dtype=torch.float32
    )
    coords -= window_size // 2
    gaussian = torch.exp(-(coords**2) / (2.0 * 1.5**2))
    gaussian = gaussian / gaussian.sum()
    kernel = gaussian[:, None] @ gaussian[None, :]
    kernel = kernel[None, None].repeat(channels, 1, 1, 1)
    mu1 = F.conv2d(prediction[None], kernel, padding=radius, groups=channels)
    mu2 = F.conv2d(target[None], kernel, padding=radius, groups=channels)
    sigma1 = (
        F.conv2d(
            prediction[None] * prediction[None],
            kernel,
            padding=radius,
            groups=channels,
        )
        - mu1 * mu1
    )
    sigma2 = (
        F.conv2d(
            target[None] * target[None],
            kernel,
            padding=radius,
            groups=channels,
        )
        - mu2 * mu2
    )
    sigma12 = (
        F.conv2d(
            prediction[None] * target[None],
            kernel,
            padding=radius,
            groups=channels,
        )
        - mu1 * mu2
    )
    c1 = 0.01**2
    c2 = 0.03**2
    return (
        (2.0 * mu1 * mu2 + c1)
        * (2.0 * sigma12 + c2)
        / ((mu1**2 + mu2**2 + c1) * (sigma1 + sigma2 + c2))
    )[0]


def psnr(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    mse = torch.mean((prediction[:, mask] - target[:, mask]) ** 2).item()
    return 99.0 if mse < 1e-12 else float(10.0 * math.log10(1.0 / mse))


def render(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    viewmat: torch.Tensor,
    intrinsic: torch.Tensor,
    width: int,
    height: int,
    background: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    image, alpha, meta = gsplat.rasterization(
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmat[None],
        intrinsic[None],
        width,
        height,
        packed=True,
        backgrounds=background,
        render_mode="RGB",
        rasterize_mode="classic",
    )
    return image[0].permute(2, 0, 1), alpha[0, ..., 0], meta


def save_comparison(
    target: torch.Tensor,
    prediction: torch.Tensor,
    mask: torch.Tensor,
    path: Path,
) -> None:
    target_np = target.detach().cpu().permute(1, 2, 0).numpy()
    prediction_np = prediction.detach().cpu().permute(1, 2, 0).numpy()
    error = np.abs(prediction_np - target_np).mean(axis=2)
    error = np.clip(error / max(float(np.percentile(error[mask.cpu().numpy()], 99)), 1e-6), 0, 1)
    error_rgb = np.stack(
        [
            error,
            np.zeros_like(error),
            np.zeros_like(error),
        ],
        axis=2,
    )
    mask_rgb = np.repeat(mask.cpu().numpy()[..., None], 3, axis=2).astype(np.float32)
    prediction_masked = prediction_np * mask_rgb
    separator = np.ones((target_np.shape[0], 8, 3), dtype=np.float32)
    combined = np.concatenate(
        [target_np, separator, prediction_masked, separator, error_rgb],
        axis=1,
    )
    Image.fromarray(np.clip(combined * 255, 0, 255).astype(np.uint8)).save(path)


def write_gaussian_ply(
    path: Path,
    means: np.ndarray,
    colors: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
    opacities: np.ndarray,
) -> None:
    fields = [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("nx", "<f4"),
        ("ny", "<f4"),
        ("nz", "<f4"),
        ("f_dc_0", "<f4"),
        ("f_dc_1", "<f4"),
        ("f_dc_2", "<f4"),
    ]
    fields.extend([(f"f_rest_{index}", "<f4") for index in range(45)])
    fields.extend(
        [
            ("opacity", "<f4"),
            ("scale_0", "<f4"),
            ("scale_1", "<f4"),
            ("scale_2", "<f4"),
            ("rot_0", "<f4"),
            ("rot_1", "<f4"),
            ("rot_2", "<f4"),
            ("rot_3", "<f4"),
        ]
    )
    vertices = np.empty(len(means), dtype=fields)
    vertices["x"], vertices["y"], vertices["z"] = means.T
    vertices["nx"] = 0.0
    vertices["ny"] = 0.0
    vertices["nz"] = 0.0
    dc = (colors - 0.5) / 0.28209479177387814
    vertices["f_dc_0"], vertices["f_dc_1"], vertices["f_dc_2"] = dc.T
    for index in range(45):
        vertices[f"f_rest_{index}"] = 0.0
    opacity_clamped = np.clip(opacities, 1e-6, 1.0 - 1e-6)
    vertices["opacity"] = np.log(opacity_clamped / (1.0 - opacity_clamped))
    log_scales = np.log(np.maximum(scales, 1e-8))
    vertices["scale_0"], vertices["scale_1"], vertices["scale_2"] = log_scales.T
    vertices["rot_0"], vertices["rot_1"], vertices["rot_2"], vertices["rot_3"] = (
        rotations.T
    )
    with path.open("wb") as stream:
        header = [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(means)}",
            "property float x",
            "property float y",
            "property float z",
            "property float nx",
            "property float ny",
            "property float nz",
            "property float f_dc_0",
            "property float f_dc_1",
            "property float f_dc_2",
        ]
        header.extend(f"property float f_rest_{index}" for index in range(45))
        header.extend(
            [
                "property float opacity",
                "property float scale_0",
                "property float scale_1",
                "property float scale_2",
                "property float rot_0",
                "property float rot_1",
                "property float rot_2",
                "property float rot_3",
                "end_header",
            ]
        )
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        vertices.tofile(stream)


def write_heightmap(
    path: Path,
    means: np.ndarray,
    opacities: np.ndarray,
    georef: dict,
    height_origin: float,
    raster_size: int = 512,
) -> dict:
    center_lon = float(georef["center_lon_lat"][0])
    center_lat = float(georef["center_lon_lat"][1])
    half_size = float(georef["half_size_m"])
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32648", always_xy=True)
    center_e, center_n = to_utm.transform(center_lon, center_lat)
    bounds = (
        center_e - half_size,
        center_n - half_size,
        center_e + half_size,
        center_n + half_size,
    )
    pixel = 2.0 * half_size / raster_size
    x = center_e + means[:, 0]
    y = center_n + means[:, 1]
    z = means[:, 2] + height_origin
    col = np.floor((x - bounds[0]) / pixel).astype(np.int64)
    row = np.floor((bounds[3] - y) / pixel).astype(np.int64)
    valid = (
        (col >= 0)
        & (col < raster_size)
        & (row >= 0)
        & (row < raster_size)
        & np.isfinite(z)
    )
    sums = np.zeros((raster_size, raster_size), dtype=np.float64)
    weights = np.zeros((raster_size, raster_size), dtype=np.float64)
    np.add.at(sums, (row[valid], col[valid]), z[valid] * opacities[valid])
    np.add.at(weights, (row[valid], col[valid]), opacities[valid])
    height = np.full((raster_size, raster_size), np.nan, dtype=np.float32)
    occupied = weights > 1e-6
    height[occupied] = (sums[occupied] / weights[occupied]).astype(np.float32)
    if not occupied.any():
        raise RuntimeError("No Gaussians landed in the height raster")
    nearest = ndimage.distance_transform_edt(
        ~np.isfinite(height), return_distances=False, return_indices=True
    )
    height = height[tuple(nearest)]
    transform = from_bounds(*bounds, raster_size, raster_size)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=raster_size,
        height=raster_size,
        count=1,
        dtype="float32",
        crs="EPSG:32648",
        transform=transform,
        nodata=np.nan,
        compress="deflate",
    ) as destination:
        destination.write(height, 1)
    return {
        "bounds_utm": list(bounds),
        "pixel_size_m": pixel,
        "height_percentiles_m": np.percentile(height, [1, 50, 99]).round(3).tolist(),
        "occupied_fraction": float(occupied.mean()),
    }


def save_checkpoint(
    path: Path,
    means: torch.Tensor,
    colors: torch.Tensor,
    log_scales: torch.Tensor,
    raw_quats: torch.Tensor,
    opacity_logits: torch.Tensor,
    iteration: int,
) -> None:
    quats = raw_quats / torch.linalg.norm(raw_quats, dim=1, keepdim=True).clamp_min(
        1e-8
    )
    np.savez_compressed(
        path,
        iteration=np.asarray(iteration),
        means=means.detach().cpu().numpy().astype(np.float32),
        colors=colors.detach().cpu().numpy().astype(np.float32),
        log_scales=log_scales.detach().cpu().numpy().astype(np.float32),
        quats=quats.detach().cpu().numpy().astype(np.float32),
        opacity_logits=opacity_logits.detach().cpu().numpy().astype(np.float32),
    )


def render_orbit(
    output_path: Path,
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    frame_count: int = 32,
    size: int = 384,
) -> None:
    center = torch.tensor([0.0, 0.0, 0.0], device=DEVICE)
    world_up = torch.tensor([0.0, 0.0, 1.0], device=DEVICE)
    focal = size / (2.0 * math.tan(math.radians(52.0) / 2.0))
    intrinsic = torch.tensor(
        [[focal, 0.0, size / 2.0], [0.0, focal, size / 2.0], [0.0, 0.0, 1.0]],
        device=DEVICE,
    )
    frames = []
    for angle in np.linspace(0, 2.0 * np.pi, frame_count, endpoint=False):
        eye = torch.tensor(
            [
                1050.0 * math.cos(float(angle)),
                -1050.0 * math.sin(float(angle)),
                850.0,
            ],
            dtype=torch.float32,
            device=DEVICE,
        )
        forward = (center - eye)
        forward = forward / forward.norm()
        right = torch.linalg.cross(forward, world_up)
        right = right / right.norm()
        down = torch.linalg.cross(forward, right)
        rotation = torch.stack([right, down, forward], dim=0)
        viewmat = torch.eye(4, device=DEVICE)
        viewmat[:3, :3] = rotation
        viewmat[:3, 3] = -rotation @ eye
        background = torch.tensor([0.025, 0.025, 0.025], device=DEVICE)
        with torch.no_grad():
            image, _, _ = render(
                means,
                quats,
                scales,
                opacities,
                colors,
                viewmat,
                intrinsic,
                size,
                size,
                background,
            )
        image_np = (
            image.detach().clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255
        ).astype(np.uint8)
        frames.append(Image.fromarray(image_np))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=120,
        loop=0,
    )


def train_epoch(
    tag: str,
    iterations: int,
    output_root: Path,
    prep: dict,
) -> dict:
    cache_path = CACHE_ROOT / f"{tag}_gs_cache.npz"
    cache = np.load(cache_path)
    if (
        int(cache["size0"][0]) != int(cache["size1"][0])
        or int(cache["size0"][1]) != int(cache["size1"][1])
    ):
        raise RuntimeError("This implementation expects equal image dimensions")
    height = int(cache["size0"][0])
    width = int(cache["size0"][1])

    epoch_root = output_root / tag
    checkpoint_root = epoch_root / "checkpoints"
    epoch_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    means0 = torch.tensor(cache["means"], dtype=torch.float32, device=DEVICE)
    colors0 = torch.tensor(cache["colors"], dtype=torch.float32, device=DEVICE)
    targets_np = [cache["target0"], cache["target1"]]
    targets = [
        torch.tensor(item, dtype=torch.float32, device=DEVICE).permute(2, 0, 1)
        for item in targets_np
    ]
    masks_np = [
        reconstruction_mask(cache, index, width, height) for index in range(2)
    ]
    masks = [torch.tensor(item, device=DEVICE) for item in masks_np]
    for index, item in enumerate(masks_np):
        Image.fromarray((item * 255).astype(np.uint8)).save(
            epoch_root / f"view{index}_mask.png"
        )

    cameras = []
    for index in range(2):
        viewmat_np, intrinsic_np = camera_from_params(cache[f"params{index}"])
        cameras.append(
            (
                torch.tensor(viewmat_np, device=DEVICE),
                torch.tensor(intrinsic_np, device=DEVICE),
            )
        )

    mean_delta = torch.zeros_like(means0, requires_grad=True)
    colors = colors0.clone().requires_grad_(True)
    log_scales = torch.log(
        torch.tensor([2.0, 2.0, 1.1], device=DEVICE)
        .repeat(len(means0), 1)
        .clone()
    ).requires_grad_(True)
    raw_quats = torch.zeros((len(means0), 4), device=DEVICE)
    raw_quats[:, 0] = 1.0
    raw_quats.requires_grad_(True)
    opacity_logits = torch.full(
        (len(means0), 1), 1.4, dtype=torch.float32, device=DEVICE
    ).requires_grad_(True)
    background = torch.tensor([0.05, 0.05, 0.05], device=DEVICE)
    optimizer = torch.optim.Adam(
        [
            {"params": [mean_delta], "lr": 0.11},
            {"params": [colors], "lr": 0.012},
            {"params": [log_scales], "lr": 0.006},
            {"params": [raw_quats], "lr": 0.0015},
            {"params": [opacity_logits], "lr": 0.02},
        ]
    )

    history = []
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    for iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        means = means0 + mean_delta
        scales = torch.exp(log_scales)
        quats = raw_quats / torch.linalg.norm(
            raw_quats, dim=1, keepdim=True
        ).clamp_min(1e-8)
        opacities = torch.sigmoid(opacity_logits)[:, 0]

        photometric = torch.zeros((), device=DEVICE)
        for (viewmat, intrinsic), target, mask in zip(cameras, targets, masks):
            prediction, alpha, _ = render(
                means,
                quats,
                scales,
                opacities,
                colors,
                viewmat,
                intrinsic,
                width,
                height,
                background,
            )
            valid = mask[None].expand_as(prediction)
            l1 = torch.abs(prediction - target)[valid].mean()
            current_ssim = ssim_map(prediction, target)
            dssim = 1.0 - current_ssim[:, mask].mean()
            coverage = (1.0 - alpha[mask]).mean()
            photometric = photometric + l1 + 0.18 * dssim + 0.001 * coverage

        xy_prior = F.smooth_l1_loss(
            mean_delta[:, :2],
            torch.zeros_like(mean_delta[:, :2]),
            beta=4.0,
        )
        z_prior = F.smooth_l1_loss(
            mean_delta[:, 2],
            torch.zeros_like(mean_delta[:, 2]),
            beta=12.0,
        )
        scale_prior = (
            (log_scales[:, :2] - math.log(2.0)).abs().mean()
            + 0.2 * (log_scales[:, 2] - math.log(1.1)).abs().mean()
        )
        loss = photometric + 0.012 * xy_prior + 0.002 * z_prior + 0.0005 * scale_prior
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            colors.clamp_(0.01, 0.99)
            log_scales.clamp_(math.log(0.25), math.log(12.0))
            opacity_logits.clamp_(-3.0, 4.0)
            mean_delta[:, 0].clamp_(-15.0, 15.0)
            mean_delta[:, 1].clamp_(-15.0, 15.0)
            mean_delta[:, 2].clamp_(-120.0, 120.0)

        if iteration % 100 == 0 or iteration == iterations - 1:
            record = {
                "iteration": iteration,
                "loss": float(loss.detach().item()),
                "photometric": float(photometric.detach().item()),
                "mean_abs_xy_delta_m": float(mean_delta[:, :2].abs().mean().item()),
                "mean_abs_z_delta_m": float(mean_delta[:, 2].abs().mean().item()),
                "allocated_gib": torch.cuda.memory_allocated() / 1024**3,
                "reserved_gib": torch.cuda.memory_reserved() / 1024**3,
            }
            history.append(record)
            print(
                f"{tag} {iteration:04d}/{iterations} loss={record['loss']:.5f} "
                f"photo={record['photometric']:.5f} "
                f"|xy|={record['mean_abs_xy_delta_m']:.3f}m "
                f"|z|={record['mean_abs_z_delta_m']:.3f}m "
                f"mem={record['reserved_gib']:.2f}GiB"
            )
        if iteration in {999, 1999} and iteration + 1 < iterations:
            save_checkpoint(
                checkpoint_root / f"{tag}_iter_{iteration + 1:05d}.npz",
                means0 + mean_delta,
                colors,
                log_scales,
                raw_quats,
                opacity_logits,
                iteration + 1,
            )
    end_event.record()
    torch.cuda.synchronize()
    elapsed_seconds = start_event.elapsed_time(end_event) / 1000.0

    means = (means0 + mean_delta).detach()
    scales = torch.exp(log_scales).detach()
    quats = raw_quats / torch.linalg.norm(raw_quats, dim=1, keepdim=True).clamp_min(
        1e-8
    )
    quats = quats.detach()
    opacities = torch.sigmoid(opacity_logits)[:, 0].detach()
    colors = colors.detach().clamp(0, 1)

    metrics = {}
    for index, ((viewmat, intrinsic), target, mask) in enumerate(
        zip(cameras, targets, masks)
    ):
        with torch.no_grad():
            prediction, alpha, meta = render(
                means,
                quats,
                scales,
                opacities,
                colors,
                viewmat,
                intrinsic,
                width,
                height,
                background,
            )
        metrics[f"view{index}"] = {
            "masked_psnr_db": psnr(prediction, target, mask),
            "masked_ssim": float(
                ssim_map(prediction, target)[:, mask].mean().item()
            ),
            "masked_l1": float(
                torch.abs(prediction - target)[mask[None].expand_as(prediction)]
                .mean()
                .item()
            ),
            "unmasked_psnr_db": float(
                10.0
                * math.log10(
                    1.0
                    / max(
                        torch.mean((prediction - target) ** 2).item(),
                        1e-12,
                    )
                )
            ),
            "mean_alpha": float(alpha.mean().item()),
            "visible_gaussians": int(
                (meta["radii"] > 0).all(dim=-1).sum().item()
            ),
            "mask_fraction": float(mask.float().mean().item()),
        }
        save_comparison(
            target,
            prediction,
            mask,
            epoch_root / f"view{index}_comparison.png",
        )

    final_checkpoint = checkpoint_root / f"{tag}_final.npz"
    save_checkpoint(
        final_checkpoint,
        means,
        colors,
        log_scales,
        raw_quats,
        opacity_logits,
        iterations,
    )
    model_npz = epoch_root / f"{tag}_gaussians.npz"
    np.savez_compressed(
        model_npz,
        means=means.cpu().numpy().astype(np.float32),
        colors=colors.cpu().numpy().astype(np.float32),
        scales=scales.cpu().numpy().astype(np.float32),
        quats=quats.cpu().numpy().astype(np.float32),
        opacities=opacities.cpu().numpy().astype(np.float32),
    )
    write_gaussian_ply(
        epoch_root / f"{tag}_gaussians.ply",
        means.cpu().numpy().astype(np.float32),
        colors.cpu().numpy().astype(np.float32),
        scales.cpu().numpy().astype(np.float32),
        quats.cpu().numpy().astype(np.float32),
        opacities.cpu().numpy().astype(np.float32),
    )

    cameras_manifest = prep["cameras"][tag]
    height_origin = float(cameras_manifest["frame_origin"]["height0"])
    heightmap_meta = write_heightmap(
        epoch_root / f"{tag}_heightmap.tif",
        means.cpu().numpy().astype(np.float32),
        opacities.cpu().numpy().astype(np.float32),
        prep["aoi"],
        height_origin,
    )
    render_orbit(
        epoch_root / f"{tag}_orbit.gif",
        means,
        quats,
        scales,
        opacities,
        colors,
    )

    report = {
        "schema": "gf7-gsplat-reconstruction/v1",
        "epoch": tag,
        "date": EPOCHS[tag]["date"],
        "product_id": EPOCHS[tag]["product_id"],
        "product_status": EPOCHS[tag]["product_status"],
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "gsplat": gsplat.__version__,
        "seed": SEED,
        "iterations": iterations,
        "elapsed_seconds": elapsed_seconds,
        "gaussian_count": int(len(means)),
        "camera_source": "fixed RPC-derived pinhole cameras",
        "geometry_initialization": "ASP DSM + dense local Gaussian grid",
        "frame_origin": cameras_manifest["frame_origin"],
        "metrics": metrics,
        "heightmap": heightmap_meta,
        "mean_abs_xy_delta_m": float(mean_delta[:, :2].abs().mean().item()),
        "mean_abs_z_delta_m": float(mean_delta[:, 2].abs().mean().item()),
        "peak_allocated_gib": max(item["allocated_gib"] for item in history),
        "peak_reserved_gib": max(item["reserved_gib"] for item in history),
        "history": history,
        "source_cache": str(cache_path),
        "source_cache_sha256": sha256_file(cache_path),
        "limitations": [
            "Only two PAN views are available for this epoch.",
            "The reported image metrics are training-view metrics, not novel-view proof.",
            "T1 2020 product is marked SUSPECT because the source TIFF was rewritten and its XML/RPB corners fail validation.",
            "The local ENU frame is not survey-grade georeferencing.",
        ],
    }
    (epoch_root / f"{tag}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({key: report[key] for key in ("epoch", "metrics", "elapsed_seconds")}, indent=2))
    del (
        means0,
        targets,
        masks,
        cameras,
        mean_delta,
        colors,
        log_scales,
        raw_quats,
        opacity_logits,
    )
    torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", nargs="+", default=["T1", "T2"], choices=["T1", "T2"])
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)

    prep = json.loads(PREP_SUMMARY.read_text(encoding="utf-8"))
    started = time.time()
    reports = {}
    for tag in args.tags:
        reports[tag] = train_epoch(tag, args.iterations, args.output, prep)

    summary = {
        "schema": "gf7-gsplat-reconstruction-run/v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "output_root": str(args.output),
        "iterations": args.iterations,
        "epochs": reports,
        "elapsed_seconds_total": time.time() - started,
        "scope": "Two GF7 PAN views per epoch; fixed RPC-derived cameras; ASP DSM initialization.",
        "warning": "The result is a satellite 3DGS proof of concept, not a survey or multi-view benchmark.",
    }
    (args.output / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
