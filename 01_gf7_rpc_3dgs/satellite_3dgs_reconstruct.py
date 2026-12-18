# Release only: machine-specific input roots now point to local_data/ (see README).
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import cv2
import laspy
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from PIL import Image
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from rasterio.windows import Window
from scipy import ndimage


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RPC_TOOLS_DIR = Path(
    os.environ.get(
        "SATELLITE_3DGS_RPC_TOOLS",
        PROJECT_ROOT / "local_data" / "rpc_tools",
    )
)
if not (DEFAULT_RPC_TOOLS_DIR / "rpc_tools.py").exists():
    local_rpc_tools = PROJECT_ROOT / "work" / "rpc_tools.py"
    if local_rpc_tools.exists():
        DEFAULT_RPC_TOOLS_DIR = local_rpc_tools.parent
    else:
        raise RuntimeError(
            "rpc_tools.py was not found. Set SATELLITE_3DGS_RPC_TOOLS to "
            "the directory containing rpc_tools.py."
        )
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(DEFAULT_RPC_TOOLS_DIR))

from rpc_tools import (  # noqa: E402
    RPCModel,
    fit_pinhole,
    localize_vec,
    read_rpc_txt,
    validate_fit,
)
import gf7_t2_tieba_dynamic_3dgs as geo3d  # noqa: E402
import gf7_gsplat_reconstruct as gsplat_utils  # noqa: E402
from gf7_gsplat_reconstruct import (  # noqa: E402
    psnr,
    render_orbit,
    save_checkpoint,
    save_comparison,
    ssim_map,
    write_gaussian_ply,
)


DEFAULTS: dict[str, Any] = {
    "pipeline": "single",
    "views": [],
    "output": None,
    "device": "cuda",
    "aoi": {
        "center_lon": None,
        "center_lat": None,
        "half_size_m": 500.0,
        "utm_epsg": None,
        "height_origin_m": None,
    },
    "geometry": {
        "dsm": None,
        "laz": None,
        "laz_epsg": None,
        "reference_dem": None,
        "reference_vertical_datum": "unknown",
        "prior_grid_size": 512,
        "z_padding_fraction": 0.08,
    },
    "preprocess": {
        "image_size": 512,
        "band": None,
        "histogram_clip": [2.0, 98.0],
        "crop_margin": 0.12,
        "fit_grid_xy": 11,
        "fit_grid_z": 5,
        "mask_erode_px": 5,
    },
    "initialization": {
        "max_points": 300_000,
        "height_mad_sigma": 4.5,
        "height_gate_min_m": 35.0,
        "height_gate_max_m": 120.0,
        "selection_edge_weight": 3.0,
    },
    "training": {
        "modes": ["static", "dynamic"],
        "iterations": 1500,
        "seed": 20261125,
        "initial_scale_m": [1.35, 1.35, 0.75],
        "initial_opacity_logit": 1.4,
        "max_gaussians": 400_000,
        "densify_intervals": [300, 600, 900, 1200],
        "checkpoint_iterations": [500, 1000],
        "log_interval": 50,
        "learning_rates": {
            "mean": 0.055,
            "color": 0.010,
            "log_scale": 0.005,
            "quaternion": 0.0012,
            "opacity": 0.016,
        },
        "loss": {
            "l1": 1.0,
            "dssim": 0.18,
            "coverage": 0.001,
            "xy_prior": 0.004,
            "z_prior": 0.0008,
            "scale_prior": 0.0002,
        },
        "clamps": {
            "color_min": 0.01,
            "color_max": 0.99,
            "scale_min_m": 0.12,
            "scale_max_m": 18.0,
            "opacity_logit_min": -8.0,
            "opacity_logit_max": 6.0,
            "xy_delta_max_m": 35.0,
            "z_delta_max_m": 90.0,
        },
    },
    "outputs": {
        "heightmap_size": 512,
        "orbit_frames": 32,
        "orbit_size": 384,
        "background": [0.05, 0.05, 0.05],
    },
    "temporal": {
        "base_epoch": None,
        "appearance_mode": "per_gaussian",
        "color_grid_size": 64,
        "color_grid_lr": 0.020,
        "color_grid_l1": 0.0020,
        "color_grid_tv": 0.010,
        "color_residual_max": 0.35,
        "change_grid_size": 64,
        "warmup_fraction": 0.20,
        "freeze_shared_geometry_after_warmup": True,
        "freeze_shared_color_after_warmup": True,
        "stable_mask": None,
        "stable_change_weight": 0.0,
        "epoch_color_lr": 0.003,
        "camera_color_lr": 0.010,
        "change_lr": 0.050,
        "change_l1": 0.0015,
        "change_tv": 0.012,
        "change_max_m": 60.0,
        "change_threshold_sigmas": 3.0,
        "min_change_threshold_m": 1.0,
        "independent_mode": "static",
        "shared_output": "shared_temporal",
        "independent_output": "independent_change",
        "change_output": "change",
    },
}


STANDARD_XML_SCALARS = {
    "LINE_OFF": "LINEOFFSET",
    "SAMP_OFF": "SAMPOFFSET",
    "LAT_OFF": "LATOFFSET",
    "LONG_OFF": "LONGOFFSET",
    "HEIGHT_OFF": "HEIGHTOFFSET",
    "LINE_SCALE": "LINESCALE",
    "SAMP_SCALE": "SAMPSCALE",
    "LAT_SCALE": "LATSCALE",
    "LONG_SCALE": "LONGSCALE",
    "HEIGHT_SCALE": "HEIGHTSCALE",
}
STANDARD_XML_VECTORS = {
    "LINE_NUM_COEFF": ("LINENUMCOEFList", "LINENUMCOEF"),
    "LINE_DEN_COEFF": ("LINEDENCOEFList", "LINEDENCOEF"),
    "SAMP_NUM_COEFF": ("SAMPNUMCOEFList", "SAMPNUMCOEF"),
    "SAMP_DEN_COEFF": ("SAMPDENCOEFList", "SAMPDENCOEF"),
}


@dataclass
class ViewSpec:
    name: str
    image_path: Path
    rpc_path: Path
    rpc_format: str
    bands: int | list[int] | None
    epoch: str = "single"


@dataclass
class PreparedView:
    spec: ViewSpec
    rpc: Any
    rpc_metadata: dict[str, Any]
    camera: geo3d.Camera
    target: np.ndarray
    valid: np.ndarray
    crop: list[int]
    source_size: tuple[int, int]
    target_size: tuple[int, int]


def deep_update(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in incoming.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(value: str | Path | None, base_dir: Path) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


def parse_standard_rpc_xml(path: Path) -> dict[str, float]:
    root = ET.parse(path).getroot()
    image = root.find(".//IMAGE")
    if image is None:
        raise ValueError(f"Missing IMAGE element in RPC XML: {path}")
    values: dict[str, float] = {}
    for key, tag in STANDARD_XML_SCALARS.items():
        text_value = image.findtext(tag)
        if text_value is None:
            raise ValueError(f"Missing {tag} in {path}")
        values[key] = float(text_value)
    for prefix, (list_tag, coefficient_tag) in STANDARD_XML_VECTORS.items():
        coefficient_aliases = [coefficient_tag]
        list_aliases = [list_tag]
        if coefficient_tag == "SAMPDENCOEF":
            coefficient_aliases.extend(["SAMPNDENCOEF"])
            list_aliases.extend(["SAMPNDENCOEFList"])
        text_value = None
        for current_list in list_aliases:
            for current_coefficient in coefficient_aliases:
                text_value = image.findtext(
                    f"./{current_list}/{current_coefficient}"
                )
                if text_value is not None:
                    break
            if text_value is not None:
                break
        if text_value is None:
            raise ValueError(f"Missing {coefficient_tag} in {path}")
        coefficients = [float(value) for value in text_value.split()]
        if len(coefficients) != 20:
            raise ValueError(f"{coefficient_tag} has {len(coefficients)} values")
        for index, value in enumerate(coefficients, start=1):
            values[f"{prefix}_{index}"] = value
    return values


def find_auto_rpc(image_path: Path) -> Path:
    candidates = [
        image_path.with_suffix(".rpb"),
        image_path.with_suffix(".RPC"),
        image_path.with_suffix(".xml"),
        image_path.with_suffix(".rpc"),
        image_path.with_suffix(".txt"),
    ]
    existing = [path for path in candidates if path.exists()]
    if len(existing) != 1:
        raise FileNotFoundError(
            f"Cannot choose one RPC for {image_path}; found {existing}"
        )
    return existing[0]


def load_rpc_model(spec: ViewSpec) -> tuple[Any, dict[str, Any]]:
    rpc_format = spec.rpc_format.lower()
    if rpc_format == "auto":
        rpc_format = "gf7_rpb" if spec.rpc_path.suffix.lower() == ".rpb" else "standard"
    metadata = {
        "path": str(spec.rpc_path),
        "sha256": sha256_file(spec.rpc_path),
        "format": rpc_format,
    }
    if rpc_format in {"gf7", "gf7_rpb", "rpb"}:
        values = geo3d.rpb_to_dict(spec.rpc_path)
        model = geo3d.GF7RPC(values)
        metadata["polynomial_order"] = "GF7 custom"
    elif rpc_format in {"gf7_xml", "asp_gf7_xml"}:
        values = parse_standard_rpc_xml(spec.rpc_path)
        model = geo3d.GF7RPC(values)
        metadata["polynomial_order"] = "GF7 custom in RPC00B XML tags"
    elif rpc_format in {"standard", "rpc00b"}:
        if spec.rpc_path.suffix.lower() == ".xml":
            values = parse_standard_rpc_xml(spec.rpc_path)
        else:
            values = read_rpc_txt(spec.rpc_path)
        model = RPCModel(values)
        metadata["polynomial_order"] = "RPC00B"
    else:
        raise ValueError(f"Unsupported RPC format: {spec.rpc_format}")
    return model, metadata


def infer_image_center(
    specs: list[ViewSpec],
    models: list[Any],
    sizes: list[tuple[int, int]],
    height_m: float,
) -> tuple[float, float]:
    lon_values = []
    lat_values = []
    for model, (height_px, width_px) in zip(models, sizes):
        lon, lat = localize_vec(
            model,
            np.asarray((height_px - 1.0) / 2.0),
            np.asarray((width_px - 1.0) / 2.0),
            height_m,
        )
        if not np.isfinite(lon) or not np.isfinite(lat):
            raise RuntimeError("Failed to infer scene center from an image center")
        lon_values.append(float(lon))
        lat_values.append(float(lat))
    return float(np.median(lon_values)), float(np.median(lat_values))


def choose_utm_crs(lon: float, lat: float, override: int | None) -> CRS:
    if override is not None:
        return CRS.from_epsg(int(override))
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = min(max(zone, 1), 60)
    epsg = (32600 if lat >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


def read_raster_grid(
    path: Path,
    bounds: tuple[float, float, float, float],
    utm_crs: str,
    size: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    left, bottom, right, top = bounds
    transform = from_bounds(left, bottom, right, top, size, size)
    with rasterio.open(path) as source:
        if source.crs is None:
            raise ValueError(f"Raster has no CRS: {path}")
        raw = np.full((size, size), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(source, 1),
            destination=raw,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=transform,
            dst_crs=utm_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
            num_threads=4,
        )
        valid = np.isfinite(raw)
        metadata = {
            "path": str(path),
            "sha256": sha256_file(path),
            "source_crs": source.crs.to_string(),
            "bounds_utm": list(bounds),
            "grid_size": size,
            "valid_fraction": float(valid.mean()),
            "nodata": source.nodata,
        }
    if not valid.any():
        raise ValueError(f"Raster has no valid data over AOI: {path}")
    filled = raw.copy()
    if not valid.all():
        nearest = ndimage.distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        filled = filled[tuple(nearest)]
    finite = raw[valid]
    metadata["percentiles_m"] = np.percentile(
        finite, [0, 1, 5, 50, 95, 99, 100]
    ).round(4).tolist()
    return filled.astype(np.float32), valid, metadata


def rasterize_point_grid(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    bounds: tuple[float, float, float, float],
    size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    left, bottom, right, top = bounds
    col = np.floor((x - left) / (right - left) * size).astype(np.int64)
    row = np.floor((top - y) / (top - bottom) * size).astype(np.int64)
    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & (col >= 0)
        & (col < size)
        & (row >= 0)
        & (row < size)
    )
    if not valid.any():
        raise ValueError("No initialization points fall inside the AOI grid")
    sums = np.zeros((size, size), dtype=np.float64)
    counts = np.zeros((size, size), dtype=np.float64)
    np.add.at(sums, (row[valid], col[valid]), z[valid])
    np.add.at(counts, (row[valid], col[valid]), 1.0)
    occupied = counts > 0
    grid = np.empty((size, size), dtype=np.float32)
    grid[occupied] = (sums[occupied] / counts[occupied]).astype(np.float32)
    if not occupied.all():
        nearest = ndimage.distance_transform_edt(
            ~occupied, return_distances=False, return_indices=True
        )
        grid = grid[tuple(nearest)]
    return grid, {
        "grid_size": size,
        "occupied_fraction": float(occupied.mean()),
        "point_count": int(valid.sum()),
    }


def load_laz_points_safe(
    path: Path,
    bounds: tuple[float, float, float, float],
    cap: int,
    utm_crs: str,
    declared_source_epsg: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    left, bottom, right, top = bounds
    chunks_xyz = []
    chunks_rgb = []
    total_scanned = 0
    with laspy.open(path) as reader:
        dimensions = set(reader.header.point_format.dimension_names)
        source_crs = reader.header.parse_crs()
        if source_crs is None and declared_source_epsg is None:
            raise ValueError(
                f"LAZ has no CRS: {path}. Set geometry.laz_epsg explicitly."
            )
        source_crs_text = (
            source_crs.to_string()
            if source_crs is not None
            else f"EPSG:{int(declared_source_epsg)}"
        )
        effective_crs = (
            source_crs
            if source_crs is not None
            else CRS.from_epsg(int(declared_source_epsg))
        )
        transformer = None
        if effective_crs.to_string() != utm_crs:
            transformer = Transformer.from_crs(
                effective_crs, utm_crs, always_xy=True
            )
        for chunk in reader.chunk_iterator(1_000_000):
            x = np.asarray(chunk.x)
            y = np.asarray(chunk.y)
            z = np.asarray(chunk.z)
            if transformer is not None:
                x, y = transformer.transform(x, y)
                x = np.asarray(x)
                y = np.asarray(y)
            total_scanned += len(x)
            selected = (
                np.isfinite(x)
                & np.isfinite(y)
                & np.isfinite(z)
                & (x >= left)
                & (x <= right)
                & (y >= bottom)
                & (y <= top)
            )
            if not selected.any():
                continue
            chunks_xyz.append(
                np.stack([x[selected], y[selected], z[selected]], axis=1)
            )
            if {"red", "green", "blue"}.issubset(dimensions):
                chunks_rgb.append(
                    np.stack(
                        [
                            np.asarray(chunk.red[selected], dtype=np.float32),
                            np.asarray(chunk.green[selected], dtype=np.float32),
                            np.asarray(chunk.blue[selected], dtype=np.float32),
                        ],
                        axis=1,
                    )
                )
    if not chunks_xyz:
        raise ValueError(f"No LAZ points inside AOI: {path}")
    xyz = np.concatenate(chunks_xyz, axis=0)
    rgb = np.concatenate(chunks_rgb, axis=0) if chunks_rgb else None
    report = {
        "path": str(path),
        "sha256": sha256_file(path),
        "source_crs": source_crs_text,
        "assumed_source_crs": (
            f"EPSG:{int(declared_source_epsg)}"
            if source_crs is None and declared_source_epsg is not None
            else None
        ),
        "coordinates_transformed_to": utm_crs,
        "scanned_points": total_scanned,
        "aoi_points": int(len(xyz)),
        "color_fields_present": rgb is not None,
    }
    if len(xyz) > cap:
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(len(xyz), cap, replace=False))
        xyz = xyz[selected]
        if rgb is not None:
            rgb = rgb[selected]
        report["subsampled_to"] = cap
    return xyz.astype(np.float32), rgb, report


def linear_percentile_sample(
    values: np.ndarray,
    target: int,
    weights: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    if len(values) <= target:
        return np.arange(len(values))
    rng = np.random.default_rng(seed)
    if weights is None or not np.isfinite(weights).any() or weights.sum() <= 0:
        return np.sort(rng.choice(len(values), target, replace=False))
    probability = np.asarray(weights, dtype=np.float64)
    probability = np.where(np.isfinite(probability), probability, 0.0)
    probability = np.maximum(probability, 1e-12)
    probability /= probability.sum()
    return np.sort(rng.choice(len(values), target, replace=False, p=probability))


def load_initialization_points(
    config: dict[str, Any],
    bounds: tuple[float, float, float, float],
    center_e: float,
    center_n: float,
    utm_crs: str,
    prior_grid: np.ndarray,
    height_origin: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, dict[str, Any]]:
    geometry = config["geometry"]
    init_cfg = config["initialization"]
    cap = int(init_cfg["max_points"])
    laz_path = resolve_path(geometry.get("laz"), Path.cwd())
    dsm_grid_path = geometry.get("_dsm_grid_path")
    report: dict[str, Any] = {"requested_cap": cap}
    rgb = None

    if laz_path is not None:
        xyz, rgb, laz_report = load_laz_points_safe(
            laz_path,
            bounds,
            cap * 2,
            utm_crs,
            config["geometry"].get("laz_epsg"),
            seed,
        )
        report["laz"] = laz_report
        if len(xyz) == 0:
            raise ValueError("LAZ contains no points inside AOI")
        x = xyz[:, 0]
        y = xyz[:, 1]
        z_abs = xyz[:, 2]
        source = "LAZ"
    elif dsm_grid_path is not None:
        grid = dsm_grid_path
        side = int(math.ceil(math.sqrt(cap * 1.5)))
        axis = np.linspace(-float(config["aoi"]["half_size_m"]), float(config["aoi"]["half_size_m"]), side)
        gx, gy = np.meshgrid(axis, -axis)
        x = center_e + gx.ravel()
        y = center_n + gy.ravel()
        z_abs = geo3d.bilinear_sample_grid(
            grid,
            gx.ravel(),
            gy.ravel(),
            bounds,
        ).astype(np.float64)
        source = "DSM"
    else:
        side = int(math.ceil(math.sqrt(cap)))
        axis = np.linspace(-float(config["aoi"]["half_size_m"]), float(config["aoi"]["half_size_m"]), side)
        gx, gy = np.meshgrid(axis, -axis)
        x = center_e + gx.ravel()
        y = center_n + gy.ravel()
        z_abs = geo3d.bilinear_sample_grid(
            prior_grid,
            x,
            y,
            bounds,
        ).astype(np.float64)
        source = str(
            config["geometry"].get("_prior_source", "height prior grid")
        )

    prior_z = geo3d.bilinear_sample_grid(prior_grid, x, y, bounds).astype(np.float64)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z_abs)
    dz = z_abs - prior_z
    median_dz = float(np.median(dz[finite])) if finite.any() else 0.0
    sigma = (
        1.4826 * float(np.median(np.abs(dz[finite] - median_dz)))
        if finite.any()
        else 0.0
    )
    gate = max(
        float(init_cfg["height_gate_min_m"]),
        min(
            float(init_cfg["height_gate_max_m"]),
            float(init_cfg["height_mad_sigma"]) * sigma,
        ),
    )
    keep = finite & (np.abs(dz - median_dz) <= gate)
    x, y, z_abs = x[keep], y[keep], z_abs[keep]
    prior_z = prior_z[keep]
    if rgb is not None:
        rgb = rgb[keep]
    if len(x) < 100:
        raise ValueError(f"Too few initialization points after filtering: {len(x)}")

    if len(x) > cap:
        gy_grid, gx_grid = np.gradient(prior_grid, bounds[2] - bounds[0], bounds[3] - bounds[1])
        gradient_grid = np.hypot(gx_grid, gy_grid)
        gradient = geo3d.bilinear_sample_grid(gradient_grid, x, y, bounds)
        edge_reference = max(float(np.percentile(gradient, 90)), 1e-3)
        weight = 1.0 + float(init_cfg["selection_edge_weight"]) * np.clip(
            gradient / edge_reference, 0.0, 4.0
        )
        index = linear_percentile_sample(x, cap, weight, seed + 7)
        x, y, z_abs = x[index], y[index], z_abs[index]
        prior_z = prior_z[index]
        if rgb is not None:
            rgb = rgb[index]

    local = np.stack(
        [x - center_e, y - center_n, z_abs - height_origin],
        axis=1,
    ).astype(np.float32)
    report.update(
        {
            "source": source,
            "prior_source": config["geometry"].get("_prior_source"),
            "points_after_filter": int(len(local)),
            "height_gate_m": gate,
            "median_height_residual_m": median_dz,
            "robust_height_sigma_m": sigma,
            "local_bounds_min": local.min(axis=0).round(4).tolist(),
            "local_bounds_max": local.max(axis=0).round(4).tolist(),
        }
    )
    return local, rgb, prior_grid, report


def choose_image_bands(
    source: rasterio.io.DatasetReader,
    requested: int | list[int] | None,
) -> list[int]:
    if requested is not None:
        bands = [requested] if isinstance(requested, int) else list(requested)
    elif source.count >= 3:
        bands = [1, 2, 3]
    else:
        bands = [1]
    if not bands or any(band < 1 or band > source.count for band in bands):
        raise ValueError(f"Invalid bands {bands} for {source.count}-band image")
    return bands


def normalize_image_crop(
    crop: np.ndarray,
    valid: np.ndarray,
    clip_percentiles: list[float],
) -> np.ndarray:
    if crop.ndim == 2:
        crop = crop[..., None]
    normalized = np.zeros(crop.shape, dtype=np.float32)
    for band in range(crop.shape[2]):
        values = crop[..., band][valid & np.isfinite(crop[..., band])]
        if values.size == 0:
            continue
        lo, hi = np.percentile(values, clip_percentiles)
        normalized[..., band] = np.clip(
            (crop[..., band] - lo) / max(float(hi - lo), 1e-6),
            0.0,
            1.0,
        )
    if normalized.shape[2] == 1:
        normalized = np.repeat(normalized, 3, axis=2)
    elif normalized.shape[2] < 3:
        raise ValueError("At least one band is required; use three bands for RGB")
    return normalized[..., :3].astype(np.float32)


def crop_camera_params(
    params: np.ndarray,
    row: int,
    col: int,
    crop_height: int,
    crop_width: int,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    scaled = params.copy()
    sx = target_width / float(crop_width)
    sy = target_height / float(crop_height)
    scaled[0] *= sx
    scaled[1] *= sy
    scaled[2] = (scaled[2] - col) * sx
    scaled[3] = (scaled[3] - row) * sy
    return scaled


def compute_source_crop(
    points: np.ndarray,
    params: np.ndarray,
    image_width: int,
    image_height: int,
    margin: float,
) -> tuple[int, int, int, int, dict[str, Any]]:
    uv, depth = geo3d.project_numpy_points(points, params)
    valid = (
        np.isfinite(uv).all(axis=1)
        & (depth > 0)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < image_width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < image_height)
    )
    uv = uv[valid]
    if len(uv) < 20:
        raise ValueError("Too few RPC footprint samples for image cropping")
    lo = np.percentile(uv, 0.5, axis=0)
    hi = np.percentile(uv, 99.5, axis=0)
    center = 0.5 * (lo + hi)
    side = max(float(hi[0] - lo[0]), float(hi[1] - lo[1]))
    side *= 1.0 + float(margin)
    side = max(side, 64.0)
    max_side = float(min(image_width, image_height))
    side = min(side, max_side)
    col = int(round(center[0] - side / 2.0))
    row = int(round(center[1] - side / 2.0))
    col = min(max(col, 0), image_width - int(side))
    row = min(max(row, 0), image_height - int(side))
    info = {
        "source_uv_p01_p99": [lo.round(3).tolist(), hi.round(3).tolist()],
        "side_px": int(side),
    }
    return row, col, int(side), int(side), info


def prepare_views(
    config: dict[str, Any],
    specs: list[ViewSpec],
    models: list[Any],
    image_sizes: list[tuple[int, int]],
    center_lon: float,
    center_lat: float,
    center_e: float,
    center_n: float,
    height_origin: float,
    z_values: np.ndarray,
    initial_points: np.ndarray,
    utm_crs: str,
    device: torch.device,
) -> list[PreparedView]:
    half_size = float(config["aoi"]["half_size_m"])
    image_size = int(config["preprocess"]["image_size"])
    fit_xy = int(config["preprocess"]["fit_grid_xy"])
    fit_z = int(config["preprocess"]["fit_grid_z"])
    result = []
    for index, (spec, model, (image_height, image_width)) in enumerate(
        zip(specs, models, image_sizes)
    ):
        fitted, frame = fit_pinhole(
            model,
            center_lon,
            center_lat,
            height_origin,
            half_size_m=half_size,
            z_lo=float(np.min(z_values)),
            z_hi=float(np.max(z_values)),
            n_xy=fit_xy,
            n_z=fit_z,
            crop=(0, 0, image_width, image_height),
        )
        validation = validate_fit(
            fitted["params"],
            model,
            frame,
            half_size,
            float(np.min(z_values)),
            float(np.max(z_values)),
            crop=(0, 0, image_width, image_height),
        )
        row, col, crop_height, crop_width, crop_info = compute_source_crop(
            initial_points,
            np.asarray(fitted["params"], dtype=np.float64),
            image_width,
            image_height,
            float(config["preprocess"]["crop_margin"]),
        )
        with rasterio.open(spec.image_path) as source:
            bands = choose_image_bands(source, spec.bands)
            window = Window(col, row, crop_width, crop_height)
            data = source.read(
                indexes=bands,
                window=window,
                masked=True,
            ).astype(np.float32)
            data_values = data.filled(np.nan)
            if data_values.ndim == 2:
                data_values = data_values[None]
            valid = np.all(np.isfinite(data_values), axis=0)
            crop = np.moveaxis(data_values, 0, -1)
        image = normalize_image_crop(
            crop,
            valid,
            config["preprocess"]["histogram_clip"],
        )
        valid_resized = cv2.resize(
            valid.astype(np.uint8),
            (image_size, image_size),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        image = cv2.resize(
            image,
            (image_size, image_size),
            interpolation=cv2.INTER_AREA,
        )
        image[~valid_resized] = 0.0
        params_crop = crop_camera_params(
            np.asarray(fitted["params"], dtype=np.float64),
            row,
            col,
            crop_height,
            crop_width,
            image_size,
            image_size,
        )
        viewmat, intrinsic = geo3d.viewmat_from_params(params_crop)
        camera = geo3d.Camera(
            params=params_crop,
            viewmat=torch.tensor(viewmat, dtype=torch.float32, device=device),
            intrinsic=torch.tensor(intrinsic, dtype=torch.float32, device=device),
            fit_report={
                **fitted,
                "source": str(spec.image_path),
                "image_sha256": sha256_file(spec.image_path),
                "rpc_fit_validation": validation,
                "source_crop": [row, col, crop_height, crop_width],
                "crop_info": crop_info,
                "target_size": [image_size, image_size],
            },
            validation=validation or {},
        )
        target_dir = Path(config["output"]) / "prepare" / "targets"
        target_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray((image * 255).astype(np.uint8)).save(
            target_dir / f"{spec.name}.png"
        )
        result.append(
            PreparedView(
                spec=spec,
                rpc=model,
                rpc_metadata={},
                camera=camera,
                target=image,
                valid=valid_resized,
                crop=[row, col, crop_height, crop_width],
                source_size=(image_height, image_width),
                target_size=(image_size, image_size),
            )
        )
    return result


def project_local_points(
    points: np.ndarray,
    camera: geo3d.Camera,
) -> tuple[np.ndarray, np.ndarray]:
    return geo3d.project_numpy_points(points, camera.params)


def build_view_mask(
    camera: geo3d.Camera,
    points: np.ndarray,
    valid_pixels: np.ndarray,
    width: int,
    height: int,
    erode_px: int,
) -> np.ndarray:
    uv, depth = project_local_points(points, camera)
    inside = (
        np.isfinite(uv).all(axis=1)
        & (depth > 0)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < width - 1)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height - 1)
    )
    mask = valid_pixels.copy()
    if inside.sum() >= 4:
        rounded = np.round(uv[inside]).astype(np.int32)
        hull = cv2.convexHull(rounded)
        hull_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(hull_mask, hull, 1)
        if int(erode_px) > 0:
            kernel_size = int(erode_px) * 2 + 1
            hull_mask = cv2.erode(
                hull_mask,
                np.ones((kernel_size, kernel_size), dtype=np.uint8),
                iterations=1,
            )
        mask &= hull_mask.astype(bool)
    if mask.mean() < 0.02:
        mask = valid_pixels.copy()
    return mask


def colors_from_views(
    points: np.ndarray,
    views: list[PreparedView],
) -> np.ndarray:
    color_sum = np.zeros((len(points), 3), dtype=np.float64)
    counts = np.zeros((len(points), 1), dtype=np.float64)
    for view in views:
        uv, depth = project_local_points(points, view.camera)
        height, width = view.target.shape[:2]
        inside = (
            np.isfinite(uv).all(axis=1)
            & (depth > 0)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < width - 1)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < height - 1)
        )
        if not inside.any():
            continue
        sample = np.stack(
            [
                ndimage.map_coordinates(
                    view.target[..., channel],
                    [uv[inside, 1], uv[inside, 0]],
                    order=1,
                    mode="nearest",
                )
                for channel in range(3)
            ],
            axis=1,
        )
        color_sum[inside] += sample
        counts[inside] += 1.0
    covered = counts[:, 0] > 0
    colors = np.full((len(points), 3), 0.2, dtype=np.float32)
    colors[covered] = (color_sum[covered] / counts[covered]).astype(np.float32)
    return np.clip(colors, 0.01, 0.99)


def make_state(
    means: np.ndarray,
    colors: np.ndarray,
    prior_strength: np.ndarray,
    config: dict[str, Any],
    device: torch.device,
) -> geo3d.GaussianState:
    means_base = torch.tensor(means, dtype=torch.float32, device=device)
    scale = torch.tensor(
        config["training"]["initial_scale_m"],
        dtype=torch.float32,
        device=device,
    )
    log_scales = torch.log(scale).repeat(len(means_base), 1)
    raw_quats = torch.zeros((len(means_base), 4), dtype=torch.float32, device=device)
    raw_quats[:, 0] = 1.0
    return geo3d.GaussianState(
        means_base=means_base,
        mean_delta=torch.zeros(
            (len(means_base), 3), dtype=torch.float32, device=device
        ).requires_grad_(True),
        colors=torch.tensor(colors, dtype=torch.float32, device=device).requires_grad_(True),
        log_scales=log_scales.requires_grad_(True),
        raw_quats=raw_quats.requires_grad_(True),
        opacity_logits=torch.full(
            (len(means_base), 1),
            float(config["training"]["initial_opacity_logit"]),
            dtype=torch.float32,
            device=device,
        ).requires_grad_(True),
        prior_strength=torch.tensor(
            prior_strength, dtype=torch.float32, device=device
        ),
    )


def make_optimizer(
    state: geo3d.GaussianState,
    config: dict[str, Any],
) -> torch.optim.Adam:
    learning = config["training"]["learning_rates"]
    return torch.optim.Adam(
        [
            {"params": [state.mean_delta], "lr": float(learning["mean"])},
            {"params": [state.colors], "lr": float(learning["color"])},
            {"params": [state.log_scales], "lr": float(learning["log_scale"])},
            {"params": [state.raw_quats], "lr": float(learning["quaternion"])},
            {"params": [state.opacity_logits], "lr": float(learning["opacity"])},
        ]
    )


def write_prepared_cache(
    output_root: Path,
    views: list[PreparedView],
    initial_points: np.ndarray,
    initial_colors: np.ndarray,
    prior_strength: np.ndarray,
    scene_report: dict[str, Any],
) -> None:
    cache_root = output_root / "prepare"
    cache_root.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "initial_points": initial_points.astype(np.float32),
        "initial_colors": initial_colors.astype(np.float32),
        "prior_strength": prior_strength.astype(np.float32),
    }
    for index, view in enumerate(views):
        arrays[f"target{index}"] = view.target.astype(np.float32)
        arrays[f"valid{index}"] = view.valid.astype(np.uint8)
        arrays[f"params{index}"] = view.camera.params.astype(np.float64)
        arrays[f"size{index}"] = np.asarray(view.target.shape[:2], dtype=np.int32)
    np.savez_compressed(cache_root / "dataset.npz", **arrays)
    (cache_root / "scene.json").write_text(
        json.dumps(scene_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_training_mode(
    mode: str,
    config: dict[str, Any],
    views: list[PreparedView],
    initial_points: np.ndarray,
    initial_colors: np.ndarray,
    prior_strength: np.ndarray,
    height_origin: float,
    bounds_utm: tuple[float, float, float, float],
    reference_grid: np.ndarray | None,
    scene_report: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    training = config["training"]
    output_root = Path(config["output"])
    mode_root = output_root / mode
    checkpoint_root = mode_root / "checkpoints"
    mode_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    geo3d.DEVICE = device
    geo3d.MAX_GAUSSIANS = int(training["max_gaussians"])
    geo3d.SEED = int(training["seed"])
    geo3d.UTM_CRS = scene_report["aoi"]["utm_crs"]
    geo3d.CENTER_LON = scene_report["aoi"]["center_lon"]
    geo3d.CENTER_LAT = scene_report["aoi"]["center_lat"]
    geo3d.HEIGHT_ORIGIN_M = height_origin
    geo3d.AOI_HALF_M = float(config["aoi"]["half_size_m"])
    gsplat_utils.DEVICE = device

    torch.manual_seed(int(training["seed"]))
    np.random.seed(int(training["seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(training["seed"]))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    height, width = views[0].target.shape[:2]
    if any(view.target.shape[:2] != (height, width) for view in views):
        raise ValueError("All prepared views must have the same image dimensions")
    targets = [
        torch.tensor(view.target, dtype=torch.float32, device=device).permute(2, 0, 1).contiguous()
        for view in views
    ]
    masks_np = [
        build_view_mask(
            view.camera,
            initial_points,
            view.valid,
            width,
            height,
            int(config["preprocess"]["mask_erode_px"]),
        )
        for view in views
    ]
    masks = [torch.tensor(mask, dtype=torch.bool, device=device) for mask in masks_np]
    for index, mask in enumerate(masks_np):
        Image.fromarray((mask * 255).astype(np.uint8)).save(
            mode_root / f"view{index}_mask.png"
        )

    state = make_state(initial_points, initial_colors, prior_strength, config, device)
    optimizer = make_optimizer(state, config)
    background = torch.tensor(
        config["outputs"]["background"], dtype=torch.float32, device=device
    )
    loss_weights = training["loss"]
    clamps = training["clamps"]
    history = []
    densify_history = []
    densify_intervals = {
        int(value) for value in training.get("densify_intervals", [])
    }
    checkpoint_intervals = {
        int(value) for value in training.get("checkpoint_iterations", [])
    }
    start_time = time.perf_counter()

    iterations = int(training["iterations"])
    for iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        photometric = torch.zeros((), device=device)
        for camera, target, mask in zip(
            [view.camera for view in views], targets, masks
        ):
            prediction, alpha, _ = geo3d.render_view(
                state, camera, width, height, background
            )
            valid = mask[None].expand_as(prediction)
            l1 = torch.abs(prediction - target)[valid].mean()
            dssim = 1.0 - ssim_map(prediction, target)[:, mask].mean()
            coverage = (1.0 - alpha[mask]).mean()
            photometric = (
                photometric
                + float(loss_weights["l1"]) * l1
                + float(loss_weights["dssim"]) * dssim
                + float(loss_weights["coverage"]) * coverage
            )
        xy_prior, z_prior = geo3d.weighted_prior_loss(state)
        scale_center = torch.log(
            torch.tensor(
                training["initial_scale_m"],
                dtype=torch.float32,
                device=device,
            )
        )
        scale_prior = (state.log_scales - scale_center).abs().mean()
        loss = (
            photometric
            + float(loss_weights["xy_prior"]) * xy_prior
            + float(loss_weights["z_prior"]) * z_prior
            + float(loss_weights["scale_prior"]) * scale_prior
        )
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            state.colors.clamp_(float(clamps["color_min"]), float(clamps["color_max"]))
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

        log_interval = int(training["log_interval"])
        if iteration % log_interval == 0 or iteration == iterations - 1:
            record = {
                "iteration": iteration,
                "loss": float(loss.detach().item()),
                "photometric": float(photometric.detach().item()),
                "mean_abs_xy_delta_m": float(
                    state.mean_delta[:, :2].abs().mean().item()
                ),
                "mean_abs_z_delta_m": float(
                    state.mean_delta[:, 2].abs().mean().item()
                ),
                "gaussian_count": state.count,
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
                f"{mode} {iteration:04d}/{iterations} "
                f"n={record['gaussian_count']} loss={record['loss']:.5f} "
                f"photo={record['photometric']:.5f} "
                f"|xy|={record['mean_abs_xy_delta_m']:.3f}m "
                f"|z|={record['mean_abs_z_delta_m']:.3f}m"
            )
        if mode == "dynamic" and iteration + 1 in densify_intervals:
            state, densify_record = geo3d.densify_state(
                state,
                [view.camera for view in views],
                targets,
                masks,
                width,
                height,
                background,
                iteration + 1,
            )
            optimizer = make_optimizer(state, config)
            densify_history.append(densify_record)
            print(json.dumps(densify_record, ensure_ascii=False))
        if (iteration + 1) in checkpoint_intervals and iteration + 1 < iterations:
            save_checkpoint(
                checkpoint_root / f"{mode}_iter_{iteration + 1:05d}.npz",
                state.means(),
                state.colors,
                state.log_scales,
                state.raw_quats,
                state.opacity_logits,
                iteration + 1,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_time
        peak_allocated = torch.cuda.max_memory_allocated() / 1024**3
        peak_reserved = torch.cuda.max_memory_reserved() / 1024**3
    else:
        elapsed = time.perf_counter() - start_time
        peak_allocated = peak_reserved = 0.0

    means = state.means().detach()
    colors = state.colors.detach().clamp(0.0, 1.0)
    scales = state.scales().detach()
    quats = state.quats().detach()
    opacities = state.opacities().detach()
    metrics = {}
    for index, (camera, target, mask) in enumerate(
        zip([view.camera for view in views], targets, masks)
    ):
        with torch.no_grad():
            prediction, alpha, meta = geo3d.render_view(
                state, camera, width, height, background
            )
        metrics[f"view{index}"] = {
            "name": views[index].spec.name,
            "masked_psnr_db": psnr(prediction, target, mask),
            "masked_ssim": float(
                ssim_map(prediction, target)[:, mask].mean().item()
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
        save_comparison(
            target,
            prediction,
            mask,
            mode_root / f"view{index}_comparison.png",
        )

    npz_path = mode_root / f"gaussians_{mode}.npz"
    np.savez_compressed(
        npz_path,
        means=means.cpu().numpy().astype(np.float32),
        colors=colors.cpu().numpy().astype(np.float32),
        scales=scales.cpu().numpy().astype(np.float32),
        quats=quats.cpu().numpy().astype(np.float32),
        opacities=opacities.cpu().numpy().astype(np.float32),
    )
    save_checkpoint(
        checkpoint_root / f"{mode}_final.npz",
        means,
        colors,
        state.log_scales,
        state.raw_quats,
        state.opacity_logits,
        iterations,
    )
    write_gaussian_ply(
        mode_root / f"gaussians_{mode}.ply",
        means.cpu().numpy().astype(np.float32),
        colors.cpu().numpy().astype(np.float32),
        scales.cpu().numpy().astype(np.float32),
        quats.cpu().numpy().astype(np.float32),
        opacities.cpu().numpy().astype(np.float32),
    )

    height_size = int(config["outputs"]["heightmap_size"])
    height_raster, occupied, _ = geo3d.rasterize_heightmap(
        state, height_size, bounds_utm
    )
    height_path = mode_root / f"heightmap_{mode}.tif"
    geo3d.write_height_geotiff(height_path, height_raster, bounds_utm)
    height_report: dict[str, Any] = {
        "path": str(height_path),
        "pixel_size_m": 2.0 * float(config["aoi"]["half_size_m"]) / height_size,
        "occupied_fraction": float(occupied.mean()),
    }
    if reference_grid is not None:
        height_report["vs_reference"] = geo3d.height_metrics(
            height_raster,
            occupied,
            reference_grid,
            height_report["pixel_size_m"],
        )
        height_report["reference_vertical_datum"] = config["geometry"][
            "reference_vertical_datum"
        ]

    render_orbit(
        mode_root / f"orbit_{mode}.gif",
        means,
        quats,
        scales,
        opacities,
        colors,
        frame_count=int(config["outputs"]["orbit_frames"]),
        size=int(config["outputs"]["orbit_size"]),
    )
    report = {
        "schema": "satellite-3dgs-report/v1",
        "mode": mode,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": str(device),
        "iterations": iterations,
        "elapsed_seconds": elapsed,
        "gaussian_count": int(len(means)),
        "metrics": metrics,
        "heightmap": height_report,
        "history": history,
        "densify_history": densify_history,
        "scene": scene_report,
        "peak_allocated_gib": peak_allocated,
        "peak_reserved_gib": peak_reserved,
        "limitations": [
            "Metrics are measured on the training views.",
            "Absolute geolocation depends on the supplied RPC and reference data.",
            "No independent surveyed checkpoints are assumed.",
        ],
    }
    (output_root / f"{mode}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def compare_modes(output_root: Path, reports: dict[str, dict[str, Any]]) -> None:
    comparison: dict[str, Any] = {
        "schema": "satellite-3dgs-comparison/v1",
        "runs": {
            mode: {
                "gaussian_count": report["gaussian_count"],
                "elapsed_seconds": report["elapsed_seconds"],
                "metrics": report["metrics"],
                "heightmap": report["heightmap"],
                "peak_allocated_gib": report["peak_allocated_gib"],
                "peak_reserved_gib": report["peak_reserved_gib"],
            }
            for mode, report in reports.items()
        },
    }
    if "static" in reports and "dynamic" in reports:
        static = reports["static"]
        dynamic = reports["dynamic"]
        comparison["dynamic_minus_static"] = {
            "gaussian_count": dynamic["gaussian_count"] - static["gaussian_count"],
            "elapsed_seconds": dynamic["elapsed_seconds"]
            - static["elapsed_seconds"],
            "metrics": {
                key: {
                    metric: dynamic["metrics"][key][metric]
                    - static["metrics"][key][metric]
                    for metric in (
                        "masked_psnr_db",
                        "masked_ssim",
                        "masked_l1",
                    )
                }
                for key in static["metrics"]
            },
        }
    (output_root / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def prepare_scene(
    config: dict[str, Any],
    specs: list[ViewSpec],
    device: torch.device,
) -> tuple[list[PreparedView], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    if len(specs) < 2:
        raise ValueError("At least two satellite views are required")
    if len({spec.name for spec in specs}) != len(specs):
        raise ValueError("View names must be unique")

    models = []
    model_metadata = []
    image_sizes = []
    for spec in specs:
        if not spec.image_path.exists():
            raise FileNotFoundError(spec.image_path)
        if not spec.rpc_path.exists():
            raise FileNotFoundError(spec.rpc_path)
        model, metadata = load_rpc_model(spec)
        with rasterio.open(spec.image_path) as source:
            image_sizes.append((source.height, source.width))
        models.append(model)
        model_metadata.append(metadata)

    aoi = config["aoi"]
    half_size = float(aoi["half_size_m"])
    if half_size <= 0:
        raise ValueError("aoi.half_size_m must be positive")
    height_origin_config = aoi.get("height_origin_m")
    height_guess = (
        float(height_origin_config)
        if height_origin_config is not None
        else float(np.median([float(model.h_off) for model in models]))
    )
    center_config = (aoi.get("center_lon"), aoi.get("center_lat"))
    if center_config[0] is not None and center_config[1] is not None:
        center_lon = float(center_config[0])
        center_lat = float(center_config[1])
        center_inferred = False
    else:
        center_lon, center_lat = infer_image_center(
            specs, models, image_sizes, height_guess
        )
        center_inferred = True

    utm = choose_utm_crs(center_lon, center_lat, aoi.get("utm_epsg"))
    utm_crs = utm.to_string()
    to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
    center_e, center_n = to_utm.transform(center_lon, center_lat)
    bounds = (
        float(center_e - half_size),
        float(center_n - half_size),
        float(center_e + half_size),
        float(center_n + half_size),
    )

    geo3d.UTM_CRS = utm_crs
    grid_size = int(config["geometry"]["prior_grid_size"])
    reference_path = resolve_path(config["geometry"].get("reference_dem"), Path.cwd())
    dsm_path = resolve_path(config["geometry"].get("dsm"), Path.cwd())
    reference_valid = None
    reference_metadata = None
    dsm_grid = None
    dsm_metadata = None
    laz_prior_sample = None
    if reference_path is not None:
        reference_grid, reference_valid, reference_metadata = read_raster_grid(
            reference_path, bounds, utm_crs, grid_size
        )
    if dsm_path is not None:
        dsm_grid, _, dsm_metadata = read_raster_grid(
            dsm_path, bounds, utm_crs, grid_size
        )

    geometry = config["geometry"]
    laz_path = resolve_path(geometry.get("laz"), Path.cwd())
    geometry["laz"] = str(laz_path) if laz_path else None
    geometry["reference_dem"] = str(reference_path) if reference_path else None
    geometry["dsm"] = str(dsm_path) if dsm_path else None
    geometry["_dsm_grid_path"] = dsm_grid

    prior_grid = (
        reference_grid
        if reference_path is not None
        else dsm_grid
        if dsm_path is not None
        else None
    )

    if height_origin_config is not None:
        height_origin = float(height_origin_config)
    elif reference_valid is not None and reference_valid.any():
        height_origin = float(np.median(reference_grid[reference_valid]))
    elif dsm_path is not None:
        height_origin = float(np.median(dsm_grid))
    elif laz_path is not None:
        laz_prior_sample, _, _ = load_laz_points_safe(
            laz_path,
            bounds,
            min(int(config["initialization"]["max_points"]), 50_000),
            utm_crs,
            config["geometry"].get("laz_epsg"),
            int(config["training"]["seed"]),
        )
        height_origin = float(np.median(laz_prior_sample[:, 2]))
    else:
        height_origin = height_guess

    if prior_grid is None:
        if laz_prior_sample is not None:
            prior_grid, laz_prior_metadata = rasterize_point_grid(
                laz_prior_sample[:, 0],
                laz_prior_sample[:, 1],
                laz_prior_sample[:, 2],
                bounds,
                grid_size,
            )
            geometry["laz_height_prior"] = laz_prior_metadata
        else:
            prior_grid = np.full(
                (grid_size, grid_size),
                height_origin,
                dtype=np.float32,
            )
            geometry["laz_height_prior"] = None

    if center_inferred and abs(height_origin - height_guess) > 0.5:
        center_lon, center_lat = infer_image_center(
            specs, models, image_sizes, height_origin
        )
        utm = choose_utm_crs(center_lon, center_lat, aoi.get("utm_epsg"))
        utm_crs = utm.to_string()
        geo3d.UTM_CRS = utm_crs
        to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
        center_e, center_n = to_utm.transform(center_lon, center_lat)
        bounds = (
            center_e - half_size,
            center_n - half_size,
            center_e + half_size,
            center_n + half_size,
        )
        if reference_path is not None:
            reference_grid, reference_valid, reference_metadata = read_raster_grid(
                reference_path, bounds, utm_crs, grid_size
            )
        if dsm_path is not None:
            dsm_grid, _, dsm_metadata = read_raster_grid(
                dsm_path, bounds, utm_crs, grid_size
            )
        if reference_path is not None:
            prior_grid = reference_grid
        elif dsm_path is not None:
            prior_grid = dsm_grid
        elif laz_path is not None:
            laz_prior_sample, _, _ = load_laz_points_safe(
                laz_path,
                bounds,
                min(int(config["initialization"]["max_points"]), 50_000),
                utm_crs,
                config["geometry"].get("laz_epsg"),
                int(config["training"]["seed"]),
            )
            prior_grid, laz_prior_metadata = rasterize_point_grid(
                laz_prior_sample[:, 0],
                laz_prior_sample[:, 1],
                laz_prior_sample[:, 2],
                bounds,
                grid_size,
            )
            geometry["laz_height_prior"] = laz_prior_metadata
        else:
            prior_grid = np.full(
                (grid_size, grid_size),
                height_origin,
                dtype=np.float32,
            )

    if reference_valid is not None:
        finite = reference_grid[reference_valid]
        p1, p99 = np.percentile(finite, [1, 99])
    elif dsm_path is not None:
        p1, p99 = np.percentile(dsm_grid, [1, 99])
    elif laz_prior_sample is not None:
        p1, p99 = np.percentile(laz_prior_sample[:, 2], [1, 99])
    else:
        p1 = min(
            float(model.h_off - model.h_scale) for model in models
        )
        p99 = max(
            float(model.h_off + model.h_scale) for model in models
        )
    padding = max(
        float(config["geometry"]["z_padding_fraction"]) * float(p99 - p1),
        1.0,
    )
    z_values = np.linspace(float(p1 - padding), float(p99 + padding), 5)

    if reference_path is not None:
        geometry["_prior_source"] = "reference_dem"
    elif dsm_path is not None:
        geometry["_prior_source"] = "dsm"
    elif laz_prior_sample is not None:
        geometry["_prior_source"] = "laz"
    else:
        geometry["_prior_source"] = "flat_rpc_plane"

    initial_points, initial_rgb, prior_grid, init_report = load_initialization_points(
        config,
        bounds,
        center_e,
        center_n,
        utm_crs,
        prior_grid,
        height_origin,
        int(config["training"]["seed"]),
    )
    geometry.pop("_dsm_grid_path", None)
    geometry.pop("_prior_source", None)

    prepared = prepare_views(
        config,
        specs,
        models,
        image_sizes,
        center_lon,
        center_lat,
        center_e,
        center_n,
        height_origin,
        z_values,
        initial_points,
        utm_crs,
        device,
    )
    for view, metadata in zip(prepared, model_metadata):
        view.rpc_metadata = metadata

    if initial_rgb is not None:
        initial_colors = geo3d.normalize_laz_colors(initial_rgb)
    else:
        initial_colors = None
    if initial_colors is None:
        initial_colors = colors_from_views(initial_points, prepared)
        init_report["color_source"] = "mean of prepared views"
    else:
        init_report["color_source"] = "LAZ RGB"

    full_coords = np.stack(
        [
            initial_points[:, 0] + center_e,
            initial_points[:, 1] + center_n,
        ],
        axis=1,
    )
    gradient_grid = np.zeros_like(prior_grid)
    gy, gx = np.gradient(
        prior_grid,
        2.0 * half_size / float(prior_grid.shape[1] - 1),
        2.0 * half_size / float(prior_grid.shape[0] - 1),
    )
    gradient_grid = np.hypot(gx, gy)
    geometry_gradient = geo3d.bilinear_sample_grid(
        gradient_grid,
        full_coords[:, 0],
        full_coords[:, 1],
        bounds,
    )
    prior_strength = np.clip(
        1.0 / (1.0 + geometry_gradient / 3.0), 0.18, 1.0
    ).astype(np.float32)
    init_report["prior_gradient_percentiles_m_per_m"] = np.percentile(
        geometry_gradient, [1, 50, 90, 99]
    ).round(4).tolist()

    masks = [
        build_view_mask(
            view.camera,
            initial_points,
            view.valid,
            view.target.shape[1],
            view.target.shape[0],
            int(config["preprocess"]["mask_erode_px"]),
        )
        for view in prepared
    ]
    warnings = []
    if any(float(mask.mean()) < 0.05 for mask in masks):
        warnings.append(
            "At least one view covers less than 5% of its prepared image; "
            "check AOI overlap and RPC geometry."
        )
    if reference_path is None:
        warnings.append(
            "No reference DEM was supplied; height comparison is disabled and "
            "height origin may depend on RPC metadata."
        )
    if laz_path is None:
        warnings.append(
            "No LAZ was supplied; initialization comes from DSM/DEM or a "
            "regular RPC-height grid."
        )
    scene_report = {
        "schema": "satellite-3dgs-scene/v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "aoi": {
            "center_lon": center_lon,
            "center_lat": center_lat,
            "center_inferred": center_inferred,
            "half_size_m": half_size,
            "utm_crs": utm_crs,
            "bounds_utm": list(bounds),
            "height_origin_m": height_origin,
            "z_sample_range_m": z_values.round(4).tolist(),
        },
        "geometry": {
            "initialization": init_report,
            "reference_dem": reference_metadata,
            "dsm": dsm_metadata,
        },
        "views": [
            {
                "name": view.spec.name,
                "image": str(view.spec.image_path),
                "image_sha256": sha256_file(view.spec.image_path),
                "rpc": view.rpc_metadata,
                "source_size_height_width": list(view.source_size),
                "target_size_height_width": list(view.target_size),
                "source_crop_row_col_height_width": view.crop,
                "camera_params": view.camera.params.tolist(),
                "rpc_fit": view.camera.fit_report,
                "mask_fraction": float(masks[index].mean()),
                "valid_fraction": float(view.valid.mean()),
            }
            for index, view in enumerate(prepared)
        ],
        "config": config,
        "warnings": warnings,
    }
    output_root = Path(config["output"])
    output_root.mkdir(parents=True, exist_ok=True)
    write_prepared_cache(
        output_root,
        prepared,
        initial_points,
        initial_colors,
        prior_strength,
        scene_report,
    )
    return prepared, initial_points, initial_colors, prior_strength, scene_report


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct a satellite multi-view scene as 3D Gaussian Splatting."
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--pipeline",
        choices=["single", "shared_temporal", "independent_change", "temporal_suite"],
    )
    parser.add_argument(
        "--view",
        nargs=2,
        action="append",
        metavar=("IMAGE", "RPC"),
        help="Satellite image followed by its RPB/RPC. Repeat for each view.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"])
    parser.add_argument("--center", nargs=2, type=float, metavar=("LON", "LAT"))
    parser.add_argument("--half-size", type=float)
    parser.add_argument("--utm-epsg", type=int)
    parser.add_argument("--height-origin", type=float)
    parser.add_argument("--reference-dem", type=Path)
    parser.add_argument("--dsm", type=Path)
    parser.add_argument("--laz", type=Path)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--modes", nargs="+", choices=["static", "dynamic"])
    parser.add_argument("--max-gaussians", type=int)
    parser.add_argument("--initial-points", type=int)
    parser.add_argument("--densify-intervals", nargs="+", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--base-epoch")
    parser.add_argument(
        "--appearance-mode",
        choices=["per_gaussian", "color_grid"],
    )
    parser.add_argument("--color-grid-size", type=int)
    parser.add_argument("--color-residual-max", type=float)
    parser.add_argument("--color-grid-l1", type=float)
    parser.add_argument("--color-grid-tv", type=float)
    parser.add_argument("--no-stable-prior", action="store_true")
    parser.add_argument("--change-grid-size", type=int)
    parser.add_argument("--warmup-fraction", type=float)
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> dict[str, Any]:
    config = copy.deepcopy(DEFAULTS)
    base_dir = Path.cwd()
    if args.config is not None:
        config_path = args.config.resolve()
        base_dir = config_path.parent
        incoming = json.loads(config_path.read_text(encoding="utf-8"))
        config = deep_update(config, incoming)
        config["_config_path"] = str(config_path)
    config["_base_dir"] = str(base_dir)
    if args.pipeline is not None:
        config["pipeline"] = args.pipeline

    if args.view:
        config["views"] = [
            {
                "name": Path(image).stem,
                "image": str(Path(image).resolve()),
                "rpc": (
                    "auto" if str(rpc).lower() == "auto" else str(Path(rpc).resolve())
                ),
                "rpc_format": "auto",
            }
            for image, rpc in args.view
        ]
    if args.output is not None:
        config["output"] = str(args.output.resolve())
    if args.device is not None:
        config["device"] = args.device
    if args.center is not None:
        config["aoi"]["center_lon"], config["aoi"]["center_lat"] = args.center
    if args.half_size is not None:
        config["aoi"]["half_size_m"] = args.half_size
    if args.utm_epsg is not None:
        config["aoi"]["utm_epsg"] = args.utm_epsg
    if args.height_origin is not None:
        config["aoi"]["height_origin_m"] = args.height_origin
    if args.reference_dem is not None:
        config["geometry"]["reference_dem"] = str(args.reference_dem.resolve())
    if args.dsm is not None:
        config["geometry"]["dsm"] = str(args.dsm.resolve())
    if args.laz is not None:
        config["geometry"]["laz"] = str(args.laz.resolve())
    if args.iterations is not None:
        config["training"]["iterations"] = args.iterations
    if args.seed is not None:
        config["training"]["seed"] = args.seed
    if args.image_size is not None:
        config["preprocess"]["image_size"] = args.image_size
    if args.modes is not None:
        config["training"]["modes"] = args.modes
    if args.max_gaussians is not None:
        config["training"]["max_gaussians"] = args.max_gaussians
    if args.initial_points is not None:
        config["initialization"]["max_points"] = args.initial_points
    if args.densify_intervals is not None:
        config["training"]["densify_intervals"] = args.densify_intervals

    if not config.get("output"):
        raise ValueError("Missing output. Set --output or config.output")
    config["output"] = str(resolve_path(config["output"], base_dir))
    if config["temporal"].get("stable_mask"):
        config["temporal"]["stable_mask"] = str(
            resolve_path(config["temporal"]["stable_mask"], base_dir)
        )
    for key in ("reference_dem", "dsm", "laz"):
        if config["geometry"].get(key):
            config["geometry"][key] = str(
                resolve_path(config["geometry"][key], base_dir)
            )
    if not config.get("views"):
        raise ValueError("No views supplied. Use --view or config.views")

    specs = []
    for index, view in enumerate(config["views"]):
        if isinstance(view, (str, Path)):
            image = resolve_path(view, base_dir)
            rpc = find_auto_rpc(image)
            rpc_format = "auto"
            name = image.stem
            bands = None
            epoch = "single"
        else:
            image = resolve_path(view["image"], base_dir)
            rpc_value = view.get("rpc", "auto")
            rpc = (
                find_auto_rpc(image)
                if str(rpc_value).lower() == "auto"
                else resolve_path(rpc_value, base_dir)
            )
            rpc_format = view.get("rpc_format", "auto")
            name = view.get("name", image.stem)
            bands = view.get("band")
            epoch = str(view.get("epoch", "single"))
        specs.append(
            ViewSpec(
                name=str(name),
                image_path=image,
                rpc_path=rpc,
                rpc_format=str(rpc_format),
                bands=bands,
                epoch=epoch,
            )
        )
    if args.base_epoch is not None:
        config["temporal"]["base_epoch"] = args.base_epoch
    if args.appearance_mode is not None:
        config["temporal"]["appearance_mode"] = args.appearance_mode
    if args.color_grid_size is not None:
        config["temporal"]["color_grid_size"] = args.color_grid_size
    if args.color_residual_max is not None:
        config["temporal"]["color_residual_max"] = args.color_residual_max
    if args.color_grid_l1 is not None:
        config["temporal"]["color_grid_l1"] = args.color_grid_l1
    if args.color_grid_tv is not None:
        config["temporal"]["color_grid_tv"] = args.color_grid_tv
    if args.no_stable_prior:
        config["temporal"]["stable_mask"] = None
        config["temporal"]["stable_change_weight"] = 0.0
    if args.change_grid_size is not None:
        config["temporal"]["change_grid_size"] = args.change_grid_size
    if args.warmup_fraction is not None:
        config["temporal"]["warmup_fraction"] = args.warmup_fraction
    config["_specs"] = specs
    return config


def main() -> None:
    args = parse_cli()
    config = load_config(args)
    specs: list[ViewSpec] = config.pop("_specs")
    config.pop("_base_dir", None)
    config.pop("_config_path", None)
    device = torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_float32_matmul_precision("high")
    output_root = Path(config["output"])
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if config["pipeline"] != "single":
        from satellite_3dgs_temporal import run_temporal_pipeline

        summary = run_temporal_pipeline(
            config,
            specs,
            device,
            prepare_only=bool(args.prepare_only),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    prepared, points, colors, prior_strength, scene = prepare_scene(
        config, specs, device
    )
    print(
        json.dumps(
            {
                "prepared_views": len(prepared),
                "initial_gaussians": int(len(points)),
                "center_lon_lat": [
                    scene["aoi"]["center_lon"],
                    scene["aoi"]["center_lat"],
                ],
                "utm_crs": scene["aoi"]["utm_crs"],
                "output": str(output_root),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.prepare_only:
        return

    reports = {}
    bounds = tuple(scene["aoi"]["bounds_utm"])
    reference_grid = None
    reference_path = config["geometry"].get("reference_dem")
    if reference_path:
        reference_grid, _, _ = read_raster_grid(
            Path(reference_path),
            bounds,
            scene["aoi"]["utm_crs"],
            int(config["geometry"]["prior_grid_size"]),
        )
    for mode in config["training"]["modes"]:
        reports[mode] = run_training_mode(
            mode,
            config,
            prepared,
            points,
            colors,
            prior_strength,
            float(scene["aoi"]["height_origin_m"]),
            bounds,
            reference_grid,
            scene,
            device,
        )
    compare_modes(output_root, reports)
    print(json.dumps({"output": str(output_root), "modes": list(reports)}, indent=2))


if __name__ == "__main__":
    main()
