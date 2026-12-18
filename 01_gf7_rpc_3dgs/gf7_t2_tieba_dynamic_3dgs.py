# Release only: machine-specific input roots now point to local_data/ (see README).
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import gsplat
import laspy
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from rasterio.windows import Window
from scipy import ndimage
from scipy.spatial.transform import Rotation
from pyproj import Transformer

from gf7_gsplat_reconstruct import (
    psnr,
    render_orbit,
    save_checkpoint,
    save_comparison,
    ssim_map,
    write_gaussian_ply,
)


PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_ROOT = Path(
    PROJECT_ROOT / "local_data" / "poc_run"
)
CACHE_PATH = CACHE_ROOT / "T2_gs_cache.npz"
PREP_SUMMARY = CACHE_ROOT / "prep_summary.json"
INPUT_ROOT = PROJECT_ROOT / "work" / "t2_ba_inputs_v3"
BASELINE_REPORT = (
    PROJECT_ROOT / "outputs" / "gf7_3dgs_2026-11-22" / "T2" / "T2_report.json"
)
RPC_TOOLS_DIR = Path(PROJECT_ROOT / "local_data" / "rpc_tools")
sys.path.insert(0, str(RPC_TOOLS_DIR))
from rpc_tools import EnuFrame, _rodrigues  # noqa: E402


DEVICE = torch.device("cuda")
SEED = 20261124
AOI_HALF_M = 500.0
HEIGHT_ORIGIN_M = 2465.3037109375
CENTER_LON = 102.033611
CENTER_LAT = 30.983314
UTM_CRS = "EPSG:32648"
MAX_GAUSSIANS = 400_000

VIEWS = {
    0: {
        "name": "T2_FWDPAN",
        "rpb": INPUT_ROOT / "T2_FWDPAN_TIEBA_V3.rpb",
        "adjust": Path(
            PROJECT_ROOT / "local_data" / "asp_validation" / "results"
            r"\ba_t2_wide\run-T2_FWDPAN.adjust"
        ),
        "crop_row_col": [847, 2156],
        "crop_size": 1686,
    },
    1: {
        "name": "T2_BWDPAN",
        "rpb": INPUT_ROOT / "T2_BWDPAN_TIEBA_V3.rpb",
        "adjust": Path(
            PROJECT_ROOT / "local_data" / "asp_validation" / "results"
            r"\ba_t2_wide\run-T2_BWDPAN.adjust"
        ),
        "crop_row_col": [2329, 2060],
        "crop_size": 1883,
    },
}


@dataclass
class Camera:
    params: np.ndarray
    viewmat: torch.Tensor
    intrinsic: torch.Tensor
    fit_report: dict
    validation: dict


@dataclass
class GaussianState:
    means_base: torch.Tensor
    mean_delta: torch.Tensor
    colors: torch.Tensor
    log_scales: torch.Tensor
    raw_quats: torch.Tensor
    opacity_logits: torch.Tensor
    prior_strength: torch.Tensor

    @property
    def count(self) -> int:
        return int(self.means_base.shape[0])

    def means(self) -> torch.Tensor:
        return self.means_base + self.mean_delta

    def scales(self) -> torch.Tensor:
        return torch.exp(self.log_scales)

    def opacities(self) -> torch.Tensor:
        return torch.sigmoid(self.opacity_logits)[:, 0]

    def quats(self) -> torch.Tensor:
        return F.normalize(self.raw_quats, dim=1)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rodrigues(values: np.ndarray) -> np.ndarray:
    return np.asarray(_rodrigues(np.asarray(values, dtype=np.float64)), dtype=np.float64)


def viewmat_from_params(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy, rx, ry, rz, tx, ty, tz = params
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :3] = rodrigues(np.asarray([rx, ry, rz])).astype(np.float32)
    viewmat[:3, 3] = np.asarray([tx, ty, tz], dtype=np.float32)
    intrinsic = np.asarray(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return viewmat, intrinsic


def project_points(
    points: torch.Tensor,
    viewmat: torch.Tensor,
    intrinsic: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rotation = viewmat[:3, :3]
    translation = viewmat[:3, 3]
    camera_points = points @ rotation.T + translation
    depth = camera_points[:, 2]
    u = intrinsic[0, 0] * camera_points[:, 0] / depth.clamp_min(1e-8) + intrinsic[0, 2]
    v = intrinsic[1, 1] * camera_points[:, 1] / depth.clamp_min(1e-8) + intrinsic[1, 2]
    return torch.stack([u, v], dim=1), depth


def rpb_to_dict(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    scalar_names = {
        "lineOffset": "LINE_OFF",
        "sampOffset": "SAMP_OFF",
        "latOffset": "LAT_OFF",
        "longOffset": "LONG_OFF",
        "heightOffset": "HEIGHT_OFF",
        "lineScale": "LINE_SCALE",
        "sampScale": "SAMP_SCALE",
        "latScale": "LAT_SCALE",
        "longScale": "LONG_SCALE",
        "heightScale": "HEIGHT_SCALE",
    }
    vector_names = {
        "lineNumCoef": "LINE_NUM_COEFF",
        "lineDenCoef": "LINE_DEN_COEFF",
        "sampNumCoef": "SAMP_NUM_COEFF",
        "sampDenCoef": "SAMP_DEN_COEFF",
    }
    values: dict[str, float] = {}
    for old, new in scalar_names.items():
        match = re.search(old + r"\s*=\s*([-\d\.Ee+]+)", text)
        if not match:
            raise ValueError(f"Missing {old} in {path}")
        values[new] = float(match.group(1))
    for old, new in vector_names.items():
        match = re.search(old + r"\s*=\s*\(([^)]*)\)", text, re.S)
        if not match:
            raise ValueError(f"Missing {old} in {path}")
        coefficients = [
            float(value)
            for value in match.group(1).replace("\n", " ").split(",")
            if value.strip()
        ]
        if len(coefficients) != 20:
            raise ValueError(f"{old} has {len(coefficients)} coefficients")
        for index, value in enumerate(coefficients, start=1):
            values[f"{new}_{index}"] = value
    return values


class GF7RPC:
    """GF-7 RPB polynomial ordering used by the project's validated fit."""

    def __init__(self, values: dict[str, float]):
        self.line_off = float(values["LINE_OFF"])
        self.samp_off = float(values["SAMP_OFF"])
        self.lat_off = float(values["LAT_OFF"])
        self.lon_off = float(values["LONG_OFF"])
        self.h_off = float(values["HEIGHT_OFF"])
        self.line_scale = float(values["LINE_SCALE"])
        self.samp_scale = float(values["SAMP_SCALE"])
        self.lat_scale = float(values["LAT_SCALE"])
        self.lon_scale = float(values["LONG_SCALE"])
        self.h_scale = float(values["HEIGHT_SCALE"])
        self.line_num = np.asarray(
            [values[f"LINE_NUM_COEFF_{i}"] for i in range(1, 21)]
        )
        self.line_den = np.asarray(
            [values[f"LINE_DEN_COEFF_{i}"] for i in range(1, 21)]
        )
        self.samp_num = np.asarray(
            [values[f"SAMP_NUM_COEFF_{i}"] for i in range(1, 21)]
        )
        self.samp_den = np.asarray(
            [values[f"SAMP_DEN_COEFF_{i}"] for i in range(1, 21)]
        )

    @staticmethod
    def _poly(coef, L, P, H):
        return (
            coef[0]
            + coef[1] * L
            + coef[2] * P
            + coef[3] * H
            + coef[4] * L * P
            + coef[5] * L * H
            + coef[6] * P * H
            + coef[7] * L * L
            + coef[8] * P * P
            + coef[9] * H * H
            + coef[10] * P * L * H
            + coef[11] * L**3
            + coef[12] * L * P * P
            + coef[13] * L * H * H
            + coef[14] * L * L * P
            + coef[15] * P**3
            + coef[16] * P * H * H
            + coef[17] * L * L * H
            + coef[18] * P * P * H
            + coef[19] * H**3
        )

    def forward(self, lon, lat, height):
        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)
        height = np.asarray(height, dtype=float)
        L = (lon - self.lon_off) / self.lon_scale
        P = (lat - self.lat_off) / self.lat_scale
        H = (height - self.h_off) / self.h_scale
        line = (
            self._poly(self.line_num, L, P, H)
            / self._poly(self.line_den, L, P, H)
            * self.line_scale
            + self.line_off
        )
        samp = (
            self._poly(self.samp_num, L, P, H)
            / self._poly(self.samp_den, L, P, H)
            * self.samp_scale
            + self.samp_off
        )
        return line, samp


def crop_camera(
    params_full: np.ndarray,
    crop_row: int,
    crop_col: int,
    crop_size: int,
    target_size: int,
) -> np.ndarray:
    params = params_full.copy()
    params[0] *= target_size / float(crop_size)
    params[1] *= target_size / float(crop_size)
    params[2] = (params[2] - crop_col) * target_size / float(crop_size)
    params[3] = (params[3] - crop_row) * target_size / float(crop_size)
    return params


def read_adjustment(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
    if len(lines) < 2 or len(lines[0]) != 3 or len(lines[1]) != 4:
        raise ValueError(f"Unsupported ASP adjustment file: {path}")
    translation_ecef = np.asarray([float(value) for value in lines[0]], dtype=np.float64)
    quaternion_wxyz = np.asarray([float(value) for value in lines[1]], dtype=np.float64)
    quaternion_wxyz /= np.linalg.norm(quaternion_wxyz)
    return translation_ecef, quaternion_wxyz


def apply_asp_adjustment(
    original_params: np.ndarray,
    translation_ecef: np.ndarray,
    quaternion_wxyz: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Apply ASP's ECEF translation and camera-center quaternion to a pinhole."""
    rotation = rodrigues(original_params[4:7])
    translation = original_params[7:10]
    center = -rotation.T @ translation
    frame = EnuFrame(CENTER_LON, CENTER_LAT, HEIGHT_ORIGIN_M)
    ecef_to_enu = frame.M
    translation_enu = ecef_to_enu @ translation_ecef
    rotation_ecef = Rotation.from_quat(
        [
            quaternion_wxyz[1],
            quaternion_wxyz[2],
            quaternion_wxyz[3],
            quaternion_wxyz[0],
        ]
    ).as_matrix()
    rotation_enu = ecef_to_enu @ rotation_ecef @ ecef_to_enu.T
    rotation_adjusted = rotation @ rotation_enu
    translation_adjusted = (
        rotation @ translation_enu - rotation_adjusted @ center
    )
    adjusted_center = -rotation_adjusted.T @ translation_adjusted
    params = original_params.copy()
    params[4:7] = Rotation.from_matrix(rotation_adjusted).as_rotvec()
    params[7:10] = translation_adjusted
    return params, {
        "translation_ecef_m": translation_ecef.tolist(),
        "quaternion_wxyz": quaternion_wxyz.tolist(),
        "camera_center_shift_m": float(np.linalg.norm(adjusted_center - center)),
        "camera_center_shift_enu_m": (adjusted_center - center).tolist(),
    }


def build_corrected_cameras(cache: np.lib.npyio.NpzFile) -> list[Camera]:
    cameras: list[Camera] = []
    for index in range(2):
        view = VIEWS[index]
        original_params = np.asarray(cache[f"params{index}"], dtype=np.float64)
        translation, quaternion = read_adjustment(view["adjust"])
        params_crop, adjustment = apply_asp_adjustment(
            original_params, translation, quaternion
        )
        fit_report = {
            "source": "cached original RPC pinhole fit plus ASP .adjust",
            "original_params": original_params.tolist(),
            "adjusted_params": params_crop.tolist(),
            "adjust_file": str(view["adjust"]),
            "adjust_sha256": sha256_file(view["adjust"]),
            **adjustment,
        }
        viewmat, intrinsic = viewmat_from_params(params_crop)
        cameras.append(
            Camera(
                params=params_crop,
                viewmat=torch.tensor(viewmat, dtype=torch.float32, device=DEVICE),
                intrinsic=torch.tensor(
                    intrinsic, dtype=torch.float32, device=DEVICE
                ),
                fit_report=fit_report,
                validation={},
            )
        )
    return cameras


def camera_shift_report(
    cameras: list[Camera],
    cache: np.lib.npyio.NpzFile,
) -> dict:
    points = torch.tensor(
        np.stack(
            [
                cache["grid_x"].ravel(),
                cache["grid_y"].ravel(),
                cache["heights"].ravel(),
            ],
            axis=1,
        ),
        dtype=torch.float32,
        device=DEVICE,
    )
    report = {}
    for index, camera in enumerate(cameras):
        old_params = np.asarray(cache[f"params{index}"], dtype=np.float64)
        old_viewmat, old_intrinsic = viewmat_from_params(old_params)
        old_uv, _ = project_points(
            points,
            torch.tensor(old_viewmat, dtype=torch.float32, device=DEVICE),
            torch.tensor(old_intrinsic, dtype=torch.float32, device=DEVICE),
        )
        new_uv, _ = project_points(points, camera.viewmat, camera.intrinsic)
        shift = torch.linalg.norm(new_uv - old_uv, dim=1)
        report[f"view{index}"] = {
            "median_px": float(shift.median().item()),
            "p95_px": float(torch.quantile(shift, 0.95).item()),
            "max_px": float(shift.max().item()),
        }
    return report


def read_raster_on_grid(
    path: Path,
    bounds_utm: tuple[float, float, float, float],
    size: int,
) -> tuple[np.ndarray, rasterio.Affine]:
    left, bottom, right, top = bounds_utm
    transform = from_bounds(left, bottom, right, top, size, size)
    destination = np.full((size, size), np.nan, dtype=np.float32)
    with rasterio.open(path) as source:
        if source.crs is None:
            raise ValueError(f"Raster CRS is missing: {path}")
        if source.crs.to_string() != UTM_CRS:
            projected = np.full((size, size), np.nan, dtype=np.float32)
            reproject(
                rasterio.band(source, 1),
                projected,
                src_transform=source.transform,
                src_crs=source.crs,
                dst_transform=transform,
                dst_crs=UTM_CRS,
                src_nodata=source.nodata,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
                num_threads=4,
            )
            destination = projected
        else:
            row_start, col_start = rasterio.transform.rowcol(
                source.transform, left, top
            )
            row_stop, col_stop = rasterio.transform.rowcol(
                source.transform, right, bottom
            )
            row_start = max(0, min(source.height, int(row_start)))
            row_stop = max(0, min(source.height, int(row_stop) + 1))
            col_start = max(0, min(source.width, int(col_start)))
            col_stop = max(0, min(source.width, int(col_stop) + 1))
            window = Window(
                col_start,
                row_start,
                max(1, col_stop - col_start),
                max(1, row_stop - row_start),
            )
            array = source.read(
                1,
                window=window,
                out_shape=(size, size),
                boundless=True,
                masked=True,
                resampling=Resampling.bilinear,
            ).astype(np.float32)
            destination = array.filled(np.nan)
    valid = np.isfinite(destination)
    if not valid.any():
        raise ValueError(f"No valid pixels in grid area for {path}")
    if not valid.all():
        nearest = ndimage.distance_transform_edt(
            ~valid,
            return_distances=False,
            return_indices=True,
        )
        destination = destination[tuple(nearest)]
    return destination.astype(np.float32), transform


def bilinear_sample_grid(
    grid: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    bounds_utm: tuple[float, float, float, float],
) -> np.ndarray:
    left, bottom, right, top = bounds_utm
    height, width = grid.shape
    col = (x - left) / (right - left) * (width - 1)
    row = (top - y) / (top - bottom) * (height - 1)
    return ndimage.map_coordinates(
        grid,
        [row, col],
        order=1,
        mode="nearest",
    ).astype(np.float32)


def load_laz_points(
    path: Path,
    bounds_utm: tuple[float, float, float, float],
    cap: int,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    left, bottom, right, top = bounds_utm
    chunks_xyz = []
    chunks_rgb = []
    dimensions = set()
    crs_wkt = None
    assumed_source_crs = None
    total_scanned = 0
    with laspy.open(path) as reader:
        dimensions = set(reader.header.point_format.dimension_names)
        crs = reader.header.parse_crs()
        crs_wkt = crs.to_wkt() if crs is not None else None
        transformer = None
        if crs is None:
            mins = np.asarray(reader.header.mins[:2], dtype=np.float64)
            maxs = np.asarray(reader.header.maxs[:2], dtype=np.float64)
            if (
                np.all(np.abs(mins) <= (180.0, 90.0))
                and np.all(np.abs(maxs) <= (180.0, 90.0))
            ):
                assumed_source_crs = "EPSG:4326"
                transformer = Transformer.from_crs(
                    assumed_source_crs, UTM_CRS, always_xy=True
                )
            else:
                raise ValueError(
                    f"LAZ CRS is missing and coordinate bounds do not support "
                    f"a declared DSM Builder EPSG:4326 assumption: {path}"
                )
        elif crs.to_string() != UTM_CRS:
            transformer = Transformer.from_crs(crs, UTM_CRS, always_xy=True)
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
            chunks_xyz.append(np.stack([x[selected], y[selected], z[selected]], axis=1))
            if {"red", "green", "blue"}.issubset(dimensions):
                rgb = np.stack(
                    [
                        np.asarray(chunk.red[selected], dtype=np.float32),
                        np.asarray(chunk.green[selected], dtype=np.float32),
                        np.asarray(chunk.blue[selected], dtype=np.float32),
                    ],
                    axis=1,
                )
                chunks_rgb.append(rgb)
    if not chunks_xyz:
        raise ValueError(f"No LAZ points inside the 1 km AOI: {path}")
    xyz = np.concatenate(chunks_xyz, axis=0)
    rgb = np.concatenate(chunks_rgb, axis=0) if chunks_rgb else None
    report = {
        "path": str(path),
        "sha256": sha256_file(path),
        "source_crs_wkt": crs_wkt,
        "assumed_source_crs": assumed_source_crs,
        "coordinates_transformed_to": UTM_CRS,
        "dimensions": sorted(dimensions),
        "scanned_points": total_scanned,
        "aoi_points": int(len(xyz)),
        "color_fields_present": rgb is not None,
    }
    if len(xyz) > cap:
        rng = np.random.default_rng(SEED)
        selected = np.sort(rng.choice(len(xyz), size=cap, replace=False))
        xyz = xyz[selected]
        if rgb is not None:
            rgb = rgb[selected]
        report["subsampled_to"] = cap
    return xyz.astype(np.float32), rgb, report


def normalize_laz_colors(rgb: np.ndarray | None) -> np.ndarray | None:
    if rgb is None or not np.isfinite(rgb).any() or float(np.max(rgb)) <= 0.0:
        return None
    values = rgb.astype(np.float32)
    if float(np.max(values)) > 1.5:
        denominator = 65535.0 if float(np.max(values)) > 255.0 else 255.0
        values /= denominator
    lo, hi = np.percentile(values, [1.0, 99.0])
    return np.clip((values - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)


def project_numpy_points(
    points: np.ndarray,
    params: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy, rx, ry, rz, tx, ty, tz = params
    rotation = rodrigues(np.asarray([rx, ry, rz]))
    camera_points = points @ rotation.T + np.asarray([tx, ty, tz])
    depth = camera_points[:, 2]
    u = fx * camera_points[:, 0] / depth + cx
    v = fy * camera_points[:, 1] / depth + cy
    return np.stack([u, v], axis=1), depth


def colors_from_views(
    points: np.ndarray,
    cameras: list[Camera],
    targets: list[torch.Tensor],
) -> np.ndarray:
    colors_sum = np.zeros((len(points), 3), dtype=np.float64)
    colors_count = np.zeros((len(points), 1), dtype=np.float64)
    for camera, target in zip(cameras, targets):
        uv, depth = project_numpy_points(points, camera.params)
        image = target.detach().cpu().permute(1, 2, 0).numpy()
        height, width = image.shape[:2]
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
        sampled = np.stack(
            [
                ndimage.map_coordinates(
                    image[..., channel],
                    [uv[inside, 1], uv[inside, 0]],
                    order=1,
                    mode="nearest",
                )
                for channel in range(3)
            ],
            axis=1,
        )
        colors_sum[inside] += sampled
        colors_count[inside] += 1.0
    covered = colors_count[:, 0] > 0
    colors = np.empty((len(points), 3), dtype=np.float32)
    colors[covered] = colors_sum[covered] / colors_count[covered]
    colors[~covered] = 0.20
    return np.clip(colors, 0.01, 0.99)


def initialize_points(
    dsm_path: Path,
    laz_path: Path | None,
    cameras: list[Camera],
    cache: np.lib.npyio.NpzFile,
    targets: list[torch.Tensor],
    initial_cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    center_e, center_n = Transformer.from_crs(
        "EPSG:4326", UTM_CRS, always_xy=True
    ).transform(CENTER_LON, CENTER_LAT)
    bounds_utm = (
        center_e - AOI_HALF_M,
        center_n - AOI_HALF_M,
        center_e + AOI_HALF_M,
        center_n + AOI_HALF_M,
    )
    prior_grid, _ = read_raster_on_grid(dsm_path, bounds_utm, 512)
    gy, gx = np.gradient(prior_grid, 1000.0 / 511.0, 1000.0 / 511.0)
    gradient_grid = np.hypot(gx, gy)
    init_report = {
        "dsm_path": str(dsm_path),
        "dsm_sha256": sha256_file(dsm_path),
        "aoi_bounds_utm": list(bounds_utm),
        "dsm_height_percentiles_m": np.percentile(
            prior_grid, [1, 50, 99]
        ).round(4).tolist(),
    }
    xyz_abs = None
    laz_rgb = None
    if laz_path is not None and laz_path.exists():
        xyz_abs, laz_rgb, laz_report = load_laz_points(
            laz_path, bounds_utm, initial_cap
        )
        init_report["laz"] = laz_report
    if xyz_abs is None:
        grid_n = min(384, int(math.sqrt(initial_cap)))
        axis = np.linspace(-AOI_HALF_M, AOI_HALF_M, grid_n, dtype=np.float32)
        gxv, gyv = np.meshgrid(axis, -axis)
        z_prior = bilinear_sample_grid(
            prior_grid, gxv.ravel(), gyv.ravel(), bounds_utm
        )
        xyz_abs = np.stack(
            [
                gxv.ravel() + center_e,
                gyv.ravel() + center_n,
                z_prior,
            ],
            axis=1,
        ).astype(np.float32)
        init_report["initialization"] = "corrected DSM regular grid"
    else:
        init_report["initialization"] = "DSM Builder LAZ"

    prior_z = bilinear_sample_grid(prior_grid, xyz_abs[:, 0], xyz_abs[:, 1], bounds_utm)
    dz = xyz_abs[:, 2] - prior_z
    sigma = 1.4826 * float(np.median(np.abs(dz - np.median(dz))))
    max_dz = max(35.0, min(120.0, 4.5 * sigma))
    keep = np.isfinite(dz) & (np.abs(dz) <= max_dz)
    xyz_abs = xyz_abs[keep]
    prior_z = prior_z[keep]
    if laz_rgb is not None:
        laz_rgb = laz_rgb[keep]
    gradient = bilinear_sample_grid(
        gradient_grid, xyz_abs[:, 0], xyz_abs[:, 1], bounds_utm
    )
    if len(xyz_abs) > initial_cap:
        rng = np.random.default_rng(SEED + 1)
        edge_reference = max(float(np.percentile(gradient, 90)), 1e-3)
        selection_weight = 1.0 + 3.0 * np.clip(
            gradient / edge_reference, 0.0, 4.0
        )
        selection_weight /= selection_weight.sum()
        index = np.sort(
            rng.choice(
                len(xyz_abs),
                initial_cap,
                replace=False,
                p=selection_weight,
            )
        )
        xyz_abs = xyz_abs[index]
        prior_z = prior_z[index]
        gradient = gradient[index]
        if laz_rgb is not None:
            laz_rgb = laz_rgb[index]

    means_z_abs = prior_z.copy()
    if xyz_abs.shape[0] and init_report.get("initialization") == "DSM Builder LAZ":
        means_z_abs = xyz_abs[:, 2].copy()
    means = np.stack(
        [
            xyz_abs[:, 0] - center_e,
            xyz_abs[:, 1] - center_n,
            means_z_abs - HEIGHT_ORIGIN_M,
        ],
        axis=1,
    ).astype(np.float32)
    colors = normalize_laz_colors(laz_rgb)
    if colors is None:
        colors = colors_from_views(means, cameras, targets)
        init_report["color_source"] = "bilinear average of corrected T2 views"
    else:
        init_report["color_source"] = "LAZ RGB"
    prior_strength = np.clip(1.0 / (1.0 + gradient / 3.0), 0.18, 1.0).astype(
        np.float32
    )
    init_report.update(
        {
            "initial_gaussian_count": int(len(means)),
            "geometry_height_source": (
                "LAZ ellipsoidal heights"
                if init_report.get("initialization") == "DSM Builder LAZ"
                else "corrected DSM"
            ),
            "height_outlier_gate_m": max_dz,
            "height_outlier_rejected": int((~keep).sum()),
            "prior_gradient_percentiles_m_per_m": np.percentile(
                gradient, [1, 50, 90, 99]
            ).round(4).tolist(),
        }
    )
    return means, colors, prior_z.astype(np.float32), prior_strength, prior_grid, init_report


def make_optimizer(state: GaussianState) -> torch.optim.Adam:
    return torch.optim.Adam(
        [
            {"params": [state.mean_delta], "lr": 0.055},
            {"params": [state.colors], "lr": 0.010},
            {"params": [state.log_scales], "lr": 0.005},
            {"params": [state.raw_quats], "lr": 0.0012},
            {"params": [state.opacity_logits], "lr": 0.016},
        ]
    )


def render_view(
    state: GaussianState,
    camera: Camera,
    width: int,
    height: int,
    background: torch.Tensor,
    rasterize_mode: str = "antialiased",
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    image, alpha, meta = gsplat.rasterization(
        state.means(),
        state.quats(),
        state.scales(),
        state.opacities(),
        state.colors,
        camera.viewmat[None],
        camera.intrinsic[None],
        width,
        height,
        packed=True,
        backgrounds=background,
        render_mode="RGB",
        rasterize_mode=rasterize_mode,
    )
    return image[0].permute(2, 0, 1), alpha[0, ..., 0], meta


def per_gaussian_scores(
    state: GaussianState,
    cameras: list[Camera],
    targets: list[torch.Tensor],
    masks: list[torch.Tensor],
    width: int,
    height: int,
    background: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    score_sum = torch.zeros(state.count, device=DEVICE)
    radius_sum = torch.zeros(state.count, device=DEVICE)
    valid_views = torch.zeros(state.count, device=DEVICE)
    for camera, target, mask in zip(cameras, targets, masks):
        prediction, _, meta = render_view(
            state, camera, width, height, background
        )
        error = torch.abs(prediction - target).mean(dim=0) * mask
        uv, depth = project_points(state.means(), camera.viewmat, camera.intrinsic)
        inside = (
            torch.isfinite(uv).all(dim=1)
            & (depth > 0)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < width - 1)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < height - 1)
        )
        if not inside.any():
            continue
        normalized = torch.empty_like(uv)
        normalized[:, 0] = uv[:, 0] / (width - 1) * 2.0 - 1.0
        normalized[:, 1] = uv[:, 1] / (height - 1) * 2.0 - 1.0
        sampled = F.grid_sample(
            error[None, None],
            normalized[inside][None, None],
            mode="bilinear",
            align_corners=True,
        )[0, 0, 0]
        radii = meta.get("radii")
        if radii is None:
            radius = torch.full(
                (state.count,), 1.0, device=DEVICE, dtype=torch.float32
            )
        else:
            radii = radii.detach().reshape(-1, radii.shape[-1]).float()
            per_gaussian_radius = radii.mean(dim=1)
            gaussian_ids = meta.get("gaussian_ids")
            radius = torch.zeros(
                state.count, device=DEVICE, dtype=torch.float32
            )
            if gaussian_ids is None:
                if per_gaussian_radius.numel() != state.count:
                    raise RuntimeError(
                        "gsplat radii are sparse but gaussian_ids are missing"
                    )
                radius = per_gaussian_radius
            else:
                radius[gaussian_ids.detach().long()] = per_gaussian_radius
        score_sum[inside] += sampled * (1.0 + 0.12 * radius[inside])
        radius_sum[inside] += radius[inside]
        valid_views[inside] += 1.0
    score = score_sum / valid_views.clamp_min(1.0)
    radius = radius_sum / valid_views.clamp_min(1.0)
    return score, radius


def prune_state(state: GaussianState, mask: torch.Tensor) -> GaussianState:
    if int(mask.sum()) < max(1000, state.count // 10):
        return state
    return GaussianState(
        means_base=state.means()[mask].detach(),
        mean_delta=torch.zeros(
            (int(mask.sum()), 3), dtype=torch.float32, device=DEVICE
        ).requires_grad_(True),
        colors=state.colors[mask].detach().clone().requires_grad_(True),
        log_scales=state.log_scales[mask].detach().clone().requires_grad_(True),
        raw_quats=state.raw_quats[mask].detach().clone().requires_grad_(True),
        opacity_logits=state.opacity_logits[mask]
        .detach()
        .clone()
        .requires_grad_(True),
        prior_strength=state.prior_strength[mask].detach(),
    )


def densify_state(
    state: GaussianState,
    cameras: list[Camera],
    targets: list[torch.Tensor],
    masks: list[torch.Tensor],
    width: int,
    height: int,
    background: torch.Tensor,
    iteration: int,
) -> tuple[GaussianState, dict]:
    opacities = state.opacities().detach()
    scales = state.scales().detach()
    prune_mask = (
        (opacities >= 0.005)
        & torch.isfinite(scales).all(dim=1)
        & (scales[:, 0] <= 18.0)
        & (scales[:, 1] <= 18.0)
        & (scales[:, 2] <= 12.0)
    )
    before_prune = state.count
    state = prune_state(state, prune_mask)
    pruned = before_prune - state.count
    if state.count >= MAX_GAUSSIANS:
        return state, {
            "iteration": iteration,
            "pruned": pruned,
            "cloned": 0,
            "split_children": 0,
            "count_after": state.count,
        }

    with torch.no_grad():
        score, radius = per_gaussian_scores(
            state, cameras, targets, masks, width, height, background
        )
    visible = (opacities[prune_mask] > 0.01) & (radius > 0) & torch.isfinite(score)
    if int(visible.sum()) < 100:
        return state, {
            "iteration": iteration,
            "pruned": pruned,
            "cloned": 0,
            "split_children": 0,
            "count_after": state.count,
            "reason": "too few visible Gaussians",
        }
    score_q = torch.quantile(score[visible], 0.72)
    radius_mid = torch.median(radius[visible])
    high_score = visible & (score >= score_q)
    clone_candidates = high_score & (radius <= radius_mid)
    split_candidates = visible & (score >= torch.quantile(score[visible], 0.82)) & (
        radius > radius_mid
    )
    budget = min(MAX_GAUSSIANS - state.count, max(12_000, state.count // 4))
    clone_budget = min(int(0.55 * budget), int(clone_candidates.sum()))
    split_budget = min(
        int((budget - clone_budget) / 2),
        int(split_candidates.sum()),
    )
    if clone_budget <= 0 and split_budget <= 0:
        return state, {
            "iteration": iteration,
            "pruned": pruned,
            "cloned": 0,
            "split_children": 0,
            "count_after": state.count,
        }
    clone_idx = torch.topk(
        torch.where(
            clone_candidates,
            score,
            torch.full_like(score, -1.0),
        ),
        k=clone_budget,
    ).indices
    split_idx = torch.topk(
        torch.where(
            split_candidates,
            score,
            torch.full_like(score, -1.0),
        ),
        k=split_budget,
    ).indices
    attributes = [
        state.means_base,
        state.colors,
        state.log_scales,
        state.raw_quats,
        state.opacity_logits,
        state.prior_strength,
    ]
    additions = []
    if clone_budget:
        clone_attributes = [item[clone_idx] for item in attributes]
        clone_attributes[2] = clone_attributes[2] - 0.05
        clone_attributes[5] = clone_attributes[5] * 0.72
        additions.append(clone_attributes)
    if split_budget:
        parent_means = state.means()[split_idx]
        parent_scales = state.scales()[split_idx]
        for _ in range(2):
            jitter = torch.randn_like(parent_means) * parent_scales * 0.35
            split_means_base = parent_means + jitter
            split_attributes = [
                split_means_base,
                state.colors[split_idx],
                state.log_scales[split_idx] - math.log(1.35),
                state.raw_quats[split_idx],
                state.opacity_logits[split_idx] - 0.18,
                state.prior_strength[split_idx] * 0.55,
            ]
            additions.append(split_attributes)

    new_means_base = torch.cat(
        [state.means().detach()]
        + [addition[0].detach() for addition in additions],
        dim=0,
    )
    new_colors = torch.cat(
        [state.colors.detach()]
        + [addition[1].detach() for addition in additions],
        dim=0,
    )
    new_log_scales = torch.cat(
        [state.log_scales.detach()]
        + [addition[2].detach() for addition in additions],
        dim=0,
    )
    new_quats = torch.cat(
        [state.raw_quats.detach()]
        + [addition[3].detach() for addition in additions],
        dim=0,
    )
    new_opacity_logits = torch.cat(
        [state.opacity_logits.detach()]
        + [addition[4].detach() for addition in additions],
        dim=0,
    )
    new_prior_strength = torch.cat(
        [state.prior_strength.detach()]
        + [addition[5].detach() for addition in additions],
        dim=0,
    )
    new_state = GaussianState(
        means_base=new_means_base,
        mean_delta=torch.zeros(
            (len(new_means_base), 3), dtype=torch.float32, device=DEVICE
        ).requires_grad_(True),
        colors=new_colors.clone().requires_grad_(True),
        log_scales=new_log_scales.clone().requires_grad_(True),
        raw_quats=new_quats.clone().requires_grad_(True),
        opacity_logits=new_opacity_logits.clone().requires_grad_(True),
        prior_strength=new_prior_strength,
    )
    torch.cuda.empty_cache()
    return new_state, {
        "iteration": iteration,
        "pruned": pruned,
        "cloned": int(clone_budget),
        "split_parents": int(split_budget),
        "split_children": int(2 * split_budget),
        "count_before": before_prune,
        "count_after": new_state.count,
        "score_quantile": float(score_q.item()),
        "radius_median_px": float(radius_mid.item()),
    }


def rasterize_heightmap(
    state: GaussianState,
    size: int,
    bounds_utm: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return rasterize_height_arrays(
        state.means().detach().cpu().numpy(),
        state.opacities().detach().cpu().numpy(),
        size,
        bounds_utm,
    )


def rasterize_height_arrays(
    means: np.ndarray,
    opacities: np.ndarray,
    size: int,
    bounds_utm: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = np.asarray(means, dtype=np.float64)
    opacities = np.asarray(opacities, dtype=np.float64)
    center_e, center_n = Transformer.from_crs(
        "EPSG:4326", UTM_CRS, always_xy=True
    ).transform(CENTER_LON, CENTER_LAT)
    x = center_e + means[:, 0]
    y = center_n + means[:, 1]
    z = means[:, 2] + HEIGHT_ORIGIN_M
    left, bottom, right, top = bounds_utm
    col = np.floor((x - left) / (right - left) * size).astype(np.int64)
    row = np.floor((top - y) / (top - bottom) * size).astype(np.int64)
    valid = (
        np.isfinite(z)
        & (opacities > 1e-4)
        & (col >= 0)
        & (col < size)
        & (row >= 0)
        & (row < size)
    )
    sums = np.zeros((size, size), dtype=np.float64)
    weights = np.zeros((size, size), dtype=np.float64)
    np.add.at(sums, (row[valid], col[valid]), z[valid] * opacities[valid])
    np.add.at(weights, (row[valid], col[valid]), opacities[valid])
    occupied = weights > 1e-6
    height = np.full((size, size), np.nan, dtype=np.float32)
    height[occupied] = (sums[occupied] / weights[occupied]).astype(np.float32)
    filled = height.copy()
    if not occupied.all():
        nearest = ndimage.distance_transform_edt(
            ~occupied,
            return_distances=False,
            return_indices=True,
        )
        filled = filled[tuple(nearest)]
    return filled, occupied, weights


def height_metrics(
    height: np.ndarray,
    occupied: np.ndarray,
    reference: np.ndarray,
    pixel_size_m: float,
) -> dict:
    valid = occupied & np.isfinite(height) & np.isfinite(reference)
    difference = height[valid] - reference[valid]
    gy, gx = np.gradient(reference, pixel_size_m, pixel_size_m)
    gradient = np.hypot(gx, gy)
    threshold = float(np.percentile(gradient[valid], 90))
    edge = valid & (gradient >= threshold)
    edge_difference = height[edge] - reference[edge]
    return {
        "valid_cells": int(valid.sum()),
        "occupied_fraction": float(occupied.mean()),
        "mae_m": float(np.mean(np.abs(difference))),
        "rmse_m": float(np.sqrt(np.mean(difference**2))),
        "p95_abs_m": float(np.percentile(np.abs(difference), 95)),
        "bias_m": float(np.mean(difference)),
        "high_gradient_edge_threshold_m_per_px": threshold,
        "high_gradient_edge_cells": int(edge.sum()),
        "high_gradient_edge_mae_m": float(np.mean(np.abs(edge_difference))),
        "high_gradient_edge_p95_abs_m": float(
            np.percentile(np.abs(edge_difference), 95)
        ),
        "edge_metric_note": (
            "High-gradient edge proxy; no building footprint mask is available."
        ),
    }


def write_height_geotiff(
    path: Path,
    height: np.ndarray,
    bounds_utm: tuple[float, float, float, float],
) -> None:
    size = height.shape[0]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="float32",
        crs=UTM_CRS,
        transform=from_bounds(*bounds_utm, size, size),
        nodata=np.nan,
        compress="deflate",
        tiled=True,
    ) as destination:
        destination.write(height, 1)


def weighted_prior_loss(
    state: GaussianState,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = state.prior_strength
    xy = F.smooth_l1_loss(
        state.mean_delta[:, :2],
        torch.zeros_like(state.mean_delta[:, :2]),
        beta=3.0,
        reduction="none",
    ).mean(dim=1)
    z = F.smooth_l1_loss(
        state.mean_delta[:, 2],
        torch.zeros_like(state.mean_delta[:, 2]),
        beta=8.0,
        reduction="none",
    )
    return (
        (xy * weights).sum() / weights.sum().clamp_min(1e-6),
        (z * weights).sum() / weights.sum().clamp_min(1e-6),
    )


def make_state(
    means: np.ndarray,
    colors: np.ndarray,
    prior_strength: np.ndarray,
) -> GaussianState:
    means_base = torch.tensor(means, dtype=torch.float32, device=DEVICE)
    initial_scale = torch.tensor(
        [1.35, 1.35, 0.75], dtype=torch.float32, device=DEVICE
    )
    log_scales = torch.log(initial_scale).repeat(len(means_base), 1)
    raw_quats = torch.zeros((len(means_base), 4), dtype=torch.float32, device=DEVICE)
    raw_quats[:, 0] = 1.0
    return GaussianState(
        means_base=means_base,
        mean_delta=torch.zeros(
            (len(means_base), 3), dtype=torch.float32, device=DEVICE
        ).requires_grad_(True),
        colors=torch.tensor(colors, dtype=torch.float32, device=DEVICE).requires_grad_(
            True
        ),
        log_scales=log_scales.requires_grad_(True),
        raw_quats=raw_quats.requires_grad_(True),
        opacity_logits=torch.full(
            (len(means_base), 1),
            1.25,
            dtype=torch.float32,
            device=DEVICE,
        ).requires_grad_(True),
        prior_strength=torch.tensor(
            prior_strength, dtype=torch.float32, device=DEVICE
        ),
    )


def camera_mask(
    camera: Camera,
    cache: np.lib.npyio.NpzFile,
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
    uv, depth = project_numpy_points(points, camera.params)
    finite = np.isfinite(uv).all(axis=1) & (depth > 0)
    uv = uv[finite]
    if len(uv) < 4:
        raise RuntimeError("Corrected camera projects too few reconstruction points")
    rounded = np.round(uv).astype(np.int32)
    rounded[:, 0] = np.clip(rounded[:, 0], 0, width - 1)
    rounded[:, 1] = np.clip(rounded[:, 1], 0, height - 1)
    hull = cv2.convexHull(rounded)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    mask = cv2.erode(mask, np.ones((9, 9), dtype=np.uint8), iterations=1)
    if mask.mean() < 0.15:
        raise RuntimeError(f"Reconstruction mask covers only {mask.mean():.3%}")
    return mask.astype(bool)


def run_mode(
    mode: str,
    iterations: int,
    output_root: Path,
    dsm_path: Path,
    laz_path: Path | None,
    reference_dem_path: Path,
    initial_cap: int,
    densify_intervals: list[int],
    cameras: list[Camera],
    cache: np.lib.npyio.NpzFile,
    camera_manifest: dict,
) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    mode_root = output_root / mode
    checkpoint_root = mode_root / "checkpoints"
    mode_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    height = int(cache["size0"][0])
    width = int(cache["size0"][1])
    if width != int(cache["size1"][1]) or height != int(cache["size1"][0]):
        raise RuntimeError("Corrected-camera path expects equal target dimensions")
    targets = [
        torch.tensor(cache[f"target{index}"], dtype=torch.float32, device=DEVICE)
        .permute(2, 0, 1)
        .contiguous()
        for index in range(2)
    ]
    masks_np = [
        camera_mask(camera, cache, width, height) for camera in cameras
    ]
    masks = [torch.tensor(mask, device=DEVICE) for mask in masks_np]
    for index, mask in enumerate(masks_np):
        Image.fromarray((mask * 255).astype(np.uint8)).save(
            mode_root / f"view{index}_mask.png"
        )

    center_e, center_n = Transformer.from_crs(
        "EPSG:4326", UTM_CRS, always_xy=True
    ).transform(CENTER_LON, CENTER_LAT)
    bounds_utm = (
        center_e - AOI_HALF_M,
        center_n - AOI_HALF_M,
        center_e + AOI_HALF_M,
        center_n + AOI_HALF_M,
    )
    means_np, colors_np, prior_z, prior_strength, prior_grid, init_report = (
        initialize_points(
            dsm_path,
            laz_path,
            cameras,
            cache,
            targets,
            initial_cap=initial_cap,
        )
    )
    reference_grid, _ = read_raster_on_grid(reference_dem_path, bounds_utm, 512)
    state = make_state(means_np, colors_np, prior_strength)
    optimizer = make_optimizer(state)
    background = torch.tensor([0.05, 0.05, 0.05], device=DEVICE)
    history = []
    densify_history = []
    densify_iterations = set(densify_intervals)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()

    for iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        photometric = torch.zeros((), device=DEVICE)
        for camera, target, mask in zip(cameras, targets, masks):
            prediction, alpha, _ = render_view(
                state, camera, width, height, background
            )
            valid = mask[None].expand_as(prediction)
            l1 = torch.abs(prediction - target)[valid].mean()
            dssim = 1.0 - ssim_map(prediction, target)[:, mask].mean()
            coverage = (1.0 - alpha[mask]).mean()
            photometric = photometric + l1 + 0.18 * dssim + 0.001 * coverage
        xy_prior, z_prior = weighted_prior_loss(state)
        scale_center = torch.tensor(
            [math.log(1.35), math.log(1.35), math.log(0.75)],
            device=DEVICE,
        )
        scale_prior = (state.log_scales - scale_center).abs().mean()
        loss = (
            photometric
            + 0.004 * xy_prior
            + 0.0008 * z_prior
            + 0.0002 * scale_prior
        )
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            state.colors.clamp_(0.01, 0.99)
            state.log_scales.clamp_(math.log(0.12), math.log(18.0))
            state.opacity_logits.clamp_(-8.0, 6.0)
            state.mean_delta[:, 0].clamp_(-35.0, 35.0)
            state.mean_delta[:, 1].clamp_(-35.0, 35.0)
            state.mean_delta[:, 2].clamp_(-90.0, 90.0)

        if iteration % 50 == 0 or iteration == iterations - 1:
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
                "allocated_gib": torch.cuda.memory_allocated() / 1024**3,
                "reserved_gib": torch.cuda.memory_reserved() / 1024**3,
            }
            history.append(record)
            print(
                f"{mode} {iteration:04d}/{iterations} "
                f"n={record['gaussian_count']} loss={record['loss']:.5f} "
                f"photo={record['photometric']:.5f} "
                f"|xy|={record['mean_abs_xy_delta_m']:.3f}m "
                f"|z|={record['mean_abs_z_delta_m']:.3f}m "
                f"mem={record['reserved_gib']:.2f}GiB"
            )
        if mode == "dynamic" and iteration + 1 in densify_iterations:
            state, densify_record = densify_state(
                state,
                cameras,
                targets,
                masks,
                width,
                height,
                background,
                iteration + 1,
            )
            optimizer = make_optimizer(state)
            densify_history.append(densify_record)
            print(json.dumps(densify_record, ensure_ascii=False))
        if iteration + 1 in {500, 1000} and iteration + 1 < iterations:
            save_checkpoint(
                checkpoint_root / f"{mode}_iter_{iteration + 1:05d}.npz",
                state.means(),
                state.colors,
                state.log_scales,
                state.raw_quats,
                state.opacity_logits,
                iteration + 1,
            )

    end_event.record()
    torch.cuda.synchronize()
    elapsed_seconds = start_event.elapsed_time(end_event) / 1000.0
    peak_allocated_gib = torch.cuda.max_memory_allocated() / 1024**3
    peak_reserved_gib = torch.cuda.max_memory_reserved() / 1024**3

    means = state.means().detach()
    scales = state.scales().detach()
    quats = state.quats().detach()
    opacities = state.opacities().detach()
    colors = state.colors.detach().clamp(0, 1)
    metrics = {}
    for index, (camera, target, mask) in enumerate(
        zip(cameras, targets, masks)
    ):
        with torch.no_grad():
            prediction, alpha, meta = render_view(
                state, camera, width, height, background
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
                    / max(torch.mean((prediction - target) ** 2).item(), 1e-12)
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
            mode_root / f"view{index}_comparison.png",
        )

    final_npz = mode_root / f"T2_{mode}_gaussians.npz"
    np.savez_compressed(
        final_npz,
        means=means.cpu().numpy().astype(np.float32),
        colors=colors.cpu().numpy().astype(np.float32),
        scales=scales.cpu().numpy().astype(np.float32),
        quats=quats.cpu().numpy().astype(np.float32),
        opacities=opacities.cpu().numpy().astype(np.float32),
    )
    final_checkpoint = checkpoint_root / f"{mode}_final.npz"
    save_checkpoint(
        final_checkpoint,
        means,
        colors,
        state.log_scales,
        state.raw_quats,
        state.opacity_logits,
        iterations,
    )
    write_gaussian_ply(
        mode_root / f"T2_{mode}_gaussians.ply",
        means.cpu().numpy().astype(np.float32),
        colors.cpu().numpy().astype(np.float32),
        scales.cpu().numpy().astype(np.float32),
        quats.cpu().numpy().astype(np.float32),
        opacities.cpu().numpy().astype(np.float32),
    )
    height_raster, occupied, _ = rasterize_heightmap(state, 512, bounds_utm)
    height_path = mode_root / f"T2_{mode}_heightmap.tif"
    write_height_geotiff(height_path, height_raster, bounds_utm)
    height_report = height_metrics(
        height_raster,
        occupied,
        reference_grid,
        pixel_size_m=2.0 * AOI_HALF_M / 512.0,
    )
    render_orbit(
        mode_root / f"T2_{mode}_orbit.gif",
        means,
        quats,
        scales,
        opacities,
        colors,
    )
    baseline = json.loads(BASELINE_REPORT.read_text(encoding="utf-8"))
    report = {
        "schema": "gf7-t2-tieba-3dgs/v1",
        "mode": mode,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "correction_type": "same-track tie-point bundle adjustment",
        "external_gcp_available": False,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "gsplat": gsplat.__version__,
        "seed": SEED,
        "iterations": iterations,
        "elapsed_seconds": elapsed_seconds,
        "gaussian_count": int(len(means)),
        "initialization": init_report,
        "initial_cap": initial_cap,
        "corrected_cameras": camera_manifest,
        "metrics": metrics,
        "height_vs_reference": {
            **height_report,
            "reference_dem": str(reference_dem_path),
            "reference_dem_sha256": sha256_file(reference_dem_path),
            "reference_vertical_datum": "WGS84 ellipsoid",
        },
        "peak_allocated_gib": peak_allocated_gib,
        "peak_reserved_gib": peak_reserved_gib,
        "history": history,
        "densify_history": densify_history,
        "densify_intervals": densify_intervals,
        "baseline_frozen": {
            "report": str(BASELINE_REPORT),
            "gaussian_count": baseline["gaussian_count"],
            "metrics": baseline["metrics"],
            "heightmap": baseline["heightmap"],
        },
        "limitations": [
            "Only two GF-7 PAN views are available.",
            "Image metrics are training-view metrics, not novel-view validation.",
            "No surveyed external GCP was available; correction uses same-track tie-point bundle adjustment.",
            "The external reference elevation is SRTM/Terrarium, not a surveyed DSM.",
            "The edge metric is a high-gradient proxy because no building footprint mask is available.",
        ],
    }
    torch.cuda.empty_cache()
    return report


def write_mode_comparison(
    output_root: Path,
    reports: dict[str, dict],
    reference_dem_path: Path,
) -> dict:
    baseline = json.loads(BASELINE_REPORT.read_text(encoding="utf-8"))
    baseline_model_path = (
        PROJECT_ROOT
        / "outputs"
        / "gf7_3dgs_2026-11-22"
        / "T2"
        / "T2_gaussians.npz"
    )
    baseline_height = {}
    if baseline_model_path.exists():
        center_e, center_n = Transformer.from_crs(
            "EPSG:4326", UTM_CRS, always_xy=True
        ).transform(CENTER_LON, CENTER_LAT)
        bounds_utm = (
            center_e - AOI_HALF_M,
            center_n - AOI_HALF_M,
            center_e + AOI_HALF_M,
            center_n + AOI_HALF_M,
        )
        with np.load(baseline_model_path) as model:
            baseline_height_raster, baseline_occupied, _ = rasterize_height_arrays(
                model["means"],
                model["opacities"],
                512,
                bounds_utm,
            )
        baseline_reference, _ = read_raster_on_grid(
            reference_dem_path, bounds_utm, 512
        )
        baseline_height = height_metrics(
            baseline_height_raster,
            baseline_occupied,
            baseline_reference,
            pixel_size_m=2.0 * AOI_HALF_M / 512.0,
        )
        baseline_height["model"] = str(baseline_model_path)
    comparison = {
        "schema": "gf7-t2-tieba-3dgs-comparison/v1",
        "baseline_frozen_report": str(BASELINE_REPORT),
        "baseline": {
            "gaussian_count": baseline["gaussian_count"],
            "metrics": baseline["metrics"],
            "elapsed_seconds": baseline["elapsed_seconds"],
            "height_vs_reference_on_baseline_occupancy": baseline_height,
        },
        "runs": {},
    }
    for mode, report in reports.items():
        run = {
            "gaussian_count": report["gaussian_count"],
            "metrics": report["metrics"],
            "height_vs_reference": report["height_vs_reference"],
            "elapsed_seconds": report["elapsed_seconds"],
            "peak_allocated_gib": report["peak_allocated_gib"],
            "peak_reserved_gib": report["peak_reserved_gib"],
            "psnr_delta_vs_baseline_db": {},
            "ssim_delta_vs_baseline": {},
        }
        for view in ("view0", "view1"):
            run["psnr_delta_vs_baseline_db"][view] = (
                report["metrics"][view]["masked_psnr_db"]
                - baseline["metrics"][view]["masked_psnr_db"]
            )
            run["ssim_delta_vs_baseline"][view] = (
                report["metrics"][view]["masked_ssim"]
                - baseline["metrics"][view]["masked_ssim"]
            )
        comparison["runs"][mode] = run
    if "static" in reports and "dynamic" in reports:
        comparison["dynamic_minus_static"] = {
            "gaussian_count": reports["dynamic"]["gaussian_count"]
            - reports["static"]["gaussian_count"],
            "elapsed_seconds": reports["dynamic"]["elapsed_seconds"]
            - reports["static"]["elapsed_seconds"],
            "masked_psnr_db": {
                view: reports["dynamic"]["metrics"][view]["masked_psnr_db"]
                - reports["static"]["metrics"][view]["masked_psnr_db"]
                for view in ("view0", "view1")
            },
            "masked_ssim": {
                view: reports["dynamic"]["metrics"][view]["masked_ssim"]
                - reports["static"]["metrics"][view]["masked_ssim"]
                for view in ("view0", "view1")
            },
            "height_mae_m": (
                reports["dynamic"]["height_vs_reference"]["mae_m"]
                - reports["static"]["height_vs_reference"]["mae_m"]
            ),
        }
    (output_root / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dsm", type=Path, required=True)
    parser.add_argument("--laz", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--initial-cap", type=int, default=300_000)
    parser.add_argument(
        "--densify-intervals",
        nargs="+",
        type=int,
        default=[300, 600, 900, 1200],
    )
    parser.add_argument("--modes", nargs="+", choices=["static", "dynamic"], default=["static", "dynamic"])
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "gf7_t2_tieba_3dgs_v3_2026-11-24",
    )
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    if not CACHE_PATH.exists():
        raise FileNotFoundError(CACHE_PATH)
    with np.load(CACHE_PATH) as cache:
        cameras = build_corrected_cameras(cache)
        shift = camera_shift_report(cameras, cache)
        correction_manifest = json.loads(
            (INPUT_ROOT / "manifest.json").read_text(encoding="utf-8")
        )
        manifest = {
            "schema": "gf7-t2-tieba-cameras/v1",
            "correction_type": "same-track tie-point bundle adjustment",
            "external_gcp_available": False,
            "bundle_adjustment": correction_manifest,
            "correction_math": (
                "ASP .adjust applied in local ENU: "
                "R' = R_camera R_adjust; adjusted optical center "
                "C' = C - R_adjust^T T."
            ),
            "frame_origin": {
                "lon0": CENTER_LON,
                "lat0": CENTER_LAT,
                "height0": HEIGHT_ORIGIN_M,
            },
            "camera_shift_from_original_fit": shift,
            "cameras": {},
        }
        for index, camera in enumerate(cameras):
            ba_quality = correction_manifest["inputs"][VIEWS[index]["name"]]
            manifest["cameras"][VIEWS[index]["name"]] = {
                "params": camera.params.tolist(),
                "fit": camera.fit_report,
                "validation": camera.validation,
                "bundle_adjustment_quality": {
                    "residual_mean_px": ba_quality["residual_mean_px"],
                    "residual_median_px": ba_quality["residual_median_px"],
                    "camera_center_change_m": ba_quality["camera_center_change_m"],
                },
            }
        (args.output / "corrected_cameras.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        if args.fit_only:
            return
        reference_dem_path = args.reference
        if reference_dem_path is None:
            reference_dem_path = (
                args.dsm.parent
                / "reference"
                / "ref_dem_ellipsoid_utm_t2_full.tif"
            )
        if not reference_dem_path.exists():
            raise FileNotFoundError(
                f"Reference ellipsoidal DEM is missing: {reference_dem_path}"
            )
        reports = {}
        for mode in args.modes:
            report = run_mode(
                mode,
                args.iterations,
                args.output,
                args.dsm,
                args.laz,
                reference_dem_path,
                args.initial_cap,
                args.densify_intervals,
                cameras,
                cache,
                manifest,
            )
            reports[mode] = report
            (args.output / f"{mode}_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        comparison = write_mode_comparison(
            args.output, reports, reference_dem_path
        )
        print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
