from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from rasterio.windows import Window
from scipy import ndimage

import satellite_3dgs_reconstruct as core


@dataclass
class Grid:
    bounds: tuple[float, float, float, float]
    crs: str
    size: int
    x: np.ndarray
    y: np.ndarray
    easting: np.ndarray
    northing: np.ndarray
    lon: np.ndarray
    lat: np.ndarray

    @property
    def pixel_size(self) -> float:
        return (self.bounds[2] - self.bounds[0]) / self.size


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


def file_record(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    config["_config_path"] = str(path.resolve())
    config["_base_dir"] = str(base)
    config["output"] = str(resolve_path(config["output"], base))
    config["reference_dem"] = str(
        resolve_path(config["reference_dem"], base)
    )
    for view in config["views"]:
        view["image"] = str(resolve_path(view["image"], base))
        view["rpc"] = str(resolve_path(view["rpc"], base))
    for product in config["multispectral"]:
        product["image"] = str(resolve_path(product["image"], base))
        product["rpc"] = str(resolve_path(product["rpc"], base))
        product["metadata"] = str(resolve_path(product["metadata"], base))
    return config


def build_grid(config: dict[str, Any]) -> Grid:
    aoi = config["aoi"]
    crs = str(aoi["utm_crs"])
    size = int(aoi["grid_size"])
    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    center_e, center_n = to_utm.transform(
        float(aoi["center_lon"]), float(aoi["center_lat"])
    )
    half = float(aoi["half_size_m"])
    bounds = (
        center_e - half,
        center_n - half,
        center_e + half,
        center_n + half,
    )
    pixel = 2.0 * half / size
    x = bounds[0] + (np.arange(size) + 0.5) * pixel
    y = bounds[3] - (np.arange(size) + 0.5) * pixel
    easting, northing = np.meshgrid(x, y)
    to_lonlat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = to_lonlat.transform(easting, northing)
    return Grid(
        bounds=bounds,
        crs=crs,
        size=size,
        x=x,
        y=y,
        easting=easting,
        northing=northing,
        lon=np.asarray(lon, dtype=np.float64),
        lat=np.asarray(lat, dtype=np.float64),
    )


def read_dem_grid(path: Path, grid: Grid) -> tuple[np.ndarray, dict[str, Any]]:
    with rasterio.open(path) as source:
        if source.crs is None:
            raise ValueError(f"Reference DEM has no CRS: {path}")
        destination = np.full((grid.size, grid.size), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(source, 1),
            destination=destination,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=from_bounds(*grid.bounds, grid.size, grid.size),
            dst_crs=grid.crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        metadata = {
            "path": str(path),
            "sha256": sha256_file(path),
            "src_crs": source.crs.to_string(),
            "src_width": source.width,
            "src_height": source.height,
            "src_nodata": source.nodata,
        }
    valid = np.isfinite(destination)
    if valid.sum() < 0.9 * destination.size:
        raise ValueError("Reference DEM covers less than 90% of the observability grid")
    filled = destination.copy()
    if not valid.all():
        nearest = ndimage.distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        filled = filled[tuple(nearest)]
    metadata.update(
        {
            "valid_fraction": float(valid.mean()),
            "height_percentiles_m": np.percentile(
                destination[valid], [1, 5, 50, 95, 99]
            ).round(3).tolist(),
        }
    )
    return filled.astype(np.float32), metadata


def solar_position_utc(
    when: datetime,
    latitude_deg: float,
    longitude_deg: float,
) -> dict[str, float]:
    """NOAA fractional-year approximation in UTC."""
    if when.tzinfo is None:
        raise ValueError("Solar time must be timezone-aware")
    when = when.astimezone(timezone.utc)
    day_of_year = when.timetuple().tm_yday
    hour = when.hour + when.minute / 60.0 + when.second / 3600.0
    gamma = 2.0 * math.pi / 365.0 * (
        day_of_year - 1 + (hour - 12.0) / 24.0
    )
    equation_of_time = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    declination = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.00148 * math.sin(3.0 * gamma)
    )
    true_solar_minutes = (
        hour * 60.0 + equation_of_time + 4.0 * longitude_deg
    )
    hour_angle = math.radians(true_solar_minutes / 4.0 - 180.0)
    latitude = math.radians(latitude_deg)
    cosine_zenith = (
        math.sin(latitude) * math.sin(declination)
        + math.cos(latitude) * math.cos(declination) * math.cos(hour_angle)
    )
    cosine_zenith = float(np.clip(cosine_zenith, -1.0, 1.0))
    zenith = math.acos(cosine_zenith)
    denominator = max(math.cos(latitude) * math.sin(zenith), 1e-12)
    sin_azimuth = -math.cos(declination) * math.sin(hour_angle) / max(
        math.sin(zenith), 1e-12
    )
    cos_azimuth = (
        math.sin(declination) - math.sin(latitude) * cosine_zenith
    ) / denominator
    azimuth = math.degrees(math.atan2(sin_azimuth, cos_azimuth)) % 360.0
    return {
        "azimuth_deg": float(azimuth),
        "zenith_deg": float(math.degrees(zenith)),
        "elevation_deg": float(90.0 - math.degrees(zenith)),
        "equation_of_time_min": float(equation_of_time),
        "declination_deg": float(math.degrees(declination)),
    }


def terrain_illumination(
    dem: np.ndarray,
    pixel_size_m: float,
    solar: dict[str, float],
    settings: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dz_dx = np.gradient(dem, axis=1) / pixel_size_m
    dz_dnorth = -np.gradient(dem, axis=0) / pixel_size_m
    normal_e = -dz_dx
    normal_n = -dz_dnorth
    normal_u = np.ones_like(dem)
    norm = np.sqrt(normal_e**2 + normal_n**2 + normal_u**2)
    normal_e /= norm
    normal_n /= norm
    normal_u /= norm

    azimuth = math.radians(float(solar["azimuth_deg"]))
    elevation = math.radians(float(solar["elevation_deg"]))
    sun_e = math.sin(azimuth) * math.cos(elevation)
    sun_n = math.cos(azimuth) * math.cos(elevation)
    sun_u = math.sin(elevation)
    cosine_incidence = (
        normal_e * sun_e + normal_n * sun_n + normal_u * sun_u
    )
    minimum_cosine = float(settings["minimum_cosine_incidence"])
    facing_sun = cosine_incidence >= minimum_cosine

    max_distance = float(settings["max_distance_m"])
    step = float(settings["step_m"])
    tolerance = float(settings["height_tolerance_m"])
    row_step = -sun_n / pixel_size_m * step
    col_step = sun_e / pixel_size_m * step
    rows, cols = np.indices(dem.shape, dtype=np.float64)
    cast_shadow = np.zeros_like(dem, dtype=bool)
    for distance in np.arange(step, max_distance + step, step):
        sample_row = rows + row_step * (distance / step)
        sample_col = cols + col_step * (distance / step)
        inside = (
            (sample_row >= 0)
            & (sample_row <= dem.shape[0] - 1)
            & (sample_col >= 0)
            & (sample_col <= dem.shape[1] - 1)
        )
        if not inside.any():
            break
        sampled_height = ndimage.map_coordinates(
            dem,
            [sample_row, sample_col],
            order=1,
            mode="nearest",
            prefilter=False,
        )
        ray_height = dem + distance * math.tan(elevation) + tolerance
        cast_shadow |= inside & (sampled_height > ray_height)
    sunlit = facing_sun & ~cast_shadow
    return sunlit, cast_shadow, cosine_incidence.astype(np.float32)


def _window_for_projection(
    line: np.ndarray,
    sample: np.ndarray,
    height: int,
    width: int,
    margin: int = 12,
) -> tuple[int, int, int, int]:
    finite = np.isfinite(line) & np.isfinite(sample)
    if finite.sum() < 20:
        raise ValueError("Too few projected grid points for source-image crop")
    col0 = int(np.clip(np.floor(np.percentile(sample[finite], 0.2)) - margin, 0, width - 1))
    col1 = int(np.clip(np.ceil(np.percentile(sample[finite], 99.8)) + margin, 1, width))
    row0 = int(np.clip(np.floor(np.percentile(line[finite], 0.2)) - margin, 0, height - 1))
    row1 = int(np.clip(np.ceil(np.percentile(line[finite], 99.8)) + margin, 1, height))
    return row0, col0, max(row1 - row0, 1), max(col1 - col0, 1)


def _sample(array: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    result = np.full(rows.shape, np.nan, dtype=np.float32)
    inside = (
        np.isfinite(rows)
        & np.isfinite(cols)
        & (rows >= 0)
        & (rows <= array.shape[0] - 1)
        & (cols >= 0)
        & (cols <= array.shape[1] - 1)
    )
    if inside.any():
        result[inside] = ndimage.map_coordinates(
            array,
            [rows[inside], cols[inside]],
            order=1,
            mode="nearest",
            prefilter=False,
        )
    return result


def evaluate_pan_view(
    view: dict[str, Any],
    dem: np.ndarray,
    sunlit: np.ndarray,
    grid: Grid,
    quality: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    spec = core.ViewSpec(
        name=view["name"],
        image_path=Path(view["image"]),
        rpc_path=Path(view["rpc"]),
        rpc_format=view["rpc_format"],
        bands=1,
        epoch=view["epoch"],
    )
    model, model_meta = core.load_rpc_model(spec)
    line, sample = model.forward(grid.lon, grid.lat, dem)
    with rasterio.open(spec.image_path) as source:
        row0, col0, rows, cols = _window_for_projection(
            line, sample, source.height, source.width
        )
        image = source.read(1, window=Window(col0, row0, cols, rows)).astype(
            np.float32
        )
    local_line = line - row0
    local_col = sample - col0
    inside = (
        np.isfinite(local_line)
        & np.isfinite(local_col)
        & (local_line >= 0)
        & (local_line <= image.shape[0] - 1)
        & (local_col >= 0)
        & (local_col <= image.shape[1] - 1)
    )
    dn = _sample(image, local_line, local_col)
    min_dn = float(quality["min_dn"])
    max_dn = float(quality["max_dn"])
    valid_dn = np.isfinite(dn) & (dn >= min_dn) & (dn < max_dn)
    image_valid = np.isfinite(image) & (image >= min_dn) & (image < max_dn)
    valid_float = image_valid.astype(np.float32)
    window_size = int(quality["local_window_px"])
    fraction = ndimage.uniform_filter(
        valid_float, size=window_size, mode="nearest"
    )
    local_mean = ndimage.uniform_filter(
        image * valid_float, size=window_size, mode="nearest"
    ) / np.maximum(
        ndimage.uniform_filter(valid_float, size=window_size, mode="nearest"),
        1e-6,
    )
    local_mean_sq = ndimage.uniform_filter(
        image * image * valid_float, size=window_size, mode="nearest"
    ) / np.maximum(
        ndimage.uniform_filter(valid_float, size=window_size, mode="nearest"),
        1e-6,
    )
    local_std = np.sqrt(np.maximum(local_mean_sq - local_mean * local_mean, 0.0))
    mean_value = _sample(local_mean, local_line, local_col)
    std_value = _sample(local_std, local_line, local_col)
    fraction_value = _sample(fraction, local_line, local_col)
    valid = (
        inside
        & valid_dn
        & (mean_value >= min_dn)
        & (mean_value < max_dn)
        & (fraction_value >= float(quality["min_local_valid_fraction"]))
    )
    relative_texture = std_value / (
        mean_value + float(quality["texture_floor_dn"])
    )
    texture_good = valid & (
        relative_texture >= float(quality["texture_relative_std_min"])
    )
    usable = texture_good & sunlit
    maps = {
        "pan": dn,
        "valid": valid,
        "texture": texture_good,
        "usable": usable,
        "local_mean": mean_value,
        "local_std": std_value,
        "relative_texture": relative_texture,
    }
    report = {
        "name": view["name"],
        "epoch": view["epoch"],
        "image": file_record(spec.image_path),
        "rpc": model_meta,
        "crop_row_col_height_width": [row0, col0, rows, cols],
        "projection_inside_fraction": float(inside.mean()),
        "valid_fraction": float(valid.mean()),
        "texture_good_fraction": float(texture_good.mean()),
        "sunlit_fraction": float(sunlit.mean()),
        "usable_fraction": float(usable.mean()),
        "dn_percentiles": np.nanpercentile(
            dn[inside & np.isfinite(dn)], [1, 5, 50, 95, 99]
        ).round(3).tolist(),
        "relative_texture_percentiles": np.nanpercentile(
            relative_texture[valid], [5, 25, 50, 75, 95]
        ).round(5).tolist(),
    }
    return maps, report


def evaluate_multispectral(
    product: dict[str, Any],
    dem: np.ndarray,
    grid: Grid,
    quality: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    spec = core.ViewSpec(
        name=f"{product['epoch']}_MUX",
        image_path=Path(product["image"]),
        rpc_path=Path(product["rpc"]),
        rpc_format="gf7_rpb",
        bands=[1, 2, 3, 4],
        epoch=product["epoch"],
    )
    model, model_meta = core.load_rpc_model(spec)
    line, sample = model.forward(grid.lon, grid.lat, dem)
    with rasterio.open(spec.image_path) as source:
        row0, col0, rows, cols = _window_for_projection(
            line, sample, source.height, source.width
        )
        window = Window(col0, row0, cols, rows)
        bands = source.read(window=window).astype(np.float32)
    local_line = line - row0
    local_col = sample - col0
    sampled = np.stack(
        [_sample(bands[index], local_line, local_col) for index in range(4)]
    )
    valid = np.all(np.isfinite(sampled), axis=0)
    valid &= np.all(sampled >= float(quality["min_dn"]), axis=0)
    valid &= np.all(sampled < float(quality["max_dn"]), axis=0)
    blue, green, red, nir = sampled
    brightness = np.mean(np.stack([blue, green, red]), axis=0)
    denominator = green + nir
    snow_index = np.where(
        np.abs(denominator) > 1e-6,
        (green - nir) / denominator,
        np.nan,
    )
    bright_threshold = float(
        np.nanpercentile(
            brightness[valid],
            float(quality["snow_brightness_percentile"]),
        )
    )
    saturated = np.any(
        sampled >= float(quality["saturation_dn"]), axis=0
    )
    bright_snow_proxy = valid & (
        snow_index >= float(quality["snow_index_threshold"])
    ) & (brightness >= bright_threshold)
    exclusion = saturated | bright_snow_proxy
    report = {
        "epoch": product["epoch"],
        "image": file_record(spec.image_path),
        "rpc": model_meta,
        "metadata": file_record(Path(product["metadata"])),
        "band_order": product["band_order"],
        "crop_row_col_height_width": [row0, col0, rows, cols],
        "valid_fraction": float(valid.mean()),
        "saturation_fraction": float(saturated.mean()),
        "bright_snow_cloud_proxy_fraction": float(bright_snow_proxy.mean()),
        "exclusion_fraction": float(exclusion.mean()),
        "bright_threshold_dn": bright_threshold,
        "snow_index_percentiles": np.nanpercentile(
            snow_index[valid], [1, 5, 50, 95, 99]
        ).round(5).tolist(),
    }
    return exclusion, valid, report


def parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(
        timezone.utc
    )


def write_mask(
    path: Path,
    mask: np.ndarray,
    grid: Grid,
    dtype: str = "uint8",
    nodata: int | None = 0,
    binary: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if dtype == "uint8" and binary:
        data = mask.astype(np.uint8) * 255
    else:
        data = mask.astype(dtype)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=grid.size,
        width=grid.size,
        count=1,
        dtype=dtype,
        crs=grid.crs,
        transform=from_bounds(*grid.bounds, grid.size, grid.size),
        compress="deflate",
        nodata=nodata,
    ) as destination:
        destination.write(data, 1)


def write_float(
    path: Path,
    data: np.ndarray,
    grid: Grid,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=grid.size,
        width=grid.size,
        count=1,
        dtype="float32",
        crs=grid.crs,
        transform=from_bounds(*grid.bounds, grid.size, grid.size),
        compress="deflate",
        nodata=np.nan,
    ) as destination:
        destination.write(np.asarray(data, dtype=np.float32), 1)


def make_overview(
    path: Path,
    dem: np.ndarray,
    cosine: dict[str, np.ndarray],
    epoch_masks: dict[str, np.ndarray],
    common: np.ndarray,
    categorical: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    image = axes[0, 0].imshow(dem, cmap="terrain")
    axes[0, 0].set_title("Reference DEM (ellipsoid height)")
    fig.colorbar(image, ax=axes[0, 0], shrink=0.7)
    for axis, epoch in zip((axes[0, 1], axes[0, 2]), ("T1", "T2")):
        image = axis.imshow(cosine[epoch], cmap="gray", vmin=-0.2, vmax=1.0)
        axis.set_title(f"{epoch} direct terrain illumination cosine")
        fig.colorbar(image, ax=axis, shrink=0.7)
    axes[1, 0].imshow(epoch_masks["T1"], cmap="gray")
    axes[1, 0].set_title("T1 dual-view usable")
    axes[1, 1].imshow(epoch_masks["T2"], cmap="gray")
    axes[1, 1].set_title("T2 dual-view usable")
    axes[1, 2].imshow(common, cmap="gray")
    axes[1, 2].set_title("T1 and T2 common high observability")
    for axis in axes.flat:
        axis.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    Image.fromarray(
        np.tile((categorical[..., None] * 36).astype(np.uint8), (1, 1, 3))
    ).save(path.with_name("common_categorical.png"))


def output_inventory(root: Path, exclude: set[str]) -> list[dict[str, Any]]:
    records = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in exclude:
            continue
        records.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return records


def tree_hash(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(record["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(record["size_bytes"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(record["sha256"].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def run(config_path: Path, force: bool = False) -> dict[str, Any]:
    config = load_config(config_path)
    output_root = Path(config["output"])
    if output_root.exists() and any(output_root.iterdir()) and not force:
        raise FileExistsError(
            f"Output directory is not empty: {output_root}. Use a new version."
        )
    output_root.mkdir(parents=True, exist_ok=True)
    grid = build_grid(config)
    dem, dem_meta = read_dem_grid(Path(config["reference_dem"]), grid)
    shadow_settings = config["terrain_shadow"]
    sunlit: dict[str, np.ndarray] = {}
    cast_shadow: dict[str, np.ndarray] = {}
    cosine: dict[str, np.ndarray] = {}
    solar_report = {}
    for product in config["multispectral"]:
        epoch = str(product["epoch"])
        solar = solar_position_utc(
            parse_utc(product["utc_time"]),
            float(config["aoi"]["center_lat"]),
            float(config["aoi"]["center_lon"]),
        )
        if product.get("expected_solar_azimuth_deg") is not None:
            expected_az = float(product["expected_solar_azimuth_deg"])
            expected_zen = float(product["expected_solar_zenith_deg"])
            solar["metadata_azimuth_deg"] = expected_az
            solar["metadata_zenith_deg"] = expected_zen
            solar["azimuth_difference_deg"] = (
                (solar["azimuth_deg"] - expected_az + 180.0) % 360.0
            ) - 180.0
            solar["zenith_difference_deg"] = (
                solar["zenith_deg"] - expected_zen
            )
            if abs(solar["azimuth_difference_deg"]) > 1.0:
                raise ValueError(f"{epoch} solar azimuth validation failed")
            if abs(solar["zenith_difference_deg"]) > 1.0:
                raise ValueError(f"{epoch} solar zenith validation failed")
        solar_report[epoch] = solar
        sunlit_epoch, shadow_epoch, cosine_epoch = terrain_illumination(
            dem, grid.pixel_size, solar, shadow_settings
        )
        sunlit[epoch] = sunlit_epoch
        cast_shadow[epoch] = shadow_epoch
        cosine[epoch] = cosine_epoch

    spectral_masks: dict[str, dict[str, np.ndarray]] = {}
    multispectral_reports: dict[str, dict[str, Any]] = {}
    for product in config["multispectral"]:
        if len(product["band_order"]) != 4:
            raise ValueError("GF7 multispectral band_order must contain four bands")
        epoch = str(product["epoch"])
        exclusion, valid, product_report = evaluate_multispectral(
            product,
            dem,
            grid,
            config["multispectral_quality"],
        )
        spectral_masks[epoch] = {"exclusion": exclusion, "valid": valid}
        multispectral_reports[epoch] = product_report

    per_view_maps = {}
    per_view_reports = {}
    for view in config["views"]:
        maps, report = evaluate_pan_view(
            view,
            dem,
            sunlit[str(view["epoch"])],
            grid,
            config["pan_quality"],
        )
        epoch = str(view["epoch"])
        spectral_exclusion = spectral_masks[epoch]["exclusion"]
        maps["usable_without_spectral"] = maps["usable"]
        maps["usable"] = maps["usable"] & ~spectral_exclusion
        report["usable_after_spectral_fraction"] = float(maps["usable"].mean())
        per_view_maps[view["name"]] = maps
        per_view_reports[view["name"]] = report

    epoch_masks = {}
    for product in config["multispectral"]:
        epoch = str(product["epoch"])
        epoch_views = [
            view
            for view in config["views"]
            if str(view["epoch"]) == epoch
        ]
        epoch_masks[epoch] = np.logical_and.reduce(
            [per_view_maps[view["name"]]["usable"] for view in epoch_views]
        )

    epochs = list(epoch_masks)
    common = np.logical_and.reduce([epoch_masks[epoch] for epoch in epochs])
    border = np.zeros_like(common, dtype=bool)
    margin_px = int(
        math.ceil(
            float(config["aoi"]["border_margin_m"]) / grid.pixel_size
        )
    )
    border[margin_px:-margin_px, margin_px:-margin_px] = True
    common &= border

    all_view_valid = np.logical_and.reduce(
        [per_view_maps[view["name"]]["valid"] for view in config["views"]]
    )
    all_sunlit = np.logical_and.reduce([sunlit[epoch] for epoch in epochs])
    any_spectral_exclusion = np.logical_or.reduce(
        [spectral_masks[epoch]["exclusion"] for epoch in epochs]
    )
    all_dual_view_texture = np.logical_and.reduce(
        [epoch_masks[epoch] for epoch in epochs]
    )
    categorical = np.full((grid.size, grid.size), 6, dtype=np.uint8)
    categorical[~all_view_valid] = 1
    categorical[all_view_valid & ~all_sunlit] = 2
    categorical[
        all_view_valid & all_sunlit & any_spectral_exclusion
    ] = 3
    categorical[
        all_view_valid
        & all_sunlit
        & ~any_spectral_exclusion
        & ~all_dual_view_texture
    ] = 4
    categorical[common] = 5
    categorical[:margin_px, :] = 0
    categorical[-margin_px:, :] = 0
    categorical[:, :margin_px] = 0
    categorical[:, -margin_px:] = 0

    mask_root = output_root / "masks"
    raster_root = output_root / "rasters"
    for name, maps in per_view_maps.items():
        write_mask(mask_root / f"{name}_valid.tif", maps["valid"], grid)
        write_mask(mask_root / f"{name}_texture.tif", maps["texture"], grid)
        write_mask(mask_root / f"{name}_usable.tif", maps["usable"], grid)
        if config["outputs"].get("save_float_raster", True):
            write_float(raster_root / f"{name}_pan_dn.tif", maps["pan"], grid)
            write_float(
                raster_root / f"{name}_relative_texture.tif",
                maps["relative_texture"],
                grid,
            )
    for epoch in epochs:
        write_mask(mask_root / f"{epoch}_sunlit.tif", sunlit[epoch], grid)
        write_mask(
            mask_root / f"{epoch}_cast_shadow.tif",
            cast_shadow[epoch],
            grid,
        )
        write_mask(
            mask_root / f"{epoch}_spectral_exclusion.tif",
            spectral_masks[epoch]["exclusion"],
            grid,
        )
        write_mask(
            mask_root / f"{epoch}_dual_view_usable.tif",
            epoch_masks[epoch],
            grid,
        )
        if config["outputs"].get("save_float_raster", True):
            write_float(
                raster_root / f"{epoch}_direct_illumination_cosine.tif",
                cosine[epoch],
                grid,
            )
    write_mask(mask_root / "common_high_observability.tif", common, grid)
    write_mask(
        mask_root / "common_categorical.tif",
        categorical,
        grid,
        dtype="uint8",
        nodata=255,
        binary=False,
    )
    make_overview(
        output_root / "observability_overview.png",
        dem,
        cosine,
        epoch_masks,
        common,
        categorical,
    )

    report = {
        "schema": "gf7-observability-mask/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": file_record(config_path.resolve()),
        "aoi": {
            "bounds_utm": list(grid.bounds),
            "crs": grid.crs,
            "size": grid.size,
            "pixel_size_m": grid.pixel_size,
            "border_margin_m": float(config["aoi"]["border_margin_m"]),
        },
        "reference_dem": dem_meta,
        "reference_vertical_datum": config["reference_vertical_datum"],
        "solar": solar_report,
        "thresholds": {
            "pan_quality": config["pan_quality"],
            "multispectral_quality": config["multispectral_quality"],
            "terrain_shadow": config["terrain_shadow"],
        },
        "views": per_view_reports,
        "multispectral": multispectral_reports,
        "fractions": {
            "T1_sunlit": float(sunlit["T1"].mean()),
            "T2_sunlit": float(sunlit["T2"].mean()),
            "T1_cast_shadow": float(cast_shadow["T1"].mean()),
            "T2_cast_shadow": float(cast_shadow["T2"].mean()),
            "T1_dual_view_usable": float(epoch_masks["T1"].mean()),
            "T2_dual_view_usable": float(epoch_masks["T2"].mean()),
            "common_high_observability": float(common.mean()),
            "categorical": {
                str(code): float((categorical == code).mean())
                for code in range(7)
            },
        },
        "categorical_codes": {
            "0": "border_or_dem_invalid",
            "1": "missing_or_radiometric_invalid",
            "2": "terrain_shadow",
            "3": "saturation_or_bright_snow_cloud_proxy",
            "4": "low_texture_or_single_view_only",
            "5": "common_high_observability",
            "6": "other_not_usable",
        },
        "limitations": [
            "The B/G/R/NIR snow-cloud mask is a relative spectral proxy, not a calibrated cloud classifier.",
            "Terrain shadows use a coarse reference DEM and are approximate.",
            "The common mask indicates observability, not confirmed geomorphic stability.",
            "The texture threshold is fixed before model evaluation and must not be tuned on final validation cells.",
        ],
    }
    report_path = output_root / "observability_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    inventory = output_inventory(
        output_root,
        exclude={
            "observability_report.json",
            "observability_manifest.json",
        },
    )
    report_record = {
        "path": "observability_report.json",
        "size_bytes": report_path.stat().st_size,
        "sha256": sha256_file(report_path),
    }
    all_records = sorted(
        inventory + [report_record], key=lambda item: item["path"]
    )
    manifest = {
        "schema": "gf7-observability-manifest/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "report": report_record,
        "file_count": len(all_records),
        "total_bytes": sum(item["size_bytes"] for item in all_records),
        "tree_sha256": tree_hash(all_records),
        "files": all_records,
    }
    (output_root / "observability_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def verify_manifest(path: Path) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent
    failures = []
    for item in manifest["files"]:
        current = root / item["path"]
        if not current.exists():
            failures.append(f"missing: {item['path']}")
        elif current.stat().st_size != item["size_bytes"]:
            failures.append(f"size changed: {item['path']}")
        elif sha256_file(current) != item["sha256"]:
            failures.append(f"hash changed: {item['path']}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(
        json.dumps(
            {
                "status": "verified",
                "file_count": manifest["file_count"],
                "tree_sha256": manifest["tree_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a model-independent GF7 observability mask."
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
