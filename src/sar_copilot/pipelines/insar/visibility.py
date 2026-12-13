"""DEM-based SAR Layover, Shadow, Foreshortening & R-Index visibility planner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rasterio.transform import from_bounds

from sar_copilot.utils.cog import build_titiler_urls, write_cog
from sar_copilot.utils.geo import validate_bbox


@dataclass(frozen=True)
class OrbitVisibilityStats:
    """Geometric visibility breakdown for a single SAR orbit pass."""

    orbit_direction: Literal["ASCENDING", "DESCENDING"]
    mean_r_index: float
    clear_pct: float
    foreshortening_pct: float
    layover_pct: float
    shadow_pct: float


def compute_orbit_visibility_map(
    dem_grid: np.ndarray,
    *,
    pixel_size_x_m: float = 30.0,
    pixel_size_y_m: float = 30.0,
    incidence_deg: float = 39.0,
    heading_deg: float = -168.0,
) -> tuple[np.ndarray, np.ndarray, OrbitVisibilityStats]:
    """Compute SAR R-index visibility and discrete mask (0=Clear, 1=Foreshorten, 2=Lay, 3=Shad).

    Uses terrain slope/aspect relative to right-looking radar look azimuth (heading + 90 deg).
    """
    dem = np.nan_to_num(np.asarray(dem_grid, dtype=np.float32), nan=0.0)
    dx = max(float(pixel_size_x_m), 1.0)
    dy = max(float(pixel_size_y_m), 1.0)
    grad_y, grad_x = np.gradient(dem, dy, dx)

    # Geographic terrain aspect (clockwise from North) and slope angle.
    slope_rad = np.arctan(np.hypot(grad_x, grad_y))
    # grad_y points South when row increases downward; North slope derivative is -grad_y.
    aspect_rad = np.arctan2(grad_x, -grad_y)

    # Right-looking SAR look vector azimuth (deg clockwise from North).
    look_az_rad = np.radians(heading_deg + 90.0)
    theta_rad = np.radians(incidence_deg)

    # Terrain slope projected along radar look direction.
    alpha_proj = np.arctan(np.tan(slope_rad) * np.cos(aspect_rad - look_az_rad))

    # Normalized R-index (higher positive magnitudes indicate clearer local range resolution).
    # Negative values facing radar steeply indicate layover; steep away slopes shadow.
    r_index = -np.sin(theta_rad - alpha_proj)

    # Classify geometry regimes (0=clear, 1=foreshortening, 2=layover, 3=shadow).
    mask = np.zeros(dem.shape, dtype=np.uint8)
    layover = alpha_proj >= theta_rad
    shadow = (-alpha_proj) >= (np.pi / 2.0 - theta_rad)
    foreshorten = (~layover) & (~shadow) & (alpha_proj > np.radians(10.0))

    mask[foreshorten] = 1
    mask[layover] = 2
    mask[shadow] = 3

    total = max(1, int(mask.size))
    orbit_dir: Literal["ASCENDING", "DESCENDING"] = (
        "ASCENDING" if abs(heading_deg) < 90.0 else "DESCENDING"
    )
    stats = OrbitVisibilityStats(
        orbit_direction=orbit_dir,
        mean_r_index=round(float(np.mean(np.abs(r_index))), 4),
        clear_pct=round(float(np.sum(mask == 0)) / total * 100.0, 2),
        foreshortening_pct=round(float(np.sum(mask == 1)) / total * 100.0, 2),
        layover_pct=round(float(np.sum(mask == 2)) / total * 100.0, 2),
        shadow_pct=round(float(np.sum(mask == 3)) / total * 100.0, 2),
    )
    return np.clip(np.abs(r_index), 0.0, 1.0).astype(np.float32), mask, stats


def plan_orbit_visibility_for_bbox(
    bbox: tuple[float, float, float, float],
    *,
    output_cog_path: Path,
    dem_grid: np.ndarray | None = None,
    incidence_deg: float = 39.0,
    asc_heading_deg: float = -12.0,
    desc_heading_deg: float = -168.0,
    titiler_url: str = "http://localhost:8080",
    cog_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare Ascending vs Descending visibility over a BBox and emit a 2-band COG mask."""
    min_lon, min_lat, max_lon, max_lat = validate_bbox(bbox)
    if dem_grid is None:
        # Construct realistic synthetic valley/ridge terrain matching DEM proxy when offline.
        yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
        dem = 600.0 + 480.0 * np.sin(xx / 10.0) + 180.0 * np.cos(yy / 14.0)
    else:
        dem = np.asarray(dem_grid, dtype=np.float32)

    h, w = dem.shape
    lat_scale = float(np.cos(np.radians((min_lat + max_lat) / 2.0)))
    px_x_m = max(10.0, (max_lon - min_lon) * 111_320.0 * lat_scale / w)
    px_y_m = max(10.0, (max_lat - min_lat) * 110_540.0 / h)

    r_asc, m_asc, stats_asc = compute_orbit_visibility_map(
        dem,
        pixel_size_x_m=px_x_m,
        pixel_size_y_m=px_y_m,
        incidence_deg=incidence_deg,
        heading_deg=asc_heading_deg,
    )
    r_desc, m_desc, stats_desc = compute_orbit_visibility_map(
        dem,
        pixel_size_x_m=px_x_m,
        pixel_size_y_m=px_y_m,
        incidence_deg=incidence_deg,
        heading_deg=desc_heading_deg,
    )

    score_asc = (
        stats_asc.clear_pct
        + 0.35 * stats_asc.foreshortening_pct
        - stats_asc.layover_pct
        - stats_asc.shadow_pct
    )
    score_desc = (
        stats_desc.clear_pct
        + 0.35 * stats_desc.foreshortening_pct
        - stats_desc.layover_pct
        - stats_desc.shadow_pct
    )
    recommended: Literal["ASCENDING", "DESCENDING"] = (
        "ASCENDING" if score_asc >= score_desc else "DESCENDING"
    )
    best_r = r_asc if recommended == "ASCENDING" else r_desc
    best_mask = m_asc if recommended == "ASCENDING" else m_desc

    transform = from_bounds(min_lon, min_lat, max_lon, max_lat, w, h)
    stacked = np.stack([best_r.astype(np.float32), best_mask.astype(np.float32)], axis=0)
    cog_path, valid_cog = write_cog(
        stacked,
        crs="EPSG:4326",
        transform=transform,
        output_path=output_cog_path,
        nodata=-9999.0,
        descriptions=("visibility_r_index", "geometry_class_mask"),
        overview_resampling="nearest",
    )
    titiler_urls = build_titiler_urls(cog_path, titiler_url=titiler_url, cog_dir=cog_dir)
    return {
        "recommended_orbit": recommended,
        "ascending": stats_asc.__dict__,
        "descending": stats_desc.__dict__,
        "output_cog": str(cog_path),
        "valid_cog": valid_cog,
        "bounds": [min_lon, min_lat, max_lon, max_lat],
        **titiler_urls,
    }
