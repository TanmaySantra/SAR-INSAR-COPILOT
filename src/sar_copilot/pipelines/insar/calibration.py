"""GNSS / Corner Reflector (CR) datum calibration and orbital ramp removal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GNSSAnchorPoint:
    """Known GNSS or artificial Corner Reflector (CR) calibration reference."""

    station_id: str
    lat: float
    lon: float
    known_velocity_mm_yr: float


@dataclass(frozen=True)
class CalibrationSummary:
    """Orbital planar ramp diagnostics before and after GNSS datum tie."""

    rmse_before_mm_yr: float
    rmse_after_mm_yr: float
    offset_mm_yr: float
    lat_slope_mm_yr_per_deg: float
    lon_slope_mm_yr_per_deg: float
    point_count: int


def calibrate_insar_with_gnss(
    df: pd.DataFrame,
    anchors: list[GNSSAnchorPoint],
    *,
    max_match_deg: float = 0.02,
) -> tuple[pd.DataFrame, CalibrationSummary]:
    """Tie relative InSAR velocities to surveyed GNSS/CR datum via planar ramp removal."""
    if df.empty or not anchors:
        return df.copy(), CalibrationSummary(0.0, 0.0, 0.0, 0.0, 0.0, 0)

    lats = df["lat"].to_numpy(dtype=float)
    lons = df["lon"].to_numpy(dtype=float)
    vels = df["velocity_mm_yr"].to_numpy(dtype=float)

    residuals: list[float] = []
    anchor_lats: list[float] = []
    anchor_lons: list[float] = []

    for anchor in anchors:
        dists = np.hypot(lats - anchor.lat, lons - anchor.lon)
        nearest = int(np.argmin(dists))
        if float(dists[nearest]) > max_match_deg:
            continue
        # Ramp = measured InSAR - surveyed GNSS velocity
        residuals.append(float(vels[nearest]) - float(anchor.known_velocity_mm_yr))
        anchor_lats.append(anchor.lat)
        anchor_lons.append(anchor.lon)

    if not residuals:
        return df.copy(), CalibrationSummary(0.0, 0.0, 0.0, 0.0, 0.0, len(df))

    res_arr = np.asarray(residuals, dtype=float)
    rmse_before = float(np.sqrt(np.mean(res_arr**2)))

    lat0 = float(np.mean(lats))
    lon0 = float(np.mean(lons))

    if len(res_arr) >= 3:
        design = np.column_stack(
            [
                np.ones(len(res_arr)),
                np.asarray(anchor_lats) - lat0,
                np.asarray(anchor_lons) - lon0,
            ]
        )
        beta, _, _, _ = np.linalg.lstsq(design, res_arr, rcond=None)
        c0, c_lat, c_lon = (float(beta[0]), float(beta[1]), float(beta[2]))
        anchor_pred = design @ beta
    else:
        c0, c_lat, c_lon = (float(np.mean(res_arr)), 0.0, 0.0)
        anchor_pred = np.full_like(res_arr, c0)

    rmse_after = float(np.sqrt(np.mean((res_arr - anchor_pred) ** 2)))
    ramp_all = c0 + c_lat * (lats - lat0) + c_lon * (lons - lon0)

    out = df.copy()
    out["uncalibrated_velocity_mm_yr"] = np.round(vels, 3)
    out["velocity_mm_yr"] = np.round(vels - ramp_all, 3)
    out["gnss_datum_calibrated"] = True

    return out, CalibrationSummary(
        rmse_before_mm_yr=round(rmse_before, 3),
        rmse_after_mm_yr=round(rmse_after, 3),
        offset_mm_yr=round(c0, 3),
        lat_slope_mm_yr_per_deg=round(c_lat, 3),
        lon_slope_mm_yr_per_deg=round(c_lon, 3),
        point_count=len(out),
    )


def summarize_calibrated_points(df: pd.DataFrame, top_k: int = 20) -> list[dict[str, Any]]:
    """Return top calibrated scatterer records."""
    sorted_df = df.sort_values("velocity_mm_yr", ascending=True).head(top_k)
    return [
        {
            "point_id": str(row.get("point_id", "")),
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "uncalibrated_velocity_mm_yr": float(
                row.get("uncalibrated_velocity_mm_yr", row["velocity_mm_yr"])
            ),
            "calibrated_velocity_mm_yr": float(row["velocity_mm_yr"]),
        }
        for _, row in sorted_df.iterrows()
    ]
