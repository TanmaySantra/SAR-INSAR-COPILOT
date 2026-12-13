"""Ascending + Descending SAR LOS 2D deformation decomposition (Vertical & East-West)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LOSGeometry:
    """Radar Line-of-Sight viewing geometry angles in degrees."""

    incidence_deg: float
    heading_deg: float


DEFAULT_ASC_GEOMETRY = LOSGeometry(incidence_deg=39.0, heading_deg=-12.0)
DEFAULT_DESC_GEOMETRY = LOSGeometry(incidence_deg=39.0, heading_deg=-168.0)


def _los_unit_coefficients(geom: LOSGeometry) -> tuple[float, float]:
    """Return (East-West, Vertical) sensitivity coefficients for Line-of-Sight projection.

    Uses standard right-looking SAR convention:
    d_LOS = -sin(theta)*cos(alpha) * d_EW + cos(theta) * d_Up
    """
    theta = np.radians(geom.incidence_deg)
    alpha = np.radians(geom.heading_deg)
    c_ew = -float(np.sin(theta) * np.cos(alpha))
    c_up = float(np.cos(theta))
    return c_ew, c_up


def solve_2d_los_decomposition(
    d_los_asc: float,
    d_los_desc: float,
    *,
    asc_geometry: LOSGeometry = DEFAULT_ASC_GEOMETRY,
    desc_geometry: LOSGeometry = DEFAULT_DESC_GEOMETRY,
) -> tuple[float, float, float]:
    """Invert paired asc/desc LOS velocities into (vertical_mm_yr, east_west_mm_yr, cond)."""
    a_ew, a_up = _los_unit_coefficients(asc_geometry)
    d_ew, d_up = _los_unit_coefficients(desc_geometry)

    design = np.array([[a_ew, a_up], [d_ew, d_up]], dtype=float)
    cond = float(np.linalg.cond(design))
    if cond > 1e6:
        raise ValueError(
            f"Ill-conditioned ascending/descending viewing geometry (cond={cond:.2f})."
        )

    vec = np.array([float(d_los_asc), float(d_los_desc)], dtype=float)
    east_west, vertical = np.linalg.solve(design, vec)
    return round(float(vertical), 3), round(float(east_west), 3), round(cond, 3)


def decompose_asc_desc_dataframes(
    asc_df: pd.DataFrame,
    desc_df: pd.DataFrame,
    *,
    max_distance_deg: float = 0.0025,
    asc_geometry: LOSGeometry = DEFAULT_ASC_GEOMETRY,
    desc_geometry: LOSGeometry = DEFAULT_DESC_GEOMETRY,
) -> list[dict[str, Any]]:
    """Spatially match ascending and descending InSAR scatterers and solve 2D motion vectors."""
    if asc_df.empty or desc_df.empty:
        return []

    desc_coords = desc_df[["lat", "lon"]].to_numpy(dtype=float)
    results: list[dict[str, Any]] = []

    for _, asc_row in asc_df.iterrows():
        alat = float(asc_row["lat"])
        alon = float(asc_row["lon"])
        dists = np.hypot(desc_coords[:, 0] - alat, desc_coords[:, 1] - alon)
        best_idx = int(np.argmin(dists))
        best_dist = float(dists[best_idx])
        if best_dist > max_distance_deg:
            continue

        desc_row = desc_df.iloc[best_idx]
        vert, ew, cond = solve_2d_los_decomposition(
            float(asc_row["velocity_mm_yr"]),
            float(desc_row["velocity_mm_yr"]),
            asc_geometry=asc_geometry,
            desc_geometry=desc_geometry,
        )
        results.append(
            {
                "asc_point_id": str(asc_row.get("point_id", "")),
                "desc_point_id": str(desc_row.get("point_id", "")),
                "lat": round((alat + float(desc_row["lat"])) / 2.0, 6),
                "lon": round((alon + float(desc_row["lon"])) / 2.0, 6),
                "asc_los_velocity_mm_yr": round(float(asc_row["velocity_mm_yr"]), 3),
                "desc_los_velocity_mm_yr": round(float(desc_row["velocity_mm_yr"]), 3),
                "vertical_mm_yr": vert,
                "east_west_mm_yr": ew,
                "dominant_mode": "vertical" if abs(vert) >= abs(ew) else "horizontal_ew",
                "geometry_condition_number": cond,
                "pair_distance_deg": round(best_dist, 6),
            }
        )

    results.sort(key=lambda item: item["vertical_mm_yr"])
    return results
