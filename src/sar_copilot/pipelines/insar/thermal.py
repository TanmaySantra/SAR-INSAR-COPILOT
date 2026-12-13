"""Thermal dilation vs. irreversible structural settlement separation for InSAR series."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ThermalSeparationResult:
    """Decomposed kinematics separating cyclic thermal motion from linear settlement."""

    structural_velocity_mm_yr: float
    thermal_sensitivity_mm_per_c: float
    thermal_amplitude_mm: float
    residual_series_mm: list[float]
    thermal_component_mm: list[float]
    r2_fit: float


def _synthetic_seasonal_temp(
    dates: list[str] | None,
    n: int,
    mean_c: float = 20.0,
    amp_c: float = 11.0,
) -> np.ndarray:
    """Generate realistic mid-latitude sinusoidal temperature curve when meteo logs are absent."""
    if dates and len(dates) == n:
        parsed = [date.fromisoformat(d[:10]) for d in dates]
        doy = np.asarray([p.timetuple().tm_yday for p in parsed], dtype=float)
    else:
        start = date(2025, 1, 1)
        doy = np.asarray(
            [(start + timedelta(days=12 * k)).timetuple().tm_yday for k in range(n)],
            dtype=float,
        )
    # Peak summer near day 195 (~mid-July in Northern Hemisphere)
    return mean_c - amp_c * np.cos(2.0 * np.pi * (doy - 15.0) / 365.25)


def separate_thermal_expansion(
    displacement_mm: list[float],
    dates: list[str] | None = None,
    *,
    temperatures_c: list[float] | None = None,
) -> ThermalSeparationResult:
    """Regress displacement d(t) = b0 + v_struct * t + k_thermal * dT to isolate settlement."""
    arr = np.asarray(displacement_mm, dtype=float)
    n = len(arr)
    if n < 4:
        return ThermalSeparationResult(
            structural_velocity_mm_yr=0.0,
            thermal_sensitivity_mm_per_c=0.0,
            thermal_amplitude_mm=0.0,
            residual_series_mm=[round(float(v), 3) for v in arr],
            thermal_component_mm=[0.0] * n,
            r2_fit=0.0,
        )

    if dates and len(dates) == n:
        parsed = [date.fromisoformat(d[:10]) for d in dates]
        t0 = parsed[0]
        t_years = np.asarray([(d - t0).days / 365.25 for d in parsed], dtype=float)
    else:
        t_years = np.arange(n, dtype=float) * (12.0 / 365.25)

    temps = (
        np.asarray(temperatures_c, dtype=float)
        if temperatures_c and len(temperatures_c) == n
        else _synthetic_seasonal_temp(dates, n)
    )
    delta_t = temps - float(np.mean(temps))

    design = np.column_stack([np.ones(n), t_years, delta_t])
    beta, _, _, _ = np.linalg.lstsq(design, arr, rcond=None)
    _, v_struct, k_thermal = (float(beta[0]), float(beta[1]), float(beta[2]))

    thermal_comp = k_thermal * delta_t
    residual_structural = arr - thermal_comp
    predicted = design @ beta
    ss_res = float(np.sum((arr - predicted) ** 2))
    ss_tot = float(np.sum((arr - np.mean(arr)) ** 2))
    r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-8 else 1.0
    amp = float(np.max(thermal_comp) - np.min(thermal_comp)) * 0.5

    return ThermalSeparationResult(
        structural_velocity_mm_yr=round(v_struct, 3),
        thermal_sensitivity_mm_per_c=round(k_thermal, 4),
        thermal_amplitude_mm=round(amp, 3),
        residual_series_mm=[round(float(v), 3) for v in residual_structural],
        thermal_component_mm=[round(float(v), 3) for v in thermal_comp],
        r2_fit=round(r2, 4),
    )


def separate_thermal_dataframe(
    df: pd.DataFrame,
    *,
    temperatures_c: list[float] | None = None,
    top_k: int = 25,
) -> list[dict[str, Any]]:
    """Run thermal/structural velocity separation across an AOI InSAR scatterer DataFrame."""
    if df.empty:
        return []

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        raw_series = row.get("displacement_series_mm")
        if isinstance(raw_series, (list, tuple, np.ndarray)) and len(raw_series) >= 4:
            series = [float(v) for v in raw_series]
        else:
            vel = float(row.get("velocity_mm_yr", 0.0))
            series = [round(vel * (k * 12.0 / 365.25), 3) for k in range(10)]
        raw_dates = row.get("dates")
        dates = (
            [str(d) for d in raw_dates]
            if isinstance(raw_dates, (list, tuple, np.ndarray))
            else None
        )
        res = separate_thermal_expansion(series, dates=dates, temperatures_c=temperatures_c)
        rows.append(
            {
                "point_id": str(row.get("point_id", "")),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "raw_velocity_mm_yr": round(float(row.get("velocity_mm_yr", 0.0)), 3),
                "structural_velocity_mm_yr": res.structural_velocity_mm_yr,
                "thermal_sensitivity_mm_per_c": res.thermal_sensitivity_mm_per_c,
                "thermal_amplitude_mm": res.thermal_amplitude_mm,
                "r2_fit": res.r2_fit,
                "residual_series_mm": res.residual_series_mm,
            }
        )
    rows.sort(key=lambda item: item["structural_velocity_mm_yr"])
    return rows[:top_k]
