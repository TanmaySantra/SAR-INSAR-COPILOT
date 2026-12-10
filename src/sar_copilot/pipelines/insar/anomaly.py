"""Changepoint and acceleration detection on InSAR displacement time-series."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd
import ruptures as rpt

SeverityLevel = Literal["low", "medium", "critical"]


@dataclass(frozen=True)
class DeformationMetrics:
    """Summary kinematics and anomaly classification for a single InSAR scatterer."""

    velocity_mm_yr: float
    recent_velocity_mm_yr: float
    velocity_delta_mm_yr: float
    acceleration_mm_yr2: float
    changepoint_indices: list[int]
    changepoint_dates: list[str]
    severity: SeverityLevel


def detect_velocity_changepoints(
    displacement_mm: list[float],
    penalty: float = 3.0,
) -> list[int]:
    """Detect indices where ground deformation velocity shifts abruptly."""
    if len(displacement_mm) < 6:
        return []
    signal = np.asarray(displacement_mm, dtype=float)
    algo = rpt.Pelt(model="rbf").fit(signal)
    breakpoints = algo.predict(pen=penalty)
    # ruptures includes len(signal) as the final index; strip terminal boundary.
    return [int(idx) for idx in breakpoints if idx < len(signal)]


def _dates_to_years(dates: list[str] | None, n_points: int) -> np.ndarray:
    """Convert ISO date strings to elapsed years from t0 (or 12-day Sentinel-1 steps)."""
    if dates and len(dates) == n_points:
        parsed = [date.fromisoformat(d[:10]) for d in dates]
        t0 = parsed[0]
        return np.asarray([(d - t0).days / 365.25 for d in parsed], dtype=float)
    return np.arange(n_points, dtype=float) * (12.0 / 365.25)


def _linear_slope(t_years: np.ndarray, values: np.ndarray) -> float:
    """Compute linear velocity (mm/yr) via ordinary least squares."""
    if len(t_years) < 2 or float(np.ptp(t_years)) < 1e-6:
        return 0.0
    slope, _ = np.polyfit(t_years, values, 1)
    return float(slope)


def analyze_deformation_series(
    displacement_mm: list[float],
    dates: list[str] | None = None,
    *,
    coherence: float = 1.0,
    penalty: float = 3.0,
    alert_velocity_mm_yr: float = -10.0,
    min_coherence: float = 0.45,
) -> DeformationMetrics:
    """Compute velocity, recent-window delta, acceleration, changepoints, and severity."""
    arr = np.asarray(displacement_mm, dtype=float)
    n = len(arr)
    if n < 2:
        return DeformationMetrics(
            velocity_mm_yr=0.0,
            recent_velocity_mm_yr=0.0,
            velocity_delta_mm_yr=0.0,
            acceleration_mm_yr2=0.0,
            changepoint_indices=[],
            changepoint_dates=[],
            severity="low",
        )

    t_years = _dates_to_years(dates, n)
    overall_vel = _linear_slope(t_years, arr)

    changepoints = detect_velocity_changepoints(list(arr), penalty=penalty)
    if changepoints and (n - changepoints[-1]) >= 3:
        recent_start = changepoints[-1]
    else:
        recent_start = max(0, n - max(3, n // 3))

    recent_vel = _linear_slope(t_years[recent_start:], arr[recent_start:])
    vel_delta = recent_vel - overall_vel

    if n >= 5 and float(np.ptp(t_years)) > 1e-6:
        quad_a, _, _ = np.polyfit(t_years, arr, 2)
        acceleration = float(2.0 * quad_a)
    else:
        acceleration = 0.0

    cp_dates = (
        [dates[idx] for idx in changepoints if 0 <= idx < len(dates)]
        if dates
        else []
    )

    severity: SeverityLevel = "low"
    if coherence >= min_coherence:
        critical_threshold = alert_velocity_mm_yr * 1.5
        if (
            overall_vel <= critical_threshold
            or recent_vel <= critical_threshold
            or (len(changepoints) >= 1 and vel_delta <= -5.0 and recent_vel <= alert_velocity_mm_yr)
        ):
            severity = "critical"
        elif (
            overall_vel <= alert_velocity_mm_yr
            or recent_vel <= alert_velocity_mm_yr
            or (len(changepoints) >= 1 and vel_delta <= -3.0)
            or acceleration <= -5.0
        ):
            severity = "medium"

    return DeformationMetrics(
        velocity_mm_yr=round(overall_vel, 3),
        recent_velocity_mm_yr=round(recent_vel, 3),
        velocity_delta_mm_yr=round(vel_delta, 3),
        acceleration_mm_yr2=round(acceleration, 3),
        changepoint_indices=changepoints,
        changepoint_dates=cp_dates,
        severity=severity,
    )


def score_insar_dataframe(
    df: pd.DataFrame,
    *,
    alert_velocity_mm_yr: float = -10.0,
    min_coherence: float = 0.45,
    penalty: float = 3.0,
) -> pd.DataFrame:
    """Enrich an InSAR scatterer DataFrame with changepoint, acceleration, and severity scores."""
    enriched = df.copy()
    records: list[dict[str, Any]] = []

    for _, row in enriched.iterrows():
        series = list(row["displacement_series_mm"])
        raw_dates = row.get("dates")
        dates_list = list(raw_dates) if raw_dates is not None else None
        metrics = analyze_deformation_series(
            series,
            dates_list,
            coherence=float(row.get("coherence", 1.0)),
            penalty=penalty,
            alert_velocity_mm_yr=alert_velocity_mm_yr,
            min_coherence=min_coherence,
        )
        records.append(
            {
                "velocity_mm_yr": metrics.velocity_mm_yr,
                "recent_velocity_mm_yr": metrics.recent_velocity_mm_yr,
                "velocity_delta_mm_yr": metrics.velocity_delta_mm_yr,
                "acceleration_mm_yr2": metrics.acceleration_mm_yr2,
                "changepoints": metrics.changepoint_indices,
                "changepoint_dates": metrics.changepoint_dates,
                "severity": metrics.severity,
            }
        )

    scores_df = pd.DataFrame(records, index=enriched.index)
    for col in scores_df.columns:
        enriched[col] = scores_df[col]
    return enriched
