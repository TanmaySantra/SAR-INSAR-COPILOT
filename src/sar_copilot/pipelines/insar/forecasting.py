"""Displacement forecasting, inverse-velocity time-to-failure, and hybrid PEW+AEW early warning."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.ops import unary_union


@dataclass(frozen=True)
class DisplacementForecast:
    """Multi-horizon displacement trajectory & time-to-failure diagnostics."""

    forecast_dates: list[str]
    predicted_mm: list[float]
    lower_95_mm: list[float]
    upper_95_mm: list[float]
    projected_velocity_mm_yr: float
    inverse_velocity_trend: float
    tangential_angle_deg: float
    time_to_threshold_days: float | None
    pew_alert_level: Literal["normal", "watch", "warning", "alarm"]


@dataclass(frozen=True)
class HybridEarlyWarningSummary:
    """Combined Point Early Warning (PEW) and Area Early Warning (AEW) assessment."""

    pew_triggered_points: int
    aew_cluster_count: int
    aew_affected_area_m2: float
    combined_alert_level: Literal["normal", "watch", "warning", "alarm"]
    point_forecasts: list[dict[str, Any]]


def _parse_dates_or_default(dates: list[str] | None, n_points: int) -> list[date]:
    if dates and len(dates) == n_points:
        return [date.fromisoformat(d[:10]) for d in dates]
    start = date(2024, 1, 1)
    return [start + timedelta(days=12 * idx) for idx in range(n_points)]


def forecast_displacement_series(
    displacement_mm: list[float],
    dates: list[str] | None = None,
    *,
    horizon_days: int = 90,
    step_days: int = 12,
    critical_displacement_mm: float = -50.0,
    rainfall_mm_recent: float = 0.0,
    reservoir_delta_m: float = 0.0,
) -> DisplacementForecast:
    """Forecast displacement trajectory using momentum-weighted regression and inverse-velocity."""
    arr = np.asarray(displacement_mm, dtype=float)
    n = len(arr)
    parsed_dates = _parse_dates_or_default(dates, n)
    if n < 3:
        last_val = float(arr[-1]) if n else 0.0
        steps = max(1, horizon_days // step_days)
        f_dates = [
            (parsed_dates[-1] + timedelta(days=step_days * (i + 1))).isoformat()
            for i in range(steps)
        ]
        return DisplacementForecast(
            forecast_dates=f_dates,
            predicted_mm=[round(last_val, 3)] * steps,
            lower_95_mm=[round(last_val - 2.0, 3)] * steps,
            upper_95_mm=[round(last_val + 2.0, 3)] * steps,
            projected_velocity_mm_yr=0.0,
            inverse_velocity_trend=0.0,
            tangential_angle_deg=0.0,
            time_to_threshold_days=None,
            pew_alert_level="normal",
        )

    t0 = parsed_dates[0]
    t_days = np.asarray([(d - t0).days for d in parsed_dates], dtype=float)
    t_years = t_days / 365.25

    # Exponentially weight recent acquisitions to capture accelerating creep.
    weights = np.exp(np.linspace(-1.5, 0.0, n))
    deg = 2 if n >= 6 else 1
    coeffs = np.polyfit(t_years, arr, deg=deg, w=weights)
    poly_fn = np.poly1d(coeffs)

    residuals = arr - poly_fn(t_years)
    sigma = float(np.std(residuals)) if n > deg + 1 else 1.0
    sigma = max(sigma, 0.75)

    # Instantaneous velocity & acceleration at latest epoch.
    t_last_yr = float(t_years[-1])
    if deg == 2:
        vel_last = float(2.0 * coeffs[0] * t_last_yr + coeffs[1])
        accel_last = float(2.0 * coeffs[0])
    else:
        vel_last = float(coeffs[0])
        accel_last = 0.0

    # Hydrometeorological covariate forcing (rainfall + reservoir drawdown intensify subsidence).
    hydro_forcing_mm_yr = -0.04 * max(0.0, rainfall_mm_recent) - 0.6 * abs(reservoir_delta_m)
    projected_vel = vel_last + hydro_forcing_mm_yr

    # Inverse velocity slope (Fukuzono method: negative 1/|v| slope indicates accelerating failure).
    dt_segments = np.maximum(np.diff(t_years), 1e-4)
    step_vels = np.diff(arr) / dt_segments
    inv_vels = 1.0 / np.maximum(np.abs(step_vels), 0.5)
    inv_slope = float(np.polyfit(t_years[1:], inv_vels, 1)[0]) if len(inv_vels) >= 2 else 0.0

    # Adaptive tangential angle (normalized displacement rate vs baseline rate).
    early_slope = float(np.polyfit(t_years[: max(3, n // 2)], arr[: max(3, n // 2)], 1)[0])
    baseline_rate = max(abs(early_slope), 2.0)
    tangential_angle = float(np.degrees(np.arctan(abs(projected_vel) / baseline_rate)))

    steps = max(1, horizon_days // step_days)
    f_dates: list[str] = []
    pred_vals: list[float] = []
    lower_vals: list[float] = []
    upper_vals: list[float] = []
    last_val = float(arr[-1])
    last_date = parsed_dates[-1]

    for step in range(1, steps + 1):
        dt_days = float(step * step_days)
        dt_yr = dt_days / 365.25
        # Damped quadratic projection prevents explosive extrapolation over long horizons.
        damping = 1.0 / (1.0 + 0.5 * dt_yr)
        delta_mm = projected_vel * dt_yr + 0.5 * accel_last * (dt_yr**2) * damping
        y_hat = last_val + delta_mm
        ci_half = 1.96 * sigma * np.sqrt(1.0 + dt_yr * 4.0)
        f_dates.append((last_date + timedelta(days=int(dt_days))).isoformat())
        pred_vals.append(round(float(y_hat), 3))
        lower_vals.append(round(float(y_hat - ci_half), 3))
        upper_vals.append(round(float(y_hat + ci_half), 3))

    time_to_threshold: float | None = None
    if last_val > critical_displacement_mm and projected_vel < -1e-3:
        remaining_mm = last_val - critical_displacement_mm
        time_to_threshold = round(float(remaining_mm / abs(projected_vel) * 365.25), 1)
    elif last_val <= critical_displacement_mm:
        time_to_threshold = 0.0

    if time_to_threshold is not None and time_to_threshold <= 45.0 or (
        tangential_angle >= 80.0 and projected_vel <= -15.0
    ):
        pew_level: Literal["normal", "watch", "warning", "alarm"] = "alarm"
    elif tangential_angle >= 72.0 or projected_vel <= -12.0:
        pew_level = "warning"
    elif tangential_angle >= 60.0 or projected_vel <= -7.0:
        pew_level = "watch"
    else:
        pew_level = "normal"

    return DisplacementForecast(
        forecast_dates=f_dates,
        predicted_mm=pred_vals,
        lower_95_mm=lower_vals,
        upper_95_mm=upper_vals,
        projected_velocity_mm_yr=round(projected_vel, 3),
        inverse_velocity_trend=round(inv_slope, 4),
        tangential_angle_deg=round(tangential_angle, 2),
        time_to_threshold_days=time_to_threshold,
        pew_alert_level=pew_level,
    )


def evaluate_hybrid_pew_aew(
    df: pd.DataFrame,
    *,
    horizon_days: int = 90,
    critical_displacement_mm: float = -50.0,
    rainfall_mm_recent: float = 0.0,
    reservoir_delta_m: float = 0.0,
    cluster_radius_deg: float = 0.002,
    top_k: int = 20,
) -> HybridEarlyWarningSummary:
    """Combine Point Early Warning (PEW) forecasts with Area Early Warning (AEW) clusters."""
    if df.empty:
        return HybridEarlyWarningSummary(0, 0, 0.0, "normal", [])

    alerts: list[dict[str, Any]] = []
    warn_geoms: list[Any] = []
    pew_count = 0
    alarm_count = 0

    for _, row in df.iterrows():
        raw_series = row.get("displacement_series_mm")
        if isinstance(raw_series, (list, tuple, np.ndarray)) and len(raw_series) > 0:
            series = [float(v) for v in raw_series]
        else:
            vel = float(row.get("velocity_mm_yr", 0.0))
            series = [round(vel * (k * 12.0 / 365.25), 3) for k in range(8)]
        raw_dates = row.get("dates")
        dates_val = (
            [str(d) for d in raw_dates]
            if isinstance(raw_dates, (list, tuple, np.ndarray))
            else None
        )
        fc = forecast_displacement_series(
            series,
            dates_val,
            horizon_days=horizon_days,
            critical_displacement_mm=critical_displacement_mm,
            rainfall_mm_recent=rainfall_mm_recent,
            reservoir_delta_m=reservoir_delta_m,
        )
        if fc.pew_alert_level in ("warning", "alarm"):
            pew_count += 1
            warn_geoms.append(
                Point(float(row["lon"]), float(row["lat"])).buffer(cluster_radius_deg)
            )
        if fc.pew_alert_level == "alarm":
            alarm_count += 1

        alerts.append(
            {
                "point_id": str(row.get("point_id", "")),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "projected_velocity_mm_yr": fc.projected_velocity_mm_yr,
                "tangential_angle_deg": fc.tangential_angle_deg,
                "inverse_velocity_trend": fc.inverse_velocity_trend,
                "time_to_threshold_days": fc.time_to_threshold_days,
                "pew_alert_level": fc.pew_alert_level,
                "forecast_dates": fc.forecast_dates,
                "predicted_mm": fc.predicted_mm,
                "lower_95_mm": fc.lower_95_mm,
                "upper_95_mm": fc.upper_95_mm,
            }
        )

    aew_clusters = 0
    aew_area_m2 = 0.0
    if warn_geoms:
        merged = unary_union(warn_geoms)
        geoms = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
        aew_clusters = len(geoms)
        # Approximate deg^2 -> m^2 conversion near mid-latitudes for area triage.
        mean_lat = float(df["lat"].mean())
        m_per_deg_lat = 111_132.0
        m_per_deg_lon = 111_320.0 * max(0.1, float(np.cos(np.radians(mean_lat))))
        aew_area_m2 = round(float(merged.area) * m_per_deg_lat * m_per_deg_lon, 1)

    if alarm_count >= 2 or (pew_count >= 3 and aew_area_m2 >= 50_000.0):
        combined: Literal["normal", "watch", "warning", "alarm"] = "alarm"
    elif pew_count >= 2 or alarm_count >= 1:
        combined = "warning"
    elif pew_count == 1 or any(a["pew_alert_level"] == "watch" for a in alerts):
        combined = "watch"
    else:
        combined = "normal"

    alerts.sort(key=lambda item: item["projected_velocity_mm_yr"])
    return HybridEarlyWarningSummary(
        pew_triggered_points=pew_count,
        aew_cluster_count=aew_clusters,
        aew_affected_area_m2=aew_area_m2,
        combined_alert_level=combined,
        point_forecasts=alerts[:top_k],
    )
