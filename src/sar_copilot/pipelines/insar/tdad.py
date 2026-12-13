"""Topography-Dependent Atmospheric Delay (TDAD) correction for InSAR interferograms and stacks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TDADCorrectionSummary:
    """Diagnostics summarizing phase/displacement variance reduction after TDAD removal."""

    stddev_before_mm: float
    stddev_after_mm: float
    reduction_pct: float
    coefficients: list[float]


def _design_matrix(
    elevation_m: np.ndarray,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
) -> np.ndarray:
    """Build normalized polynomial + spatial basis matrix for elevation-phase regression."""
    elev_mean = float(np.mean(elevation_m))
    elev_std = float(np.std(elevation_m)) or 1.0
    z = (elevation_m - elev_mean) / elev_std

    cols = [np.ones_like(z), z, z**2]
    if lat is not None and lon is not None:
        lat_norm = (lat - float(np.mean(lat))) / (float(np.std(lat)) or 1.0)
        lon_norm = (lon - float(np.mean(lon))) / (float(np.std(lon)) or 1.0)
        cols.extend([lat_norm, lon_norm, z * lat_norm, z * lon_norm])
    return np.column_stack(cols)


def fit_and_remove_tdad(
    displacement_values: np.ndarray,
    elevation_m: np.ndarray,
    *,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    ridge_alpha: float = 1e-2,
) -> tuple[np.ndarray, TDADCorrectionSummary]:
    """Fit weighted Ridge elevation-delay surface and subtract topography-correlated bias."""
    values = np.asarray(displacement_values, dtype=float)
    elev = np.asarray(elevation_m, dtype=float)
    if len(values) < 4 or float(np.std(elev)) < 1e-6:
        std_val = float(np.std(values)) if len(values) else 0.0
        return values.copy(), TDADCorrectionSummary(
            stddev_before_mm=round(std_val, 4),
            stddev_after_mm=round(std_val, 4),
            reduction_pct=0.0,
            coefficients=[],
        )

    x_mat = _design_matrix(elev, lat=lat, lon=lon)
    if weights is not None:
        w = np.clip(np.asarray(weights, dtype=float), 1e-4, 1.0)
    else:
        w = np.ones(len(values), dtype=float)

    sw = np.sqrt(w)[:, None]
    xw = x_mat * sw
    yw = values * np.sqrt(w)

    reg = ridge_alpha * np.eye(x_mat.shape[1])
    reg[0, 0] = 0.0
    beta = np.linalg.solve(xw.T @ xw + reg, xw.T @ yw)
    predicted_delay = x_mat @ beta
    corrected = values - predicted_delay

    std_before = float(np.std(values))
    std_after = float(np.std(corrected))
    reduction = ((std_before - std_after) / std_before * 100.0) if std_before > 1e-9 else 0.0

    return corrected, TDADCorrectionSummary(
        stddev_before_mm=round(std_before, 4),
        stddev_after_mm=round(std_after, 4),
        reduction_pct=round(max(0.0, reduction), 2),
        coefficients=[round(float(c), 5) for c in beta],
    )


def correct_interferogram_tdad(
    phase_or_disp_grid: np.ndarray,
    dem_grid: np.ndarray,
    *,
    coherence_grid: np.ndarray | None = None,
    coherence_floor: float = 0.4,
) -> tuple[np.ndarray, TDADCorrectionSummary]:
    """Remove stratified + topographic delay across a 2D interferogram grid."""
    grid = np.asarray(phase_or_disp_grid, dtype=float)
    dem = np.asarray(dem_grid, dtype=float)
    if grid.shape != dem.shape:
        raise ValueError(f"Grid shape {grid.shape} does not match DEM shape {dem.shape}.")

    valid = np.isfinite(grid) & np.isfinite(dem)
    if coherence_grid is not None:
        valid = valid & (np.asarray(coherence_grid, dtype=float) >= coherence_floor)

    if int(valid.sum()) < 8:
        std_val = float(np.nanstd(grid))
        return grid.copy(), TDADCorrectionSummary(std_val, std_val, 0.0, [])

    rows, cols = np.indices(grid.shape, dtype=float)
    corrected_valid, summary = fit_and_remove_tdad(
        grid[valid],
        dem[valid],
        lat=rows[valid],
        lon=cols[valid],
        weights=coherence_grid[valid] if coherence_grid is not None else None,
    )
    out = grid.copy()
    out[valid] = corrected_valid
    return out, summary


def apply_tdad_to_insar_dataframe(
    df: pd.DataFrame,
    *,
    elevation_col: str = "elevation_m",
    coherence_col: str = "coherence",
) -> tuple[pd.DataFrame, TDADCorrectionSummary]:
    """Apply epoch-by-epoch TDAD mitigation across an InSAR scatterer DataFrame."""
    if df.empty or "displacement_series_mm" not in df.columns:
        return df.copy(), TDADCorrectionSummary(0.0, 0.0, 0.0, [])

    out = df.copy()
    if elevation_col not in out.columns:
        # Synthesize smooth terrain elevation proxy from lat/lon when external DEM column absent.
        lat = out["lat"].to_numpy(dtype=float)
        lon = out["lon"].to_numpy(dtype=float)
        out[elevation_col] = 450.0 + 1200.0 * (lat - float(lat.mean())) + 800.0 * (
            lon - float(lon.mean())
        )

    elev = out[elevation_col].to_numpy(dtype=float)
    lat = out["lat"].to_numpy(dtype=float) if "lat" in out.columns else None
    lon = out["lon"].to_numpy(dtype=float) if "lon" in out.columns else None
    coh = out[coherence_col].to_numpy(dtype=float) if coherence_col in out.columns else None

    matrix = np.vstack([np.asarray(s, dtype=float) for s in out["displacement_series_mm"]])
    corrected_matrix = np.zeros_like(matrix)
    epoch_stds_before: list[float] = []
    epoch_stds_after: list[float] = []
    last_coeffs: list[float] = []

    for col_idx in range(matrix.shape[1]):
        corr_col, summary = fit_and_remove_tdad(
            matrix[:, col_idx],
            elev,
            lat=lat,
            lon=lon,
            weights=coh,
        )
        corrected_matrix[:, col_idx] = corr_col
        epoch_stds_before.append(summary.stddev_before_mm)
        epoch_stds_after.append(summary.stddev_after_mm)
        last_coeffs = summary.coefficients

    out["displacement_series_mm"] = [np.round(row, 3).tolist() for row in corrected_matrix]
    mean_before = float(np.mean(epoch_stds_before)) if epoch_stds_before else 0.0
    mean_after = float(np.mean(epoch_stds_after)) if epoch_stds_after else 0.0
    reduction = ((mean_before - mean_after) / mean_before * 100.0) if mean_before > 1e-9 else 0.0

    return out, TDADCorrectionSummary(
        stddev_before_mm=round(mean_before, 4),
        stddev_after_mm=round(mean_after, 4),
        reduction_pct=round(max(0.0, reduction), 2),
        coefficients=last_coeffs,
    )
