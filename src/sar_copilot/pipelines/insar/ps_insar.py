"""Persistent Scatterer (PS-InSAR), phase denoising/unwrapping assist, and NISAR ISCE3 hooks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PSSelectionResult:
    """Summary of Persistent Scatterer Amplitude Dispersion filtering."""

    total_pixels: int
    ps_count: int
    ps_fraction: float
    da_threshold: float


def compute_amplitude_dispersion(amplitude_stack: np.ndarray) -> np.ndarray:
    """Compute Amplitude Dispersion Index D_A = sigma_A / mu_A across time axis 0."""
    stack = np.asarray(amplitude_stack, dtype=float)
    if stack.ndim != 3:
        raise ValueError(f"Expected (T, H, W) amplitude stack, got shape {stack.shape}.")
    mean_amp = np.mean(stack, axis=0)
    std_amp = np.std(stack, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        da = np.where(mean_amp > 1e-6, std_amp / mean_amp, np.inf)
    return da


def select_persistent_scatterers(
    amplitude_stack: np.ndarray,
    *,
    da_threshold: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, PSSelectionResult]:
    """Identify high-stability point-like Persistent Scatterers (D_A <= threshold)."""
    da = compute_amplitude_dispersion(amplitude_stack)
    ps_mask = np.isfinite(da) & (da <= da_threshold)
    total = int(ps_mask.size)
    count = int(ps_mask.sum())
    return (
        ps_mask,
        da,
        PSSelectionResult(
            total_pixels=total,
            ps_count=count,
            ps_fraction=round(count / total, 4) if total else 0.0,
            da_threshold=da_threshold,
        ),
    )


def merge_hybrid_ps_sbas(
    sbas_df: pd.DataFrame,
    ps_df: pd.DataFrame,
    *,
    dedup_distance_deg: float = 0.0005,
) -> pd.DataFrame:
    """Merge high-resolution PS-InSAR scatterers with distributed SBAS points without duplicates."""
    if ps_df.empty:
        out = sbas_df.copy()
        if "scatterer_type" not in out.columns:
            out["scatterer_type"] = "SBAS"
        return out
    if sbas_df.empty:
        out = ps_df.copy()
        out["scatterer_type"] = "PS"
        return out

    sbas_tagged = sbas_df.copy()
    sbas_tagged["scatterer_type"] = "SBAS"
    ps_tagged = ps_df.copy()
    ps_tagged["scatterer_type"] = "PS"

    ps_coords = ps_tagged[["lat", "lon"]].to_numpy(dtype=float)
    keep_mask: list[bool] = []
    for _, row in sbas_tagged.iterrows():
        dists = np.hypot(ps_coords[:, 0] - float(row["lat"]), ps_coords[:, 1] - float(row["lon"]))
        # Keep PS over coincident SBAS for sharper infrastructure point resolution.
        keep_mask.append(bool(np.min(dists) > dedup_distance_deg))

    filtered_sbas = sbas_tagged[keep_mask]
    return pd.concat([ps_tagged, filtered_sbas], ignore_index=True)


def denoise_and_unwrap_phase(
    wrapped_phase_rad: np.ndarray,
    *,
    smooth_passes: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth wrapped interferometric phase via complex phasor filtering and unwrapping."""
    phase = np.asarray(wrapped_phase_rad, dtype=float)
    if phase.ndim != 2:
        raise ValueError(f"Expected 2D wrapped phase array, got shape {phase.shape}.")

    # Complex phasor smoothing suppresses decorrelation speckle without 2*pi artifacts.
    cos_p = np.cos(phase)
    sin_p = np.sin(phase)
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=float) / 16.0

    for _ in range(max(0, smooth_passes)):
        cos_pad = np.pad(cos_p, 1, mode="edge")
        sin_pad = np.pad(sin_p, 1, mode="edge")
        next_cos = np.zeros_like(cos_p)
        next_sin = np.zeros_like(sin_p)
        for dy in range(3):
            for dx in range(3):
                w = kernel[dy, dx]
                next_cos += w * cos_pad[dy : dy + phase.shape[0], dx : dx + phase.shape[1]]
                next_sin += w * sin_pad[dy : dy + phase.shape[0], dx : dx + phase.shape[1]]
        cos_p, sin_p = next_cos, next_sin

    denoised_wrapped = np.arctan2(sin_p, cos_p)
    # Two-axis numpy unwrap matches spatial integration for smooth synthetic/filtered fields.
    unwrapped = np.unwrap(np.unwrap(denoised_wrapped, axis=0), axis=1)
    return denoised_wrapped, unwrapped


class NISARProcessor:
    """L-Band NISAR / ISCE3 interferometric adapter for vegetated deformation corridors."""

    @staticmethod
    def is_isce3_available() -> bool:
        """Check whether NASA/JPL isce3 Python bindings are available in the runtime."""
        try:
            import importlib.util

            return importlib.util.find_spec("isce3") is not None
        except Exception:
            return False

    @staticmethod
    def describe_capabilities() -> dict[str, Any]:
        """Report L-band configuration and whether ISCE3 GPU/CPU acceleration is present."""
        return {
            "sensor": "NISAR_L",
            "wavelength_m": 0.238,
            "isce3_installed": NISARProcessor.is_isce3_available(),
            "supported_products": ["RSLC", "GCOV", "GUNW"],
        }
