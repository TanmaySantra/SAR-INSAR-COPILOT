"""Coherence Change Detection (CCD), prior-attention heads, and SAR-to-EO confidence metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CCDMetrics:
    """Summary metrics from interferometric or spatial Coherence Change Detection."""

    mean_coherence: float
    mean_coherence_loss: float
    disturbed_pixels: int
    mean_uncertainty: float


@dataclass(frozen=True)
class SARToOpticalConfidence:
    """C-DiffSET-inspired edge preservation & speckle hallucination diagnostics."""

    structural_confidence_score: float
    gradient_agreement: float
    mean_speckle_cv: float
    hallucination_risk: str


def _box_mean(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """Fast 2D uniform moving average via edge padding and slice accumulation."""
    k = max(3, window | 1)
    pad = k // 2
    padded = np.pad(np.nan_to_num(arr, nan=0.0), pad, mode="edge")
    acc = np.zeros_like(arr, dtype=np.float32)
    h, w = arr.shape
    for dy in range(k):
        for dx in range(k):
            acc += padded[dy : dy + h, dx : dx + w]
    return acc / float(k * k)


def compute_coherence_change_map(
    sar_before: np.ndarray,
    sar_after: np.ndarray,
    *,
    window_size: int = 5,
    loss_threshold: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, CCDMetrics]:
    """Compute sliding-window coherence magnitude and disturbance probability + uncertainty.

    Supports both complex SLC/interferometric inputs and intensity/dB RTC inputs (via normalized
    local spatial structure correlation across polarization bands, inspired by CC-Former/CCD).
    """
    is_complex = np.iscomplexobj(sar_before) or np.iscomplexobj(sar_after)
    if sar_before.ndim == 3:
        b0 = sar_before[0]
        a0 = sar_after[0]
    else:
        b0 = sar_before
        a0 = sar_after

    if is_complex:
        cross = b0 * np.conj(a0)
        num = np.hypot(
            _box_mean(np.real(cross), window_size),
            _box_mean(np.imag(cross), window_size),
        )
        denom = np.sqrt(
            np.maximum(1e-8, _box_mean(np.abs(b0) ** 2, window_size))
            * np.maximum(1e-8, _box_mean(np.abs(a0) ** 2, window_size))
        )
        coherence = np.clip(num / denom, 0.0, 1.0).astype(np.float32)
    else:
        # Local spatial normalized cross-correlation (Pearson gamma) over intensity/dB textures.
        bf = np.nan_to_num(b0.astype(np.float32), nan=-15.0)
        af = np.nan_to_num(a0.astype(np.float32), nan=-15.0)
        mu_b = _box_mean(bf, window_size)
        mu_a = _box_mean(af, window_size)
        cov = _box_mean(bf * af, window_size) - mu_b * mu_a
        var_b = np.maximum(1e-5, _box_mean(bf * bf, window_size) - mu_b * mu_b)
        var_a = np.maximum(1e-5, _box_mean(af * af, window_size) - mu_a * mu_a)
        ncc = cov / np.sqrt(var_b * var_a)
        # Map NCC [-1, 1] -> coherence [0, 1]
        coherence = np.clip((ncc + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)

    coherence_loss = np.clip(1.0 - coherence, 0.0, 1.0).astype(np.float32)
    # Calibrate probability smoothly around loss_threshold
    prob = 1.0 / (1.0 + np.exp(-np.clip((coherence_loss - loss_threshold) * 6.5, -20.0, 20.0)))
    prob = np.clip(prob, 0.0, 1.0).astype(np.float32)
    # Predictive uncertainty peaks near decision boundary 0.5
    uncertainty = (4.0 * prob * (1.0 - prob)).astype(np.float32)

    metrics = CCDMetrics(
        mean_coherence=round(float(np.mean(coherence)), 4),
        mean_coherence_loss=round(float(np.mean(coherence_loss)), 4),
        disturbed_pixels=int(np.sum(coherence_loss >= loss_threshold)),
        mean_uncertainty=round(float(np.mean(uncertainty)), 4),
    )
    return prob, uncertainty, metrics


def apply_prior_attention_change_head(
    base_prob: np.ndarray,
    sar_before_db: np.ndarray,
    sar_after_db: np.ndarray,
    *,
    task: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine change probabilities using SPADANet/Siamese-style prior spatial attention & entropy.

    Boosts spatially coherent structure edges while damping isolated single-pixel radar speckle.
    """
    prob = np.clip(np.asarray(base_prob, dtype=np.float32), 0.0, 1.0)
    smoothed_prior = _box_mean(prob, window=5)

    diff_vv = np.abs(sar_after_db[0] - sar_before_db[0])
    diff_vh = np.abs(sar_after_db[1] - sar_before_db[1])
    if task == "flood_change":
        # Water specular drop often yields coherent smooth patches; emphasize spatial prior.
        attn = np.clip(0.65 * smoothed_prior + 0.35 * np.tanh(diff_vv / 5.0), 0.0, 1.0)
    else:
        # Built structures exhibit dual-pol edge spikes; combine edge difference + prior.
        attn = np.clip(0.5 * smoothed_prior + 0.5 * np.tanh((diff_vv + diff_vh) / 6.0), 0.0, 1.0)

    refined = np.clip(0.55 * prob + 0.45 * attn, 0.0, 1.0).astype(np.float32)
    uncertainty = (4.0 * refined * (1.0 - refined)).astype(np.float32)
    return refined, uncertainty


def compute_sar_to_optical_confidence(
    sar_after_db: np.ndarray,
    rgb_uint8: np.ndarray,
) -> SARToOpticalConfidence:
    """Estimate C-DiffSET-inspired edge fidelity & speckle risk for SAR-to-Optical output."""
    vv = np.nan_to_num(sar_after_db[0].astype(np.float32), nan=-15.0)
    lum = (
        0.299 * rgb_uint8[0].astype(np.float32)
        + 0.587 * rgb_uint8[1].astype(np.float32)
        + 0.114 * rgb_uint8[2].astype(np.float32)
    ) / 255.0

    gy_s, gx_s = np.gradient(vv)
    gy_o, gx_o = np.gradient(lum)
    grad_s = np.hypot(gx_s, gy_s).ravel()
    grad_o = np.hypot(gx_o, gy_o).ravel()

    if float(np.std(grad_s)) > 1e-6 and float(np.std(grad_o)) > 1e-6:
        corr = float(np.corrcoef(grad_s, grad_o)[0, 1])
        grad_agree = float(np.clip((corr + 1.0) * 0.5, 0.0, 1.0))
    else:
        grad_agree = 0.5

    # Estimate local speckle coefficient of variation on linear proxy.
    lin = np.power(10.0, np.clip(vv, -30.0, 5.0) / 10.0)
    mu = np.maximum(1e-6, _box_mean(lin, window=5))
    var = np.maximum(0.0, _box_mean(lin * lin, window=5) - mu * mu)
    cv = float(np.mean(np.sqrt(var) / mu))

    score = float(np.clip(0.75 * grad_agree + 0.25 * max(0.0, 1.0 - min(cv, 1.5) / 1.5), 0.0, 1.0))
    if score >= 0.65:
        risk = "low"
    elif score >= 0.42:
        risk = "medium"
    else:
        risk = "high"

    return SARToOpticalConfidence(
        structural_confidence_score=round(score, 4),
        gradient_agreement=round(grad_agree, 4),
        mean_speckle_cv=round(cv, 4),
        hallucination_risk=risk,
    )
