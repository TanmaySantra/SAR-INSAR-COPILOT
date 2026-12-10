"""Backward-compatible re-export shim for InSAR anomaly detection."""

from sar_copilot.pipelines.insar.anomaly import (
    DeformationMetrics,
    analyze_deformation_series,
    detect_velocity_changepoints,
    score_insar_dataframe,
)

__all__ = [
    "DeformationMetrics",
    "analyze_deformation_series",
    "detect_velocity_changepoints",
    "score_insar_dataframe",
]
