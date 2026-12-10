"""Unit tests for InSAR velocity changepoint, acceleration, and severity scoring."""

from __future__ import annotations

import pandas as pd

from sar_copilot.pipelines.insar.anomaly import (
    analyze_deformation_series,
    detect_velocity_changepoints,
    score_insar_dataframe,
)


def test_detect_velocity_changepoints_flags_abrupt_shift() -> None:
    series = [0.1, -0.2, 0.0, -0.1, 0.2, -5.0, -10.5, -16.0, -21.2, -26.8]
    points = detect_velocity_changepoints(series, penalty=2.0)
    assert len(points) >= 1
    assert detect_velocity_changepoints([0.0, -1.0, -2.0]) == []


def test_analyze_deformation_series_classifies_critical_acceleration() -> None:
    dates = [
        "2026-01-01",
        "2026-01-13",
        "2026-01-25",
        "2026-02-06",
        "2026-02-18",
        "2026-03-02",
        "2026-03-14",
        "2026-03-26",
        "2026-04-07",
        "2026-04-19",
    ]
    # Stable near 0 mm for first 5 dates, then rapid subsidence (~5 mm / 12-day step)
    disp = [0.0, -0.1, 0.1, -0.2, 0.0, -5.5, -11.0, -16.5, -22.0, -27.5]
    metrics = analyze_deformation_series(disp, dates, coherence=0.88, penalty=2.0)

    assert metrics.velocity_mm_yr < -10.0
    assert metrics.recent_velocity_mm_yr < metrics.velocity_mm_yr
    assert metrics.velocity_delta_mm_yr < -5.0
    assert metrics.acceleration_mm_yr2 < 0.0
    assert len(metrics.changepoint_indices) >= 1
    assert len(metrics.changepoint_dates) == len(metrics.changepoint_indices)
    assert metrics.severity == "critical"

    # Low coherence suppresses alert severity
    noisy = analyze_deformation_series(disp, dates, coherence=0.20, penalty=2.0)
    assert noisy.severity == "low"


def test_analyze_deformation_series_stable_is_low() -> None:
    disp = [0.0, 0.2, -0.1, 0.1, -0.2, 0.0, 0.1, -0.1]
    metrics = analyze_deformation_series(disp, coherence=0.95)
    assert abs(metrics.velocity_mm_yr) < 5.0
    assert metrics.severity == "low"


def test_score_insar_dataframe_adds_kinematic_columns() -> None:
    dates = [
        "2026-01-01",
        "2026-02-01",
        "2026-03-01",
        "2026-04-01",
        "2026-05-01",
        "2026-06-01",
    ]
    df = pd.DataFrame(
        [
            {
                "point_id": "p1",
                "lat": 28.6,
                "lon": 77.2,
                "coherence": 0.9,
                "dates": dates,
                "displacement_series_mm": [0.0, -0.5, -1.0, -4.0, -9.0, -15.0],
            },
            {
                "point_id": "p2",
                "lat": 28.61,
                "lon": 77.21,
                "coherence": 0.92,
                "dates": dates,
                "displacement_series_mm": [0.0, 0.1, -0.1, 0.2, -0.1, 0.0],
            },
        ]
    )
    scored = score_insar_dataframe(df)
    assert {"velocity_mm_yr", "recent_velocity_mm_yr", "acceleration_mm_yr2", "severity"}.issubset(
        scored.columns
    )
    assert scored.loc[0, "severity"] in {"medium", "critical"}
    assert scored.loc[1, "severity"] == "low"
