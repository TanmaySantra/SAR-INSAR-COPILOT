"""Unit and API tests for Phase A InSAR physics upgrades."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from sar_copilot.pipelines.insar.decomposition import (
    LOSGeometry,
    decompose_asc_desc_dataframes,
    solve_2d_los_decomposition,
)
from sar_copilot.pipelines.insar.forecasting import (
    evaluate_hybrid_pew_aew,
    forecast_displacement_series,
)
from sar_copilot.pipelines.insar.ps_insar import (
    NISARProcessor,
    denoise_and_unwrap_phase,
    merge_hybrid_ps_sbas,
    select_persistent_scatterers,
)
from sar_copilot.pipelines.insar.sbas_processor import InSARJobConfig, SBASProcessor
from sar_copilot.pipelines.insar.tdad import (
    apply_tdad_to_insar_dataframe,
    correct_interferogram_tdad,
    fit_and_remove_tdad,
)


def test_tdad_removes_elevation_correlated_delay() -> None:
    rng = np.random.default_rng(7)
    elev = np.linspace(400.0, 2200.0, 60)
    # Stratified atmospheric bias ~ linear + quadratic function of elevation
    atm_delay = 12.0 + 0.018 * (elev - 1000.0) + 2e-6 * (elev - 1000.0) ** 2
    true_noise = rng.normal(0.0, 0.5, size=len(elev))
    observed = atm_delay + true_noise

    corrected, summary = fit_and_remove_tdad(observed, elev)
    assert summary.reduction_pct > 75.0
    assert float(np.std(corrected)) < 1.0


def test_tdad_2d_interferogram_grid_correction() -> None:
    yy, xx = np.mgrid[0:32, 0:32]
    dem = 300.0 + 20.0 * yy + 10.0 * xx
    grid = 0.02 * dem + 0.1 * np.sin(xx / 4.0)
    corrected, summary = correct_interferogram_tdad(grid, dem)
    assert summary.stddev_after_mm < summary.stddev_before_mm
    assert corrected.shape == grid.shape


def test_tdad_dataframe_pipeline() -> None:
    elev = np.linspace(500.0, 1800.0, 12)
    rows = []
    for idx, z in enumerate(elev):
        series = [round((0.025 * z - 20.0) * (step / 6.0), 3) for step in range(8)]
        rows.append(
            {
                "point_id": f"pt_{idx}",
                "lat": 30.37 + idx * 0.001,
                "lon": 78.47 + idx * 0.001,
                "elevation_m": float(z),
                "coherence": 0.85,
                "displacement_series_mm": series,
            }
        )
    corrected_df, summary = apply_tdad_to_insar_dataframe(pd.DataFrame(rows))
    assert summary.reduction_pct > 50.0
    assert len(corrected_df) == 12


def test_forecast_and_hybrid_pew_aew() -> None:
    # Accelerating subsidence series hitting critical threshold rapidly
    series = [0.0, -1.5, -3.2, -6.0, -10.5, -17.0, -25.5, -35.0]
    dates = [
        "2025-01-01",
        "2025-01-13",
        "2025-01-25",
        "2025-02-06",
        "2025-02-18",
        "2025-03-02",
        "2025-03-14",
        "2025-03-26",
    ]
    fc = forecast_displacement_series(
        series,
        dates,
        horizon_days=60,
        critical_displacement_mm=-50.0,
        rainfall_mm_recent=45.0,
    )
    assert len(fc.forecast_dates) == 5
    assert fc.projected_velocity_mm_yr < -30.0
    assert fc.time_to_threshold_days is not None and fc.time_to_threshold_days >= 0.0
    assert fc.pew_alert_level in ("warning", "alarm")

    df = pd.DataFrame(
        [
            {
                "point_id": "p1",
                "lat": 30.380,
                "lon": 78.480,
                "dates": dates,
                "displacement_series_mm": series,
            },
            {
                "point_id": "p2",
                "lat": 30.381,
                "lon": 78.481,
                "dates": dates,
                "displacement_series_mm": [v * 0.9 for v in series],
            },
        ]
    )
    hybrid = evaluate_hybrid_pew_aew(df, horizon_days=60, critical_displacement_mm=-50.0)
    assert hybrid.pew_triggered_points == 2
    assert hybrid.aew_cluster_count >= 1
    assert hybrid.aew_affected_area_m2 > 0.0
    assert hybrid.combined_alert_level in ("warning", "alarm")


def test_asc_desc_2d_los_decomposition_exact_recovery() -> None:
    asc_geom = LOSGeometry(incidence_deg=39.0, heading_deg=-12.0)
    desc_geom = LOSGeometry(incidence_deg=39.0, heading_deg=-168.0)

    true_vert = -24.0
    true_ew = 14.0
    d_asc = (
        -np.sin(np.radians(39)) * np.cos(np.radians(-12)) * true_ew
        + np.cos(np.radians(39)) * true_vert
    )
    d_desc = (
        -np.sin(np.radians(39)) * np.cos(np.radians(-168)) * true_ew
        + np.cos(np.radians(39)) * true_vert
    )

    v_est, ew_est, cond = solve_2d_los_decomposition(
        float(d_asc),
        float(d_desc),
        asc_geometry=asc_geom,
        desc_geometry=desc_geom,
    )
    assert abs(v_est - true_vert) < 1e-2
    assert abs(ew_est - true_ew) < 1e-2
    assert cond < 10.0

    asc_df = pd.DataFrame(
        [{"point_id": "a1", "lat": 30.38, "lon": 78.48, "velocity_mm_yr": float(d_asc)}]
    )
    desc_df = pd.DataFrame(
        [{"point_id": "d1", "lat": 30.3802, "lon": 78.4801, "velocity_mm_yr": float(d_desc)}]
    )
    paired = decompose_asc_desc_dataframes(asc_df, desc_df)
    assert len(paired) == 1
    assert paired[0]["dominant_mode"] == "vertical"


def test_ps_insar_unwrap_and_nisar_capabilities() -> None:
    rng = np.random.default_rng(9)
    stack = rng.normal(loc=10.0, scale=0.3, size=(12, 16, 16))
    # Force steady reflector at [2, 2] and noisy unstable pixel at [10, 10]
    stack[:, 2, 2] = 25.0 + rng.normal(0.0, 0.05, size=12)
    stack[:, 10, 10] = rng.uniform(1.0, 30.0, size=12)

    ps_mask, _, summary = select_persistent_scatterers(stack, da_threshold=0.25)
    assert bool(ps_mask[2, 2]) is True
    assert bool(ps_mask[10, 10]) is False
    assert summary.ps_count >= 1

    sbas_df = pd.DataFrame(
        [
            {"point_id": "s1", "lat": 30.38, "lon": 78.48},
            {"point_id": "s2", "lat": 30.39, "lon": 78.49},
        ]
    )
    ps_df = pd.DataFrame([{"point_id": "ps1", "lat": 30.3801, "lon": 78.4801}])
    merged = merge_hybrid_ps_sbas(sbas_df, ps_df, dedup_distance_deg=0.0005)
    assert len(merged) == 2
    assert set(merged["scatterer_type"]) == {"PS", "SBAS"}

    yy, xx = np.mgrid[0:24, 0:24]
    true_phase = 0.25 * xx + 0.15 * yy
    wrapped = np.angle(np.exp(1j * (true_phase + rng.normal(0.0, 0.15, size=true_phase.shape))))
    denoised, unwrapped = denoise_and_unwrap_phase(wrapped)
    assert denoised.shape == wrapped.shape
    assert unwrapped.shape == wrapped.shape
    assert NISARProcessor.describe_capabilities()["sensor"] == "NISAR_L"


def test_insar_phase_a_api_endpoints(api_client: TestClient, tmp_path: Path) -> None:
    processor = SBASProcessor()
    geoparquet_dir = Path(api_client.app.state.settings.geoparquet_dir)
    asc_cfg = InSARJobConfig(
        aoi_name="demo_asc",
        bbox=(78.47, 30.37, 78.49, 30.39),
        start_date="2024-06-01",
        end_date="2024-12-01",
        orbit_direction="ASCENDING",
        output_parquet=geoparquet_dir / "demo_asc_insar.parquet",
        backend="synthetic",
        processing_mode="hybrid_ps_sbas",
        apply_tdad=True,
    )
    desc_cfg = InSARJobConfig(
        aoi_name="demo_desc",
        bbox=(78.47, 30.37, 78.49, 30.39),
        start_date="2024-06-01",
        end_date="2024-12-01",
        orbit_direction="DESCENDING",
        output_parquet=geoparquet_dir / "demo_desc_insar.parquet",
        backend="synthetic",
    )
    res_asc = processor.execute_sbas(asc_cfg, work_dir=tmp_path / "raw_asc")
    processor.execute_sbas(desc_cfg, work_dir=tmp_path / "raw_desc")
    assert res_asc["tdad_applied"] is True
    assert res_asc["processing_mode"] == "hybrid_ps_sbas"

    decomp = api_client.post(
        "/api/v1/insar/decompose-2d",
        json={"asc_aoi_name": "demo_asc", "desc_aoi_name": "demo_desc"},
    )
    assert decomp.status_code == 200
    assert decomp.json()["paired_count"] >= 1

    fc_resp = api_client.post(
        "/api/v1/insar/forecast",
        json={"aoi_name": "demo_desc", "horizon_days": 60, "rainfall_mm_recent": 30.0},
    )
    assert fc_resp.status_code == 200
    assert len(fc_resp.json()["point_forecasts"]) >= 1

    tdad_resp = api_client.post(
        "/api/v1/insar/tdad-correct",
        json={"aoi_name": "demo_desc", "overwrite": False},
    )
    assert tdad_resp.status_code == 200
    assert tdad_resp.json()["point_count"] >= 1
