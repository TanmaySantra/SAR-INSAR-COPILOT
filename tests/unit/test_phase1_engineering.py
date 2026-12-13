"""Unit & API tests for DEM Visibility Planner, Thermal Separation, and GNSS Calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from sar_copilot.pipelines.insar.calibration import (
    GNSSAnchorPoint,
    calibrate_insar_with_gnss,
)
from sar_copilot.pipelines.insar.sbas_processor import InSARJobConfig, SBASProcessor
from sar_copilot.pipelines.insar.thermal import separate_thermal_expansion
from sar_copilot.pipelines.insar.visibility import (
    compute_orbit_visibility_map,
    plan_orbit_visibility_for_bbox,
)


def test_visibility_planner_detects_layover_shadow_and_writes_cog(tmp_path: Path) -> None:
    # Steep ridge dipping East/West -> opposite shadow/layover between asc & desc
    yy, xx = np.mgrid[0:48, 0:48].astype(np.float32)
    dem = 100.0 + 60.0 * xx
    r_idx, mask, stats = compute_orbit_visibility_map(
        dem, pixel_size_x_m=30.0, pixel_size_y_m=30.0, incidence_deg=35.0, heading_deg=-168.0
    )
    assert r_idx.shape == dem.shape
    assert mask.shape == dem.shape
    assert stats.clear_pct + stats.foreshortening_pct + stats.layover_pct + stats.shadow_pct >= 99.9

    out_cog = tmp_path / "vis_cog.tif"
    res = plan_orbit_visibility_for_bbox(
        (78.47, 30.37, 78.49, 30.39),
        output_cog_path=out_cog,
        dem_grid=dem,
        cog_dir=tmp_path,
    )
    assert res["valid_cog"] is True
    assert res["recommended_orbit"] in ("ASCENDING", "DESCENDING")


def test_thermal_separation_recovers_structural_velocity_and_k() -> None:
    from datetime import date, timedelta

    t_years = np.linspace(0.0, 1.0, 20)
    t0 = date(2025, 1, 1)
    dates = [(t0 + timedelta(days=int(round(t * 365.25)))).isoformat() for t in t_years]
    temps = 20.0 + 10.0 * np.sin(2.0 * np.pi * t_years)
    true_v = -14.0
    true_k = 0.8
    disp = true_v * t_years + true_k * (temps - np.mean(temps))

    res = separate_thermal_expansion(
        disp.tolist(), dates=dates, temperatures_c=temps.tolist()
    )
    assert abs(res.structural_velocity_mm_yr - true_v) < 0.5
    assert abs(res.thermal_sensitivity_mm_per_c - true_k) < 0.05
    assert res.r2_fit > 0.99


def test_gnss_calibration_removes_planar_orbital_ramp() -> None:
    df = pd.DataFrame(
        [
            {"point_id": "p1", "lat": 30.370, "lon": 78.470, "velocity_mm_yr": 5.0},
            {"point_id": "p2", "lat": 30.380, "lon": 78.480, "velocity_mm_yr": -10.0},
            {"point_id": "p3", "lat": 30.390, "lon": 78.485, "velocity_mm_yr": 7.0},
            {"point_id": "p4", "lat": 30.375, "lon": 78.490, "velocity_mm_yr": 6.5},
        ]
    )
    # Apply a synthetic +10 mm/yr orbital bias relative to known GPS stations at p1, p3, p4
    anchors = [
        GNSSAnchorPoint("CR1", 30.370, 78.470, -5.0),
        GNSSAnchorPoint("CR2", 30.390, 78.485, -3.0),
        GNSSAnchorPoint("CR3", 30.375, 78.490, -3.5),
    ]
    calibrated, summary = calibrate_insar_with_gnss(df, anchors)
    assert summary.rmse_after_mm_yr < summary.rmse_before_mm_yr
    assert float(calibrated.loc[1, "velocity_mm_yr"]) < -18.0


def test_phase1_engineering_api_endpoints(api_client: TestClient, tmp_path: Path) -> None:
    geoparquet_dir = Path(api_client.app.state.settings.geoparquet_dir)
    cfg = InSARJobConfig(
        aoi_name="bridge_aoi",
        bbox=(78.47, 30.37, 78.49, 30.39),
        start_date="2025-01-01",
        end_date="2025-12-01",
        output_parquet=geoparquet_dir / "bridge_aoi_insar.parquet",
        backend="synthetic",
    )
    SBASProcessor().execute_sbas(cfg, work_dir=tmp_path / "raw_bridge")

    vis = api_client.post(
        "/api/v1/insar/visibility-plan",
        json={
            "aoi_name": "bridge_aoi",
            "bbox": {"min_lon": 78.47, "min_lat": 30.37, "max_lon": 78.49, "max_lat": 30.39},
        },
    )
    assert vis.status_code == 200
    assert vis.json()["recommended_orbit"] in ("ASCENDING", "DESCENDING")
    assert vis.json()["valid_cog"] is True

    thm = api_client.post(
        "/api/v1/insar/thermal-separate",
        json={"aoi_name": "bridge_aoi", "top_k": 5},
    )
    assert thm.status_code == 200
    assert thm.json()["point_count"] == 5

    gnss = api_client.post(
        "/api/v1/insar/calibrate-gnss",
        json={
            "aoi_name": "bridge_aoi",
            "anchors": [
                {"station_id": "GNSS1", "lat": 30.38, "lon": 78.48, "known_velocity_mm_yr": 0.0}
            ],
        },
    )
    assert gnss.status_code == 200
    assert gnss.json()["point_count"] >= 1
