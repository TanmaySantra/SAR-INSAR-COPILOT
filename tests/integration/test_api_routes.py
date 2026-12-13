"""Integration tests for FastAPI v1 routes, lifespan, schemas, and security."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from fastapi import Depends
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

from sar_copilot.api.deps import get_stac_service, require_api_key
from sar_copilot.core.config import Settings, get_settings
from sar_copilot.core.exceptions import ValidationDomainError
from sar_copilot.main import create_app
from sar_copilot.pipelines.ingestion.stac_client import STACIngestor
from sar_copilot.schemas.common import BBox, DateRange
from sar_copilot.services.stac_service import STACService
from scripts.seed_demo_lake import seed_demo_lake


def test_v1_health_returns_ok(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app"] == "All-Weather SAR + InSAR Copilot"
    assert payload["version"] == "0.1.0"


def test_v1_ready_verifies_lifespan_and_directories(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/ready")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ready"] is True
    assert payload["checks"]["lifespan_ready"] is True
    assert payload["checks"]["geoparquet_dir"] is True
    assert payload["checks"]["cog_dir"] is True
    assert payload["checks"]["models_weights_dir"] is True


def test_api_key_guard_enforces_when_configured(
    app_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("API_KEY", "secret-token-123")
    get_settings.cache_clear()
    try:
        application = create_app()

        @application.get("/api/v1/_protected", dependencies=[Depends(require_api_key)])
        def _protected() -> dict[str, str]:
            return {"access": "granted"}

        with TestClient(application) as client:
            unauthorized = client.get("/api/v1/_protected")
            assert unauthorized.status_code == 401
            assert unauthorized.json()["error"] == "unauthorized"

            by_header = client.get(
                "/api/v1/_protected", headers={"X-API-Key": "secret-token-123"}
            )
            assert by_header.status_code == 200

            by_bearer = client.get(
                "/api/v1/_protected",
                headers={"Authorization": "Bearer secret-token-123"},
            )
            assert by_bearer.status_code == 200
    finally:
        get_settings.cache_clear()


def test_domain_exception_handler_formats_json_error(app_settings: Settings) -> None:
    application = create_app()

    @application.get("/api/v1/_domain-error")
    def _domain_error() -> None:
        raise ValidationDomainError("Invalid AOI bounds", details={"min_lon": 190.0})

    with TestClient(application) as client:
        resp = client.get("/api/v1/_domain-error")
        assert resp.status_code == 422
        body = resp.json()
        assert body["error"] == "validation_error"
        assert body["message"] == "Invalid AOI bounds"
        assert body["details"] == {"min_lon": 190.0}


def test_common_schemas_validate_bbox_and_date_range() -> None:
    bbox = BBox(min_lon=77.1, min_lat=28.5, max_lon=77.3, max_lat=28.7)
    assert bbox.as_tuple() == (77.1, 28.5, 77.3, 28.7)

    with pytest.raises(ValueError, match="min_lon"):
        BBox(min_lon=77.5, min_lat=28.5, max_lon=77.3, max_lat=28.7)

    dr = DateRange(start_date=date(2026, 1, 1), end_date=date(2026, 6, 1))
    assert dr.as_stac_datetime() == "2026-01-01/2026-06-01"

    with pytest.raises(ValueError, match="start_date"):
        DateRange(start_date=date(2026, 6, 1), end_date=date(2026, 1, 1))


def test_v1_stac_search_with_mocked_catalog(app_settings: Settings) -> None:
    mock_item = SimpleNamespace(
        id="S1A_IW_GRDH_TEST",
        collection_id="sentinel-1-rtc",
        datetime=datetime(2026, 5, 10, 6, 0, tzinfo=UTC),
        bbox=[77.1, 28.5, 77.3, 28.7],
        assets={"vv": SimpleNamespace(href="https://example.org/vv.tif")},
    )
    fake_catalog = SimpleNamespace(
        search=lambda **kwargs: SimpleNamespace(items=lambda: [mock_item])
    )
    ingestor = STACIngestor(app_settings.stac_api_url, catalog_client=fake_catalog)

    application = create_app()
    application.dependency_overrides[get_stac_service] = lambda: STACService(
        app_settings, ingestor=ingestor
    )

    with TestClient(application) as client:
        resp = client.post(
            "/api/v1/stac/search",
            json={
                "bbox": {"min_lon": 77.1, "min_lat": 28.5, "max_lon": 77.3, "max_lat": 28.7},
                "date_range": {"start_date": "2026-05-01", "end_date": "2026-05-15"},
                "collection": "sentinel-1-rtc",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == 1
        assert body["items"][0]["id"] == "S1A_IW_GRDH_TEST"


def test_v1_lake_query_subsidence_and_export_geojson(
    api_client: TestClient, app_settings: Settings
) -> None:
    seed_demo_lake(Path(app_settings.geoparquet_dir))

    # Query asset-intersecting alerts for Dam A
    resp = api_client.post(
        "/api/v1/lake/query-subsidence",
        json={
            "asset_name": "Dam A",
            "max_velocity_mm_yr": -10.0,
            "min_coherence": 0.45,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert body["geojson"]["type"] == "FeatureCollection"
    assert len(body["geojson"]["features"]) == 2
    assert body["alerts"][0]["asset_name"] == "Dam A Crest Embankment"

    # Export GeoJSON endpoint
    export_resp = api_client.get(
        "/api/v1/lake/export-geojson",
        params={"max_velocity_mm_yr": -15.0, "min_coherence": 0.45},
    )
    assert export_resp.status_code == 200
    fc = export_resp.json()
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 4

    # Missing dataset returns 404 JSON domain error
    missing_resp = api_client.get(
        "/api/v1/lake/export-geojson",
        params={"dataset": "nonexistent.parquet"},
    )
    assert missing_resp.status_code == 404
    assert missing_resp.json()["error"] == "not_found"


def _write_sample_sar_tif(path: Path, arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[1],
        width=arr.shape[2],
        count=arr.shape[0],
        dtype="float32",
        crs="EPSG:32643",
        transform=from_origin(715000.0, 3167000.0, 10.0, 10.0),
    ) as dst:
        dst.write(arr.astype(np.float32))
    return path


def test_v1_geoai_change_detection_and_sar_to_optical(
    api_client: TestClient, app_settings: Settings, tmp_path: Path
) -> None:
    sar_before = np.full((2, 64, 64), -8.0, dtype=np.float32)
    sar_before[1] = -14.0

    sar_after = sar_before.copy()
    sar_after[0, 16:48, 16:48] = -20.5
    sar_after[1, 16:48, 16:48] = -26.0

    b_path = _write_sample_sar_tif(tmp_path / "inputs" / "sar_b.tif", sar_before)
    a_path = _write_sample_sar_tif(tmp_path / "inputs" / "sar_a.tif", sar_after)

    cd_resp = api_client.post(
        "/api/v1/geoai/change-detection",
        json={
            "task": "flood_change",
            "sar_before_path": str(b_path),
            "sar_after_path": str(a_path),
            "output_filename": "v1_flood.tif",
            "chip_size": 32,
            "overlap": 8,
            "min_area_m2": 500.0,
        },
    )
    assert cd_resp.status_code == 200
    cd_body = cd_resp.json()
    assert cd_body["status"] == "completed"
    assert cd_body["valid_cog"] is True
    assert cd_body["feature_count"] >= 1
    assert cd_body["geojson"]["type"] == "FeatureCollection"
    assert (app_settings.cog_dir / "v1_flood.tif").exists()
    assert Path(cd_body["output_parquet"]).exists()

    s2o_resp = api_client.post(
        "/api/v1/geoai/sar-to-optical",
        json={
            "sar_path": str(a_path),
            "output_filename": "v1_rgb.tif",
            "chip_size": 32,
            "overlap": 8,
        },
    )
    assert s2o_resp.status_code == 200
    s2o_body = s2o_resp.json()
    assert s2o_body["valid_cog"] is True
    assert s2o_body["bands"] == 3
    assert s2o_body["dtype"] == "uint8"
    assert (app_settings.cog_dir / "v1_rgb.tif").exists()

    missing = api_client.post(
        "/api/v1/geoai/sar-to-optical",
        json={"sar_path": str(tmp_path / "does_not_exist.tif")},
    )
    assert missing.status_code == 404
    assert missing.json()["error"] == "not_found"


def test_v1_insar_job_lifecycle_and_lake_query(api_client: TestClient) -> None:
    submit_resp = api_client.post(
        "/api/v1/insar/jobs",
        json={
            "aoi_name": "test_dam_v1",
            "bbox": {"min_lon": 78.47, "min_lat": 30.37, "max_lon": 78.49, "max_lat": 30.39},
            "date_range": {"start_date": "2026-01-01", "end_date": "2026-05-01"},
            "orbit_direction": "DESCENDING",
            "backend": "synthetic",
        },
    )
    assert submit_resp.status_code == 202
    job_payload = submit_resp.json()
    job_id = job_payload["job_id"]
    assert job_payload["aoi_name"] == "test_dam_v1"

    # Wait deterministically for background worker completion
    insar_svc = api_client.app.state.insar_service
    insar_svc.job_manager.wait(job_id, timeout=10.0)

    status_resp = api_client.get(f"/api/v1/insar/jobs/{job_id}")
    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["status"] == "completed"
    assert status_body["result"]["critical_alerts"] >= 1

    alerts_resp = api_client.get(
        f"/api/v1/insar/jobs/{job_id}/alerts",
        params={"severity": "critical"},
    )
    assert alerts_resp.status_code == 200
    alerts = alerts_resp.json()
    assert len(alerts) >= 1
    assert all(a["severity"] == "critical" for a in alerts)

    # Confirm emitted GeoParquet is immediately queryable via SpatialLake API
    lake_resp = api_client.post(
        "/api/v1/lake/query-subsidence",
        json={
            "dataset": "test_dam_v1_insar.parquet",
            "max_velocity_mm_yr": -10.0,
            "min_coherence": 0.45,
        },
    )
    assert lake_resp.status_code == 200
    assert lake_resp.json()["count"] >= 4

    missing_job = api_client.get("/api/v1/insar/jobs/nonexistent_job_id")
    assert missing_job.status_code == 404
    assert missing_job.json()["error"] == "not_found"


def test_v1_copilot_chat_dam_a_intersection(
    app_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_demo_lake(Path(app_settings.geoparquet_dir))
    monkeypatch.setenv("LLM_PROVIDER", "deterministic")
    get_settings.cache_clear()

    application = create_app()
    with TestClient(application) as client:
        resp = client.post(
            "/api/v1/copilot/chat",
            json={"prompt": "Show critical subsidence alerts intersecting Dam A"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "deterministic"
        assert len(body["tool_trace"]) == 1
        assert body["tool_trace"][0]["tool"] == "intersect_alerts_with_assets"
        assert len(body["alerts"]) == 1
        assert body["alerts"][0]["point_id"] == "ps_dam_001"
        assert body["map_layers"][0]["layer_type"] == "geojson"
        assert body["map_layers"][0]["geojson"]["type"] == "FeatureCollection"
        assert "Dam A" in body["reply"]
        assert "mm/yr" in body["reply"]
        assert "EPSG:4326" in body["reply"]
    get_settings.cache_clear()


def test_frontend_viewer_served_at_root(api_client: TestClient) -> None:
    import re

    resp = api_client.get("/")
    assert resp.status_code == 200
    assert "All-Weather SAR + InSAR Copilot" in resp.text
    assert "deck.gl" in resp.text

    asset_match = re.search(r'src="(/assets/[^"]+\.js)"', resp.text)
    if asset_match:
        asset_resp = api_client.get(asset_match.group(1))
        assert asset_resp.status_code == 200


def test_end_to_end_export_preserves_timeseries_and_telemetry(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/v1/insar/jobs",
        json={
            "aoi_name": "e2e_audit_aoi",
            "bbox": {"min_lon": 78.47, "min_lat": 30.37, "max_lon": 78.49, "max_lat": 30.39},
            "date_range": {"start_date": "2026-01-01", "end_date": "2026-05-01"},
            "backend": "synthetic",
        },
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    # Wait briefly for local ThreadPool completion
    import time

    for _ in range(25):
        st = api_client.get(f"/api/v1/insar/jobs/{job_id}").json()
        if st["status"] == "completed":
            break
        time.sleep(0.1)
    assert st["status"] == "completed"

    fc_resp = api_client.get("/api/v1/lake/export-geojson?dataset=e2e_audit_aoi_insar.parquet")
    assert fc_resp.status_code == 200
    features = fc_resp.json()["features"]
    assert len(features) > 0
    first_props = features[0]["properties"]
    assert "displacement_series_mm" in first_props
    assert isinstance(first_props["displacement_series_mm"], list)
    assert "changepoints" in first_props

    usage_resp = api_client.get("/api/v1/admin/usage")
    assert usage_resp.status_code == 200
    assert usage_resp.json()["default"]["insar_jobs"] >= 1

    audit_resp = api_client.get("/api/v1/admin/audit-logs")
    assert audit_resp.status_code == 200
    assert any(item["action"] == "insar.job_submitted" for item in audit_resp.json())
