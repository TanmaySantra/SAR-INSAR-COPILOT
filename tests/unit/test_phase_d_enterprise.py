"""Unit & API tests for Phase D: Watchlists, Notifications, JWT RBAC, Metering, Storage."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from sar_copilot.core.config import Settings, get_settings
from sar_copilot.core.metering import UsageAuditLogger
from sar_copilot.core.security import create_access_token
from sar_copilot.core.storage import LocalStorageAdapter, S3StorageAdapter, get_storage_adapter
from sar_copilot.main import create_app
from sar_copilot.workers.notifications import build_alert_payload, dispatch_notification


def test_watchlists_and_notifications_lifecycle(api_client: TestClient) -> None:
    create_resp = api_client.post(
        "/api/v1/watchlists",
        json={
            "aoi_name": "tehri_watch",
            "bbox": {"min_lon": 78.47, "min_lat": 30.37, "max_lon": 78.49, "max_lat": 30.39},
            "revisit_days": 6,
            "notify_channels": ["slack", "teams", "webhook"],
            "webhook_url": "https://hooks.example.test/services/123",
            "dry_run_notifications": True,
        },
    )
    assert create_resp.status_code == 201
    wl = create_resp.json()
    wl_id = wl["watchlist_id"]

    list_resp = api_client.get("/api/v1/watchlists")
    assert list_resp.status_code == 200
    assert any(item["watchlist_id"] == wl_id for item in list_resp.json())

    run_resp = api_client.post(f"/api/v1/watchlists/{wl_id}/run")
    assert run_resp.status_code == 200
    run_body = run_resp.json()
    assert run_body["sbas_summary"]["status"] == "completed"
    assert len(run_body["notifications"]) == 3
    assert all(n["status"] == "dry_run" for n in run_body["notifications"])

    del_resp = api_client.delete(f"/api/v1/watchlists/{wl_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    slack_payload = build_alert_payload(
        channel="slack", aoi_name="DamA", critical_count=4, max_velocity_mm_yr=-22.5
    )
    assert "blocks" in slack_payload
    dry = dispatch_notification(
        channel="email",
        aoi_name="DamA",
        critical_count=4,
        max_velocity_mm_yr=-22.5,
        email_to="ops@heliware.test",
        dry_run=True,
    )
    assert dry["status"] == "dry_run"


def test_jwt_rbac_metering_and_audit_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("JWT_SECRET", "super-secret-jwt-key-with-sufficient-32-byte-length")
    monkeypatch.setenv("ENFORCE_RBAC", "true")
    monkeypatch.setenv("API_KEY", "bootstrap-admin-key")
    get_settings.cache_clear()

    try:
        app = create_app()
        with TestClient(app) as client:
            # Viewer role denied for admin token endpoint
            viewer_tok = create_access_token(
                user_id="u_view",
                tenant_id="tenant_a",
                role="viewer",
                secret="super-secret-jwt-key-with-sufficient-32-byte-length",
            )
            denied = client.post(
                "/api/v1/admin/token",
                headers={"Authorization": f"Bearer {viewer_tok}"},
                json={"user_id": "u2", "tenant_id": "tenant_a", "role": "analyst"},
            )
            assert denied.status_code == 401

            # Bootstrap admin key issues analyst JWT
            tok_resp = client.post(
                "/api/v1/admin/token",
                headers={"X-API-Key": "bootstrap-admin-key"},
                json={"user_id": "u_analyst", "tenant_id": "tenant_a", "role": "analyst"},
            )
            assert tok_resp.status_code == 200
            analyst_jwt = tok_resp.json()["access_token"]

            who = client.get(
                "/api/v1/admin/whoami",
                headers={"Authorization": f"Bearer {analyst_jwt}"},
            )
            assert who.status_code == 200
            assert who.json()["tenant_id"] == "tenant_a"
            assert who.json()["role"] == "analyst"

            meter = UsageAuditLogger(tmp_path / "audit")
            meter.record_event(
                tenant_id="tenant_a",
                user_id="u_analyst",
                action="insar.job",
                km2_processed=12.5,
                insar_jobs=1,
            )
            usage = client.get(
                "/api/v1/admin/usage",
                headers={"Authorization": f"Bearer {analyst_jwt}"},
            )
            assert usage.status_code == 200
            assert usage.json()["tenant_a"]["insar_jobs"] == 1
    finally:
        get_settings.cache_clear()


def test_storage_adapter_local_and_s3_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample = tmp_path / "demo.tif"
    sample.write_bytes(b"COGDATA")

    local_adapter = get_storage_adapter(Settings(data_dir=tmp_path, storage_backend="local"))
    assert isinstance(local_adapter, LocalStorageAdapter)
    uri = local_adapter.publish_file(sample, "cogs/demo.tif")
    assert Path(uri).exists()
    assert local_adapter.object_exists("cogs/demo.tif")

    s3_settings = Settings(
        data_dir=tmp_path,
        storage_backend="s3",
        s3_bucket="sar-bucket",
        s3_endpoint_url="http://localhost:9000",
    )
    s3_adapter = get_storage_adapter(s3_settings)
    assert isinstance(s3_adapter, S3StorageAdapter)
    mock_client = MagicMock()
    monkeypatch.setattr(s3_adapter, "_client", lambda: mock_client)
    assert s3_adapter.publish_file(sample, "cogs/demo.tif") == "s3://sar-bucket/cogs/demo.tif"
    mock_client.upload_file.assert_called_once()
