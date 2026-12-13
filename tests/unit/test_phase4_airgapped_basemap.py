"""Unit & integration tests for air-gapped basemap, strict production CORS, and TLS cert gen."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sar_copilot.core.config import get_settings
from scripts.gen_dev_certs import generate_self_signed_certs


def test_offline_basemap_style_and_png_tiles(api_client: TestClient) -> None:
    style = api_client.get("/api/v1/basemap/style.json")
    assert style.status_code == 200
    body = style.json()
    assert body["version"] == 8
    assert "offline-raster" in body["sources"]
    assert "graticule" in body["sources"]
    tile_template = body["sources"]["offline-raster"]["tiles"][0]
    assert "/api/v1/basemap/tiles/" in tile_template

    tile_resp = api_client.get("/api/v1/basemap/tiles/12/2939/1680.png")
    assert tile_resp.status_code == 200
    assert tile_resp.headers["content-type"] == "image/png"
    assert tile_resp.content.startswith(b"\x89PNG")

    assert "terrain-dem" in body["sources"]
    terrain_resp = api_client.get("/api/v1/basemap/terrain/12/2939/1680.png")
    assert terrain_resp.status_code == 200
    assert terrain_resp.headers["content-type"] == "image/png"
    assert terrain_resp.content.startswith(b"\x89PNG")


def test_production_cors_tightens_default_and_tls_certs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.cors_origins != ["*"]
        assert "https://localhost" in settings.cors_origins
    finally:
        get_settings.cache_clear()

    crt, key = generate_self_signed_certs(tmp_path / "certs")
    assert crt.exists()
    assert key.exists()
    assert b"BEGIN CERTIFICATE" in crt.read_bytes()
    assert b"BEGIN RSA PRIVATE KEY" in key.read_bytes()
