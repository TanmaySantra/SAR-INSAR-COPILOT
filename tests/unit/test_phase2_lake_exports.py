"""Unit & API tests for dataset catalog, transect profiler, and DXF/GPKG/Shapefile exports."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from scripts.seed_demo_lake import seed_demo_lake


def test_lake_catalog_transect_and_multiformat_exports(api_client: TestClient) -> None:
    settings = api_client.app.state.settings
    seed_demo_lake(Path(settings.geoparquet_dir))

    cat = api_client.get("/api/v1/lake/datasets")
    assert cat.status_code == 200
    names = {p["name"] for p in cat.json()["parquets"]}
    assert "demo_insar.parquet" in names
    assert "demo_assets.parquet" in names

    transect = api_client.post(
        "/api/v1/lake/transect-profile",
        json={
            "dataset": "demo_insar.parquet",
            "start_lon": 78.470,
            "start_lat": 30.380,
            "end_lon": 78.490,
            "end_lat": 30.380,
            "buffer_m": 2000.0,
        },
    )
    assert transect.status_code == 200
    t_body = transect.json()
    assert t_body["length_m"] > 1000.0
    assert t_body["sample_count"] >= 1
    distances = [s["distance_m"] for s in t_body["samples"]]
    assert distances == sorted(distances)

    dxf_resp = api_client.get("/api/v1/lake/export-format?dataset=demo_insar.parquet&format=dxf")
    assert dxf_resp.status_code == 200
    assert b"ENTITIES" in dxf_resp.content
    assert b"EOF" in dxf_resp.content

    csv_resp = api_client.get("/api/v1/lake/export-format?dataset=demo_insar.parquet&format=csv")
    assert csv_resp.status_code == 200
    assert b"velocity_mm_yr" in csv_resp.content
    assert b"wkt_geometry" in csv_resp.content

    gpkg_resp = api_client.get("/api/v1/lake/export-format?dataset=demo_insar.parquet&format=gpkg")
    assert gpkg_resp.status_code == 200
    assert gpkg_resp.content.startswith(b"SQLite format 3")

    shp_resp = api_client.get(
        "/api/v1/lake/export-format?dataset=demo_assets.parquet&format=shapefile_zip"
    )
    assert shp_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(shp_resp.content), "r") as zf:
        shp_names = zf.namelist()
        assert any(name.endswith(".shp") for name in shp_names)
        assert any(name.endswith(".prj") for name in shp_names)

    # Confirm polygon GeoParquet export & centroid transect fallback work without KeyError
    assets_geo = api_client.get("/api/v1/lake/export-geojson?dataset=demo_assets.parquet")
    assert assets_geo.status_code == 200
    assert len(assets_geo.json()["features"]) >= 1

    asset_transect = api_client.post(
        "/api/v1/lake/transect-profile",
        json={
            "dataset": "demo_assets.parquet",
            "start_lon": 78.470,
            "start_lat": 30.380,
            "end_lon": 78.490,
            "end_lat": 30.380,
            "buffer_m": 2500.0,
        },
    )
    assert asset_transect.status_code == 200
