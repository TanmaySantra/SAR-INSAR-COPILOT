"""Unit tests for geospatial CRS/bbox/GeoJSON and COG utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rasterio.transform import from_origin

from sar_copilot.core.exceptions import ValidationDomainError
from sar_copilot.utils.cog import build_titiler_urls, validate_cog, write_cog
from sar_copilot.utils.geo import (
    estimate_utm_crs,
    normalize_crs,
    rows_to_geojson_feature_collection,
    validate_bbox,
)


def test_validate_bbox_accepts_valid_and_rejects_invalid() -> None:
    assert validate_bbox((77.1, 28.5, 77.3, 28.7)) == (77.1, 28.5, 77.3, 28.7)

    with pytest.raises(ValidationDomainError, match="Longitude"):
        validate_bbox((78.0, 28.5, 77.0, 28.7))

    with pytest.raises(ValidationDomainError, match="Latitude"):
        validate_bbox((77.1, -95.0, 77.3, 28.7))


def test_estimate_utm_and_normalize_crs() -> None:
    assert estimate_utm_crs((77.1, 28.5, 77.3, 28.7)) == "EPSG:32643"
    assert estimate_utm_crs((151.0, -34.0, 151.3, -33.7)) == "EPSG:32756"
    assert normalize_crs(4326) == "EPSG:4326"
    assert normalize_crs("epsg:32643") == "EPSG:32643"


def test_rows_to_geojson_feature_collection_points_and_wkt() -> None:
    point_fc = rows_to_geojson_feature_collection(
        [{"point_id": "ps_1", "lat": 28.6, "lon": 77.2, "velocity_mm_yr": -12.0}]
    )
    assert point_fc["type"] == "FeatureCollection"
    assert len(point_fc["features"]) == 1
    assert point_fc["features"][0]["geometry"]["type"] == "Point"
    assert point_fc["features"][0]["id"] == "ps_1"

    wkt_poly = "POLYGON ((78 30, 78.1 30, 78.1 30.1, 78 30.1, 78 30))"
    poly_fc = rows_to_geojson_feature_collection(
        [{"asset_id": "dam_1", "geometry_wkt": wkt_poly}],
        geometry_wkt_key="geometry_wkt",
        id_key="asset_id",
    )
    assert poly_fc["features"][0]["geometry"]["type"] == "Polygon"
    assert poly_fc["features"][0]["id"] == "dam_1"


def test_write_and_validate_cog_and_titiler_urls(tmp_path: Path) -> None:
    cog_dir = tmp_path / "cogs"
    out = cog_dir / "sample.tif"
    arr = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    path, is_valid = write_cog(
        arr,
        crs="EPSG:32643",
        transform=from_origin(715000.0, 3167000.0, 10.0, 10.0),
        output_path=out,
        nodata=-9999.0,
        descriptions=("change_probability",),
    )
    assert path.exists()
    assert is_valid is True
    valid_check, errors = validate_cog(path)
    assert valid_check is True, errors

    urls = build_titiler_urls(path, titiler_url="http://localhost:8080", cog_dir=cog_dir)
    assert urls["cog_url_param"] == "/data/cogs/sample.tif"
    assert "tilejson.json" in urls["tilejson_url"]
