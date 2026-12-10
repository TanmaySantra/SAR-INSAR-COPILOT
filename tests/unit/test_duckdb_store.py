"""Unit tests for DuckDB Spatial + GeoParquet SpatialLake."""

from __future__ import annotations

from pathlib import Path

from sar_copilot.pipelines.lake.duckdb_store import SpatialLake
from scripts.seed_demo_lake import seed_demo_lake


def test_spatial_lake_high_risk_and_bbox_queries(tmp_path: Path) -> None:
    points_path, _ = seed_demo_lake(tmp_path)
    lake = SpatialLake(tmp_path)

    # All coherent points <= -10 mm/yr across demo dataset
    alerts = lake.query_high_risk_points(points_path, max_velocity_mm_yr=-10.0, min_coherence=0.45)
    ids = [row["point_id"] for row in alerts]
    assert "ps_dam_001" in ids
    assert "ps_metro_003" in ids
    assert "ps_mine_001" in ids
    # Low coherence noisy point must be excluded
    assert "ps_dam_noisy" not in ids
    # Stable points (> -10 mm/yr) must be excluded
    assert "ps_dam_003" not in ids

    # BBox scoped to Delhi Metro corridor
    delhi_alerts = lake.query_high_risk_points(
        points_path,
        max_velocity_mm_yr=-10.0,
        min_coherence=0.45,
        bbox=(77.20, 28.61, 77.22, 28.62),
    )
    assert [row["point_id"] for row in delhi_alerts] == ["ps_metro_003", "ps_metro_001"]


def test_spatial_lake_asset_polygon_intersection(tmp_path: Path) -> None:
    points_path, assets_path = seed_demo_lake(tmp_path)
    lake = SpatialLake(tmp_path)

    dam_hits = lake.query_points_intersecting_assets(
        points_parquet=points_path,
        assets_parquet=assets_path,
        asset_name="Dam A",
        max_velocity_mm_yr=-10.0,
        min_coherence=0.45,
    )
    assert [r["point_id"] for r in dam_hits] == ["ps_dam_001", "ps_dam_002"]
    assert all(r["asset_type"] == "dam" for r in dam_hits)

    # Proximity buffer query around tunnel asset
    tunnel_hits = lake.query_points_intersecting_assets(
        points_parquet=points_path,
        assets_parquet=assets_path,
        asset_type="tunnel",
        max_velocity_mm_yr=-10.0,
        min_coherence=0.45,
        buffer_meters=50.0,
    )
    assert [r["point_id"] for r in tunnel_hits] == ["ps_metro_003", "ps_metro_001"]


def test_spatial_lake_export_geojson(tmp_path: Path) -> None:
    points_path, _ = seed_demo_lake(tmp_path)
    lake = SpatialLake(tmp_path)

    fc = lake.export_geojson(points_path, max_velocity_mm_yr=-15.0, min_coherence=0.45)
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 4
    assert all(feat["geometry"]["type"] == "Point" for feat in fc["features"])
    assert all(feat["properties"]["velocity_mm_yr"] <= -15.0 for feat in fc["features"])
