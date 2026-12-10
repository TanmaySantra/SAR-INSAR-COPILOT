"""Seed realistic demo InSAR persistent scatterer & infrastructure asset GeoParquet files."""

from __future__ import annotations

from pathlib import Path

from shapely.geometry import Polygon

from sar_copilot.core.config import get_settings
from sar_copilot.pipelines.lake.duckdb_store import SpatialLake


def seed_demo_lake(geoparquet_dir: Path | None = None) -> tuple[Path, Path]:
    """Generate sample InSAR velocity points and infrastructure polygons in GeoParquet."""
    target_dir = geoparquet_dir or get_settings().geoparquet_dir
    lake = SpatialLake(target_dir)

    assets = [
        {
            "asset_id": "asset_dam_a",
            "asset_name": "Dam A Crest Embankment",
            "asset_type": "dam",
            "geometry": Polygon(
                [
                    (78.4750, 30.3750),
                    (78.4850, 30.3750),
                    (78.4850, 30.3820),
                    (78.4750, 30.3820),
                ]
            ),
        },
        {
            "asset_id": "asset_metro_corridor",
            "asset_name": "Delhi Metro Underground Corridor",
            "asset_type": "tunnel",
            "geometry": Polygon(
                [
                    (77.2070, 28.6120),
                    (77.2140, 28.6120),
                    (77.2140, 28.6170),
                    (77.2070, 28.6170),
                ]
            ),
        },
        {
            "asset_id": "asset_mine_north",
            "asset_name": "North Pit Haulage Bench",
            "asset_type": "mine_slope",
            "geometry": Polygon(
                [
                    (85.1100, 23.7400),
                    (85.1200, 23.7400),
                    (85.1200, 23.7480),
                    (85.1100, 23.7480),
                ]
            ),
        },
    ]

    points = [
        # Inside Dam A Crest Embankment
        {
            "point_id": "ps_dam_001",
            "lat": 30.3785,
            "lon": 78.4795,
            "velocity_mm_yr": -18.4,
            "coherence": 0.91,
            "aoi_name": "dam_a_monitoring",
        },
        {
            "point_id": "ps_dam_002",
            "lat": 30.3792,
            "lon": 78.4810,
            "velocity_mm_yr": -12.7,
            "coherence": 0.87,
            "aoi_name": "dam_a_monitoring",
        },
        {
            "point_id": "ps_dam_003",
            "lat": 30.3770,
            "lon": 78.4775,
            "velocity_mm_yr": -2.1,
            "coherence": 0.94,
            "aoi_name": "dam_a_monitoring",
        },
        # Low coherence point inside Dam A (should be filtered out when coherence >= 0.45)
        {
            "point_id": "ps_dam_noisy",
            "lat": 30.3780,
            "lon": 78.4820,
            "velocity_mm_yr": -35.0,
            "coherence": 0.22,
            "aoi_name": "dam_a_monitoring",
        },
        # Inside Delhi Metro Underground Corridor
        {
            "point_id": "ps_metro_001",
            "lat": 28.6139,
            "lon": 77.2090,
            "velocity_mm_yr": -14.2,
            "coherence": 0.89,
            "aoi_name": "delhi_metro_corridor",
        },
        {
            "point_id": "ps_metro_002",
            "lat": 28.6145,
            "lon": 77.2102,
            "velocity_mm_yr": -1.3,
            "coherence": 0.92,
            "aoi_name": "delhi_metro_corridor",
        },
        {
            "point_id": "ps_metro_003",
            "lat": 28.6151,
            "lon": 77.2110,
            "velocity_mm_yr": -19.8,
            "coherence": 0.84,
            "aoi_name": "delhi_metro_corridor",
        },
        # Inside North Pit Haulage Bench
        {
            "point_id": "ps_mine_001",
            "lat": 23.7440,
            "lon": 85.1150,
            "velocity_mm_yr": -27.5,
            "coherence": 0.78,
            "aoi_name": "mine_north_bench",
        },
        # Outside all asset polygons (peri-urban groundwater extraction)
        {
            "point_id": "ps_bg_001",
            "lat": 28.6500,
            "lon": 77.2500,
            "velocity_mm_yr": -22.1,
            "coherence": 0.81,
            "aoi_name": "delhi_ncr_regional",
        },
    ]

    points_path = lake.write_insar_points(points, filename="demo_insar.parquet")
    assets_path = lake.write_infrastructure_assets(assets, filename="demo_assets.parquet")
    return points_path, assets_path


if __name__ == "__main__":
    pts_path, assets_path = seed_demo_lake()
    print(f"Seeded InSAR points: {pts_path}")
    print(f"Seeded asset polygons: {assets_path}")
