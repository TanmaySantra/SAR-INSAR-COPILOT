"""DuckDB Spatial + GeoParquet query store for InSAR PS points and asset polygons."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import duckdb
import geopandas as gpd
import pandas as pd
from shapely import wkt as shapely_wkt
from shapely.geometry import Point

from sar_copilot.utils.geo import rows_to_geojson_feature_collection, validate_bbox

logger = logging.getLogger(__name__)


class SpatialLake:
    """Manages and queries InSAR GeoParquet tables & asset polygons using DuckDB Spatial."""

    def __init__(self, parquet_dir: Path) -> None:
        self.parquet_dir = parquet_dir
        self.parquet_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _connect(load_spatial: bool = True) -> tuple[duckdb.DuckDBPyConnection, bool]:
        """Create an in-memory DuckDB connection and optionally load the spatial extension."""
        con = duckdb.connect(database=":memory:")
        spatial_ready = False
        if load_spatial:
            try:
                con.execute("LOAD spatial;")
                spatial_ready = True
            except duckdb.Error:
                try:
                    con.execute("INSTALL spatial; LOAD spatial;")
                    spatial_ready = True
                except duckdb.Error as exc:
                    logger.warning(
                        "DuckDB spatial extension unavailable (%s); using Shapely fallback.",
                        exc,
                    )
        return con, spatial_ready

    def write_insar_points(
        self,
        records: list[dict[str, Any]] | pd.DataFrame,
        filename: str = "demo_insar.parquet",
    ) -> Path:
        """Write InSAR persistent scatterer records to a GeoParquet file."""
        target = self.parquet_dir / filename
        df = pd.DataFrame(records) if isinstance(records, list) else records.copy()
        if df.empty:
            raise ValueError("Cannot write empty InSAR points table.")

        geometry = [
            Point(float(lon), float(lat))
            for lon, lat in zip(df["lon"], df["lat"], strict=True)
        ]
        gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
        gdf.to_parquet(target, index=False)
        return target

    def write_infrastructure_assets(
        self,
        records: list[dict[str, Any]],
        filename: str = "demo_assets.parquet",
    ) -> Path:
        """Write infrastructure asset polygons (dams, tunnels, bridges, mines) to GeoParquet."""
        target = self.parquet_dir / filename
        if not records:
            raise ValueError("Cannot write empty infrastructure assets table.")

        rows: list[dict[str, Any]] = []
        geoms = []
        for rec in records:
            row = dict(rec)
            geom = row.pop("geometry", None)
            if geom is None and "geometry_wkt" in row:
                geom = shapely_wkt.loads(str(row["geometry_wkt"]))
            elif isinstance(geom, str):
                geom = shapely_wkt.loads(geom)
            if geom is None:
                raise ValueError(f"Asset record {row.get('asset_id')} missing geometry.")
            row["geometry_wkt"] = geom.wkt
            rows.append(row)
            geoms.append(geom)

        gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")
        gdf.to_parquet(target, index=False)
        return target

    def write_sample_insar_points(self, filename: str = "demo_insar.parquet") -> Path:
        """Create a small sample InSAR deformation GeoParquet table for local testing."""
        return self.write_insar_points(
            [
                {
                    "point_id": "ps_001",
                    "lat": 28.6139,
                    "lon": 77.2090,
                    "velocity_mm_yr": -14.2,
                    "coherence": 0.89,
                    "aoi_name": "delhi_metro_corridor",
                },
                {
                    "point_id": "ps_002",
                    "lat": 28.6145,
                    "lon": 77.2102,
                    "velocity_mm_yr": -1.3,
                    "coherence": 0.92,
                    "aoi_name": "delhi_metro_corridor",
                },
                {
                    "point_id": "ps_003",
                    "lat": 28.6151,
                    "lon": 77.2110,
                    "velocity_mm_yr": -19.8,
                    "coherence": 0.84,
                    "aoi_name": "delhi_metro_corridor",
                },
            ],
            filename=filename,
        )

    def query_high_risk_points(
        self,
        parquet_file: Path,
        max_velocity_mm_yr: float = -10.0,
        min_coherence: float = 0.45,
        bbox: tuple[float, float, float, float] | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Return coherent points subsiding faster than the threshold."""
        if not parquet_file.exists():
            return []

        where_clauses = ["velocity_mm_yr <= ?", "coherence >= ?"]
        params: list[Any] = [max_velocity_mm_yr, min_coherence]

        if bbox is not None:
            min_lon, min_lat, max_lon, max_lat = validate_bbox(bbox)
            where_clauses.append("lon BETWEEN ? AND ? AND lat BETWEEN ? AND ?")
            params.extend([min_lon, max_lon, min_lat, max_lat])

        params.append(limit)
        where_sql = " AND ".join(where_clauses)

        con, _ = self._connect(load_spatial=False)
        try:
            query = f"""
                SELECT point_id, lat, lon, velocity_mm_yr, coherence
                FROM read_parquet(?)
                WHERE {where_sql}
                ORDER BY velocity_mm_yr ASC
                LIMIT ?
            """
            rows = con.execute(query, [str(parquet_file), *params]).fetchall()
            cols = ["point_id", "lat", "lon", "velocity_mm_yr", "coherence"]
            return [dict(zip(cols, row, strict=True)) for row in rows]
        finally:
            con.close()

    def query_points_intersecting_assets(
        self,
        points_parquet: Path,
        assets_parquet: Path,
        *,
        asset_type: str | None = None,
        asset_name: str | None = None,
        max_velocity_mm_yr: float | None = None,
        min_coherence: float = 0.45,
        buffer_meters: float = 0.0,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Join InSAR points against infrastructure polygons using DuckDB Spatial."""
        if not points_parquet.exists() or not assets_parquet.exists():
            return []

        con, spatial_ready = self._connect(load_spatial=True)
        try:
            if spatial_ready:
                where_clauses = ["p.coherence >= ?"]
                params: list[Any] = [str(points_parquet), str(assets_parquet), min_coherence]

                if max_velocity_mm_yr is not None:
                    where_clauses.append("p.velocity_mm_yr <= ?")
                    params.append(max_velocity_mm_yr)
                if asset_type:
                    where_clauses.append("LOWER(a.asset_type) = LOWER(?)")
                    params.append(asset_type)
                if asset_name:
                    where_clauses.append("LOWER(a.asset_name) LIKE LOWER(?)")
                    params.append(f"%{asset_name}%")

                if buffer_meters > 0.0:
                    buffer_deg = buffer_meters / 111_320.0
                    spatial_pred = (
                        "ST_DWithin(ST_GeomFromText(a.geometry_wkt), ST_Point(p.lon, p.lat), ?)"
                    )
                    on_params = [buffer_deg]
                else:
                    spatial_pred = (
                        "ST_Intersects(ST_GeomFromText(a.geometry_wkt), ST_Point(p.lon, p.lat))"
                    )
                    on_params = []

                params.append(limit)
                where_sql = " AND ".join(where_clauses)

                query = f"""
                    SELECT
                        p.point_id,
                        p.lat,
                        p.lon,
                        p.velocity_mm_yr,
                        p.coherence,
                        a.asset_id,
                        a.asset_name,
                        a.asset_type
                    FROM read_parquet(?) AS p
                    JOIN read_parquet(?) AS a
                      ON {spatial_pred}
                    WHERE {where_sql}
                    ORDER BY p.velocity_mm_yr ASC
                    LIMIT ?
                """
                exec_params = [
                    str(points_parquet),
                    str(assets_parquet),
                    *on_params,
                    *params[2:],
                ]
                rows = con.execute(query, exec_params).fetchall()
                cols = [
                    "point_id",
                    "lat",
                    "lon",
                    "velocity_mm_yr",
                    "coherence",
                    "asset_id",
                    "asset_name",
                    "asset_type",
                ]
                return [dict(zip(cols, row, strict=True)) for row in rows]
        finally:
            con.close()

        # Pure-Shapely fallback if DuckDB spatial extension cannot load offline.
        return self._intersect_shapely_fallback(
            points_parquet=points_parquet,
            assets_parquet=assets_parquet,
            asset_type=asset_type,
            asset_name=asset_name,
            max_velocity_mm_yr=max_velocity_mm_yr,
            min_coherence=min_coherence,
            buffer_meters=buffer_meters,
            limit=limit,
        )

    @staticmethod
    def _intersect_shapely_fallback(
        *,
        points_parquet: Path,
        assets_parquet: Path,
        asset_type: str | None,
        asset_name: str | None,
        max_velocity_mm_yr: float | None,
        min_coherence: float,
        buffer_meters: float,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Fallback polygon intersection using GeoPandas/Shapely."""
        pts = gpd.read_parquet(points_parquet)
        assets = gpd.read_parquet(assets_parquet)

        pts = pts[pts["coherence"] >= min_coherence]
        if max_velocity_mm_yr is not None:
            pts = pts[pts["velocity_mm_yr"] <= max_velocity_mm_yr]
        if asset_type:
            assets = assets[assets["asset_type"].str.lower() == asset_type.lower()]
        if asset_name:
            assets = assets[
                assets["asset_name"].str.lower().str.contains(asset_name.lower(), na=False)
            ]
        if pts.empty or assets.empty:
            return []

        if buffer_meters > 0.0:
            assets = assets.copy()
            assets["geometry"] = assets.geometry.buffer(buffer_meters / 111_320.0)

        joined = gpd.sjoin(pts, assets, how="inner", predicate="intersects")
        joined = joined.sort_values("velocity_mm_yr", ascending=True).head(limit)
        return [
            {
                "point_id": row["point_id"],
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "velocity_mm_yr": float(row["velocity_mm_yr"]),
                "coherence": float(row["coherence"]),
                "asset_id": row["asset_id"],
                "asset_name": row["asset_name"],
                "asset_type": row["asset_type"],
            }
            for _, row in joined.iterrows()
        ]

    def export_geojson(
        self,
        parquet_file: Path,
        *,
        max_velocity_mm_yr: float | None = None,
        min_coherence: float = 0.0,
        bbox: tuple[float, float, float, float] | None = None,
        limit: int = 5000,
    ) -> dict[str, Any]:
        """Export filtered InSAR points from GeoParquet as a GeoJSON FeatureCollection."""
        if not parquet_file.exists():
            return {"type": "FeatureCollection", "features": []}

        where_clauses = ["coherence >= ?"]
        params: list[Any] = [str(parquet_file), min_coherence]

        if max_velocity_mm_yr is not None:
            where_clauses.append("velocity_mm_yr <= ?")
            params.append(max_velocity_mm_yr)
        if bbox is not None:
            min_lon, min_lat, max_lon, max_lat = validate_bbox(bbox)
            where_clauses.append("lon BETWEEN ? AND ? AND lat BETWEEN ? AND ?")
            params.extend([min_lon, max_lon, min_lat, max_lat])

        params.append(limit)
        where_sql = " AND ".join(where_clauses)

        con, _ = self._connect(load_spatial=False)
        try:
            query = f"""
                SELECT point_id, lat, lon, velocity_mm_yr, coherence
                FROM read_parquet(?)
                WHERE {where_sql}
                ORDER BY velocity_mm_yr ASC
                LIMIT ?
            """
            rows = con.execute(query, params).fetchall()
            cols = ["point_id", "lat", "lon", "velocity_mm_yr", "coherence"]
            records = [dict(zip(cols, row, strict=True)) for row in rows]
        finally:
            con.close()

        return rows_to_geojson_feature_collection(records, id_key="point_id")
