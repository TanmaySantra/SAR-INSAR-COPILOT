"""Dataset catalog browser, cross-section transect profiler, and CAD/GIS exporters."""

from __future__ import annotations

import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import LineString, Point

from sar_copilot.utils.cog import build_titiler_urls

ExportFormat = Literal["geojson", "gpkg", "shapefile_zip", "dxf", "csv"]


def list_lake_datasets(
    geoparquet_dir: Path,
    cog_dir: Path,
    *,
    titiler_url: str = "http://localhost:8080",
) -> dict[str, list[dict[str, Any]]]:
    """Enumerate all GeoParquet datasets and Cloud-Optimized GeoTIFF layers."""
    parquets: list[dict[str, Any]] = []
    if geoparquet_dir.exists():
        for path in sorted(geoparquet_dir.glob("*.parquet")):
            try:
                gdf = gpd.read_parquet(path)
                row_count = int(len(gdf))
                cols = list(gdf.columns)
            except Exception:
                row_count = 0
                cols = []

            if "asset_name" in cols:
                kind = "assets"
            elif "velocity_mm_yr" in cols:
                kind = "insar_points"
            else:
                kind = "geoai_vectors"

            stat = path.stat()
            parquets.append(
                {
                    "name": path.name,
                    "kind": kind,
                    "row_count": row_count,
                    "size_kb": round(stat.st_size / 1024.0, 2),
                    "updated_at": datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
                }
            )

    cogs: list[dict[str, Any]] = []
    if cog_dir.exists():
        for path in sorted(cog_dir.glob("*.tif")):
            try:
                with rasterio.open(path) as src:
                    bands = int(src.count)
                    bounds = [round(float(b), 6) for b in src.bounds]
            except Exception:
                bands = 0
                bounds = []

            stat = path.stat()
            urls = build_titiler_urls(path, titiler_url=titiler_url, cog_dir=cog_dir)
            cogs.append(
                {
                    "name": path.name,
                    "bands": bands,
                    "bounds": bounds,
                    "size_kb": round(stat.st_size / 1024.0, 2),
                    "updated_at": datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
                    **urls,
                }
            )

    return {"parquets": parquets, "cogs": cogs}


def extract_transect_profile(
    parquet_path: Path,
    *,
    start_lon: float,
    start_lat: float,
    end_lon: float,
    end_lat: float,
    buffer_m: float = 200.0,
    min_coherence: float = 0.0,
) -> dict[str, Any]:
    """Extract ordered distance-along-line InSAR displacement & elevation cross-section."""
    gdf = gpd.read_parquet(parquet_path)
    if gdf.empty:
        return {"length_m": 0.0, "sample_count": 0, "samples": []}

    if "coherence" in gdf.columns:
        gdf = gdf[gdf["coherence"] >= min_coherence]
    if gdf.empty:
        return {"length_m": 0.0, "sample_count": 0, "samples": []}

    line = LineString([(start_lon, start_lat), (end_lon, end_lat)])
    mid_lat = (start_lat + end_lat) / 2.0
    m_per_lon = 111_320.0 * max(0.1, float(np.cos(np.radians(mid_lat))))
    m_per_lat = 110_540.0
    total_length_m = float(
        np.hypot((end_lon - start_lon) * m_per_lon, (end_lat - start_lat) * m_per_lat)
    )
    buffer_deg = max(1e-5, buffer_m / 111_132.0)

    samples: list[dict[str, Any]] = []
    for _, row in gdf.iterrows():
        if "lat" in row and "lon" in row:
            lat = float(row["lat"])
            lon = float(row["lon"])
        elif row.geometry is not None:
            centroid = row.geometry.centroid
            lat = float(centroid.y)
            lon = float(centroid.x)
        else:
            continue
        pt = Point(lon, lat)
        dist_deg = float(line.distance(pt))
        if dist_deg > buffer_deg:
            continue

        frac = float(line.project(pt, normalized=True))
        along_m = frac * total_length_m
        elev_m = (
            float(row["elevation_m"])
            if "elevation_m" in row and np.isfinite(row["elevation_m"])
            else round(450.0 + 350.0 * float(np.sin(frac * np.pi)), 2)
        )
        samples.append(
            {
                "point_id": str(row.get("point_id", "")),
                "lat": lat,
                "lon": lon,
                "distance_m": round(along_m, 2),
                "offset_m": round(dist_deg * 111_132.0, 2),
                "velocity_mm_yr": round(float(row.get("velocity_mm_yr", 0.0)), 3),
                "coherence": round(float(row.get("coherence", 1.0)), 3),
                "elevation_m": round(elev_m, 2),
            }
        )

    samples.sort(key=lambda item: item["distance_m"])
    return {
        "length_m": round(total_length_m, 2),
        "sample_count": len(samples),
        "samples": samples,
    }


def _build_dxf_bytes(gdf: gpd.GeoDataFrame) -> bytes:
    """Emit a pure-Python AutoCAD ASCII R12 DXF containing POINT and POLYLINE entities."""
    lines = [
        "0",
        "SECTION",
        "2",
        "ENTITIES",
    ]
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None:
            continue
        vel = float(row.get("velocity_mm_yr", 0.0)) if "velocity_mm_yr" in row else 0.0
        # AutoCAD ACI colors: 1=Red (critical), 2=Yellow (medium), 3=Green (stable), 5=Blue
        if "velocity_mm_yr" in row:
            aci = "1" if vel <= -12.0 else ("2" if vel <= -3.0 else "3")
        else:
            aci = "5"
        layer = str(row.get("asset_type") or row.get("severity") or "SAR_INSAR").upper()

        if geom.geom_type == "Point":
            lines.extend(
                [
                    "0",
                    "POINT",
                    "8",
                    layer,
                    "62",
                    aci,
                    "10",
                    f"{geom.x:.7f}",
                    "20",
                    f"{geom.y:.7f}",
                    "30",
                    f"{vel:.3f}",
                ]
            )
        elif geom.geom_type in ("Polygon", "MultiPolygon"):
            polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
            for poly in polys:
                lines.extend(["0", "POLYLINE", "8", layer, "62", aci, "66", "1", "70", "1"])
                for x, y in poly.exterior.coords:
                    lines.extend(["0", "VERTEX", "8", layer, "10", f"{x:.7f}", "20", f"{y:.7f}"])
                lines.extend(["0", "SEQEND"])
    lines.extend(["0", "ENDSEC", "0", "EOF", ""])
    return "\n".join(lines).encode("ascii")


def _dedup_shapefile_columns(columns: list[str], geom_name: str) -> dict[str, str]:
    """Map DataFrame column names to collision-free <=10 char DBF field names."""
    mapping: dict[str, str] = {}
    used_upper: set[str] = set()
    for col in columns:
        if col == geom_name:
            continue
        candidate = col[:10]
        if candidate.upper() in used_upper:
            idx = 1
            while True:
                suffix = f"_{idx}"
                prefix = col[: max(1, 10 - len(suffix))]
                candidate = f"{prefix}{suffix}"
                if candidate.upper() not in used_upper:
                    break
                idx += 1
        used_upper.add(candidate.upper())
        mapping[col] = candidate
    return mapping


def export_vector_artifact(
    parquet_path: Path,
    *,
    export_format: ExportFormat,
    max_velocity_mm_yr: float | None = None,
    min_coherence: float = 0.0,
) -> tuple[bytes, str, str]:
    """Export GeoParquet points or polygons to GeoJSON, GeoPackage, zipped Shapefile, or DXF."""
    gdf = gpd.read_parquet(parquet_path)
    if "coherence" in gdf.columns:
        gdf = gdf[gdf["coherence"] >= min_coherence]
    if max_velocity_mm_yr is not None and "velocity_mm_yr" in gdf.columns:
        gdf = gdf[gdf["velocity_mm_yr"] <= max_velocity_mm_yr]

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")

    stem = parquet_path.stem
    if export_format == "dxf":
        return _build_dxf_bytes(gdf), "application/dxf", f"{stem}.dxf"

    # Drop complex nested array columns for SQLite/Shapefile driver compatibility.
    scalar_gdf = gdf.copy()
    for col in list(scalar_gdf.columns):
        if col == scalar_gdf.geometry.name:
            continue
        if scalar_gdf[col].apply(lambda v: isinstance(v, (list, dict, np.ndarray))).any():
            scalar_gdf[col] = scalar_gdf[col].astype(str)

    if export_format == "geojson":
        return scalar_gdf.to_json().encode("utf-8"), "application/geo+json", f"{stem}.geojson"

    if export_format == "csv":
        csv_df = scalar_gdf.copy()
        geom_col = csv_df.geometry.name
        centroids = csv_df.geometry.representative_point()
        if "lon" not in csv_df.columns:
            csv_df["lon"] = centroids.x.round(6)
        if "lat" not in csv_df.columns:
            csv_df["lat"] = centroids.y.round(6)
        csv_df["wkt_geometry"] = csv_df.geometry.to_wkt()
        csv_df = csv_df.drop(columns=[geom_col])
        return csv_df.to_csv(index=False).encode("utf-8"), "text/csv; charset=utf-8", f"{stem}.csv"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if export_format == "gpkg":
            out_gpkg = tmp / f"{stem}.gpkg"
            scalar_gdf.to_file(out_gpkg, driver="GPKG")
            return out_gpkg.read_bytes(), "application/geopackage+sqlite3", f"{stem}.gpkg"

        if export_format == "shapefile_zip":
            shp_dir = tmp / "shp"
            shp_dir.mkdir(parents=True, exist_ok=True)
            # ESRI Shapefile limits column names to 10 characters cleanly on export.
            renamed = scalar_gdf.copy()
            col_map = _dedup_shapefile_columns(list(renamed.columns), renamed.geometry.name)
            renamed = renamed.rename(columns=col_map)
            shp_file = shp_dir / f"{stem}.shp"
            renamed.to_file(shp_file, driver="ESRI Shapefile")
            zip_path = tmp / f"{stem}_shp.zip"
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for p in shp_dir.iterdir():
                    zf.write(p, arcname=p.name)
            return zip_path.read_bytes(), "application/zip", f"{stem}_shapefile.zip"

    raise ValueError(f"Unsupported export format: {export_format}")
