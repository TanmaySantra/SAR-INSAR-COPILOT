"""CRS normalization, bounding-box validation, and GeoJSON builders."""

from __future__ import annotations

from typing import Any

import numpy as np
from pyproj import CRS
from shapely import wkt as shapely_wkt
from shapely.geometry import Point, mapping

from sar_copilot.core.exceptions import ValidationDomainError


def _to_json_safe(value: Any) -> Any:
    """Recursively normalize NumPy arrays and scalars into JSON-safe primitives."""
    if isinstance(value, np.ndarray):
        return [_to_json_safe(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, list):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    return value


def validate_bbox(bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Validate a WGS84 bounding box (min_lon, min_lat, max_lon, max_lat)."""
    if len(bbox) != 4:
        raise ValidationDomainError("Bounding box must contain 4 coordinates.")
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox)
    if not (-180.0 <= min_lon < max_lon <= 180.0):
        raise ValidationDomainError(
            "Longitude bounds must satisfy -180 <= min_lon < max_lon <= 180.",
            details={"bbox": bbox},
        )
    if not (-90.0 <= min_lat < max_lat <= 90.0):
        raise ValidationDomainError(
            "Latitude bounds must satisfy -90 <= min_lat < max_lat <= 90.",
            details={"bbox": bbox},
        )
    return (min_lon, min_lat, max_lon, max_lat)


def estimate_utm_crs(bbox: tuple[float, float, float, float]) -> str:
    """Estimate WGS84 UTM EPSG code from a WGS84 (min_lon, min_lat, max_lon, max_lat) bbox."""
    min_lon, min_lat, max_lon, max_lat = validate_bbox(bbox)
    center_lon = (min_lon + max_lon) / 2.0
    center_lat = (min_lat + max_lat) / 2.0
    zone = int((center_lon + 180.0) / 6.0) + 1
    zone = max(1, min(60, zone))
    prefix = 326 if center_lat >= 0.0 else 327
    return f"EPSG:{prefix}{zone:02d}"


def normalize_crs(crs_input: str | int | Any) -> str:
    """Normalize an EPSG integer, string, or pyproj/rasterio CRS to canonical 'EPSG:XXXX' or WKT."""
    if isinstance(crs_input, int):
        return f"EPSG:{crs_input}"
    parsed = CRS.from_user_input(crs_input)
    epsg = parsed.to_epsg()
    return f"EPSG:{epsg}" if epsg is not None else parsed.to_wkt()


def rows_to_geojson_feature_collection(
    rows: list[dict[str, Any]],
    *,
    lat_key: str = "lat",
    lon_key: str = "lon",
    geometry_wkt_key: str | None = None,
    id_key: str | None = "point_id",
) -> dict[str, Any]:
    """Serialize tabular spatial rows into a GeoJSON FeatureCollection."""
    features: list[dict[str, Any]] = []
    for row in rows:
        props = {k: _to_json_safe(v) for k, v in row.items()}
        geom_dict: dict[str, Any] | None = None

        if geometry_wkt_key and geometry_wkt_key in props and props[geometry_wkt_key]:
            wkt_val = props.pop(geometry_wkt_key)
            geom_dict = mapping(shapely_wkt.loads(str(wkt_val)))
        elif lat_key in props and lon_key in props:
            lat = float(props[lat_key])
            lon = float(props[lon_key])
            geom_dict = mapping(Point(lon, lat))

        if geom_dict is None:
            continue

        feature: dict[str, Any] = {
            "type": "Feature",
            "geometry": geom_dict,
            "properties": props,
        }
        if id_key and id_key in props:
            feature["id"] = props[id_key]
        features.append(feature)

    return {"type": "FeatureCollection", "features": features}


def geodataframe_to_feature_collection(gdf: Any) -> dict[str, Any]:
    """Convert a GeoPandas GeoDataFrame into a GeoJSON FeatureCollection dict."""
    return dict(gdf.__geo_interface__)
