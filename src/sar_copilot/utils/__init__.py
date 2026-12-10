"""Shared geospatial utilities (COG I/O and CRS/GeoJSON helpers)."""

from sar_copilot.utils.cog import build_titiler_urls, validate_cog, write_cog
from sar_copilot.utils.geo import (
    estimate_utm_crs,
    geodataframe_to_feature_collection,
    normalize_crs,
    rows_to_geojson_feature_collection,
    validate_bbox,
)

__all__ = [
    "build_titiler_urls",
    "estimate_utm_crs",
    "geodataframe_to_feature_collection",
    "normalize_crs",
    "rows_to_geojson_feature_collection",
    "validate_bbox",
    "validate_cog",
    "write_cog",
]
