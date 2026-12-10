"""Post-processing: vectorize change masks, filter by area/confidence, and refine with SAM-Geo."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask, shapes
from shapely.geometry import shape

from sar_copilot.utils.geo import estimate_utm_crs, geodataframe_to_feature_collection

logger = logging.getLogger(__name__)


def _refine_mask_with_sam_geo(
    mask: np.ndarray,
    reference_image_path: Path,
    checkpoint: str | None = None,
) -> np.ndarray:
    """Optionally refine binary mask boundaries with segment-geospatial (SamGeo)."""
    try:
        from samgeo import SamGeo
    except ImportError:
        logger.info("segment-geospatial not installed; skipping SAM-Geo refinement.")
        return mask

    try:
        sam = SamGeo(model_type="vit_b", checkpoint=checkpoint, automatic=False)
        sam.set_image(str(reference_image_path))
        ys, xs = np.where(mask == 1)
        if ys.size == 0:
            return mask
        # Use bounding box of detected change cluster as prompt for SamGeo refinement.
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        refined = sam.predict(box=bbox, return_results=True)
        if isinstance(refined, np.ndarray) and refined.shape == mask.shape:
            return (refined > 0).astype(np.uint8)
    except (RuntimeError, ValueError, OSError) as exc:
        logger.warning("SAM-Geo refinement failed (%s); keeping original mask.", exc)
    return mask


def vectorize_change_mask(
    cog_path: Path,
    *,
    task: str = "flood_change",
    min_area_m2: float = 100.0,
    min_confidence: float = 0.5,
    output_parquet_path: Path | None = None,
    refine_with_sam: bool = False,
    reference_image_path: Path | None = None,
) -> dict[str, Any]:
    """Convert change-mask COG into filtered WGS84 GeoJSON polygons and optional GeoParquet."""
    if not cog_path.exists():
        raise FileNotFoundError(f"Change COG not found: {cog_path}")

    with rasterio.open(cog_path) as src:
        prob_band = src.read(1).astype(np.float32)
        mask_band = src.read(2).astype(np.float32) if src.count >= 2 else (prob_band >= 0.5)
        if src.nodata is not None:
            valid = prob_band != src.nodata
            prob_band = np.where(valid, prob_band, 0.0)
            mask_band = np.where(valid, mask_band, 0.0)
        binary_mask = (mask_band >= 0.5).astype(np.uint8)
        transform = src.transform
        src_crs = src.crs
        height, width = binary_mask.shape

    if refine_with_sam and reference_image_path is not None and np.any(binary_mask):
        binary_mask = _refine_mask_with_sam_geo(binary_mask, reference_image_path)

    if not np.any(binary_mask):
        empty_fc = {"type": "FeatureCollection", "features": []}
        return {
            "feature_count": 0,
            "total_area_m2": 0.0,
            "output_parquet": None,
            "geojson": empty_fc,
        }

    records: list[dict[str, Any]] = []
    geoms = []
    idx = 0
    for geom_json, val in shapes(binary_mask, mask=(binary_mask == 1), transform=transform):
        if int(val) != 1:
            continue
        geom = shape(geom_json)
        if geom.is_empty:
            continue

        # Compute mean probability inside the polygon footprint.
        poly_mask = geometry_mask(
            [geom_json],
            out_shape=(height, width),
            transform=transform,
            invert=True,
        )
        mean_conf = float(np.mean(prob_band[poly_mask])) if np.any(poly_mask) else 0.0
        if mean_conf < min_confidence:
            continue

        idx += 1
        records.append(
            {
                "alert_id": f"{task}_{idx:04d}",
                "task": task,
                "confidence": round(mean_conf, 4),
            }
        )
        geoms.append(geom)

    if not records:
        empty_fc = {"type": "FeatureCollection", "features": []}
        return {
            "feature_count": 0,
            "total_area_m2": 0.0,
            "output_parquet": None,
            "geojson": empty_fc,
        }

    gdf = gpd.GeoDataFrame(records, geometry=geoms, crs=src_crs or "EPSG:4326")
    gdf_wgs84 = gdf.to_crs("EPSG:4326")

    if gdf.crs is not None and gdf.crs.is_projected:
        areas_m2 = gdf.geometry.area
    else:
        bounds = tuple(float(v) for v in gdf_wgs84.total_bounds)
        utm_crs = estimate_utm_crs(bounds)  # type: ignore[arg-type]
        areas_m2 = gdf_wgs84.to_crs(utm_crs).geometry.area

    gdf_wgs84["area_m2"] = areas_m2.round(2)
    gdf_wgs84 = gdf_wgs84[gdf_wgs84["area_m2"] >= min_area_m2].reset_index(drop=True)

    if gdf_wgs84.empty:
        empty_fc = {"type": "FeatureCollection", "features": []}
        return {
            "feature_count": 0,
            "total_area_m2": 0.0,
            "output_parquet": None,
            "geojson": empty_fc,
        }

    saved_parquet: str | None = None
    if output_parquet_path is not None:
        output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        gdf_wgs84.to_parquet(output_parquet_path, index=False)
        saved_parquet = str(output_parquet_path)

    fc = geodataframe_to_feature_collection(gdf_wgs84)
    return {
        "feature_count": int(len(gdf_wgs84)),
        "total_area_m2": round(float(gdf_wgs84["area_m2"].sum()), 2),
        "output_parquet": saved_parquet,
        "geojson": fc,
    }
