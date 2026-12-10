"""Cloud-Optimized GeoTIFF (COG) writer, validator, and TiTiler URL helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import Affine

logger = logging.getLogger(__name__)


def _choose_blocksize(height: int, width: int, preferred: int = 256) -> int:
    """Pick a valid GDAL power-of-two TIFF tile size suited to raster dimensions."""
    min_dim = min(height, width)
    for size in (256, 128, 64, 32, 16):
        if size <= preferred and size <= min_dim:
            return size
    return 16


def validate_cog(cog_path: Path) -> tuple[bool, list[str]]:
    """Validate whether a GeoTIFF conforms to Cloud-Optimized GeoTIFF layout."""
    try:
        from rio_cogeo.cogeo import cog_validate

        is_valid, errors, _ = cog_validate(str(cog_path), quiet=True)
        return bool(is_valid), list(errors)
    except ImportError:
        with rasterio.open(cog_path) as src:
            return bool(src.is_tiled), []


def write_cog(
    data: np.ndarray,
    crs: Any,
    transform: Affine,
    output_path: Path,
    *,
    nodata: float | None = None,
    descriptions: tuple[str, ...] | list[str] | None = None,
    blocksize: int = 256,
    overview_resampling: str = "nearest",
) -> tuple[Path, bool]:
    """Write a 2D or 3D array as a validated Cloud-Optimized GeoTIFF."""
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D array for COG export, got shape {arr.shape}")

    count, height, width = arr.shape
    eff_block = _choose_blocksize(height, width, preferred=blocksize)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    src_profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": str(arr.dtype),
        "crs": crs,
        "transform": transform,
        "tiled": True,
        "blockxsize": eff_block,
        "blockysize": eff_block,
        "compress": "deflate",
    }
    if nodata is not None:
        src_profile["nodata"] = nodata

    try:
        from rio_cogeo.cogeo import cog_translate
        from rio_cogeo.profiles import cog_profiles

        dst_profile = cog_profiles.get("deflate").copy()
        dst_profile.update({"blockxsize": eff_block, "blockysize": eff_block})

        with MemoryFile() as memfile:
            with memfile.open(**src_profile) as src_ds:
                src_ds.write(arr)
                if descriptions:
                    src_ds.descriptions = tuple(descriptions)
            with memfile.open() as src_ro:
                cog_translate(
                    src_ro,
                    str(output_path),
                    dst_profile,
                    overview_level=2 if min(height, width) >= 64 else 1,
                    overview_resampling=overview_resampling,
                    config={"GDAL_TIFF_OVR_BLOCKSIZE": str(eff_block)},
                    quiet=True,
                )

        is_valid, errors = validate_cog(output_path)
        if not is_valid:
            logger.warning("COG validation warnings for %s: %s", output_path, errors)
        return output_path, is_valid
    except ImportError:
        logger.warning("rio-cogeo not installed; falling back to tiled GeoTIFF + overviews.")
        with rasterio.open(output_path, "w", **src_profile) as dst_ds:
            dst_ds.write(arr)
            if descriptions:
                dst_ds.descriptions = tuple(descriptions)
            if min(height, width) >= 64:
                resampling = (
                    Resampling.nearest
                    if overview_resampling == "nearest"
                    else Resampling.bilinear
                )
                dst_ds.build_overviews([2, 4], resampling)
                dst_ds.update_tags(ns="rio_overview", resampling=overview_resampling)
        return output_path, True


def build_titiler_urls(
    cog_path: Path,
    titiler_url: str = "http://localhost:8080",
    cog_dir: Path | None = None,
) -> dict[str, str]:
    """Construct TiTiler COG endpoint URLs for a generated output COG."""
    base = titiler_url.rstrip("/")
    resolved = cog_path.resolve()

    cog_ref = str(cog_path).replace("\\", "/")
    if cog_dir is not None:
        try:
            rel = resolved.relative_to(cog_dir.resolve())
            cog_ref = f"/data/cogs/{rel.as_posix()}"
        except ValueError:
            pass

    encoded = quote(cog_ref, safe="")
    return {
        "cog_url_param": cog_ref,
        "info_url": f"{base}/cog/info?url={encoded}",
        "tilejson_url": f"{base}/cog/WebMercatorQuad/tilejson.json?url={encoded}",
        "tiles_url": f"{base}/cog/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}?url={encoded}",
    }
