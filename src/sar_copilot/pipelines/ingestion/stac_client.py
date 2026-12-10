"""STAC catalog discovery and aligned chip loading for Sentinel-1, Sentinel-2, and DEM."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rioxarray
import xarray as xr
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.errors import RasterioError
from rasterio.warp import transform_bounds

from sar_copilot.utils.geo import estimate_utm_crs, validate_bbox

logger = logging.getLogger(__name__)

_BAND_ALIASES: dict[str, tuple[str, ...]] = {
    "vv": ("vv", "VV", "s1_vv"),
    "vh": ("vh", "VH", "s1_vh"),
    "B02": ("B02", "blue"),
    "B03": ("B03", "green"),
    "B04": ("B04", "red"),
    "B08": ("B08", "nir", "nir08"),
    "red": ("red", "B04"),
    "green": ("green", "B03"),
    "blue": ("blue", "B02"),
    "nir": ("nir", "B08", "nir08"),
    "data": ("data", "dem", "elevation"),
}

_RESAMPLING_MAP: dict[str, Resampling] = {
    "nearest": Resampling.nearest,
    "bilinear": Resampling.bilinear,
    "cubic": Resampling.cubic,
    "average": Resampling.average,
}


@dataclass(frozen=True)
class STACQuery:
    """Bounding-box and date-range query for STAC archives."""

    bbox: tuple[float, float, float, float]
    date_range: str  # e.g. "2026-01-01/2026-06-01"
    collection: str = "sentinel-1-rtc"
    max_items: int = 20
    query: dict[str, Any] | None = None


@dataclass(frozen=True)
class AlignedChipRequest:
    """Configuration for loading spatially aligned SAR, Optical, and DEM chips."""

    bbox: tuple[float, float, float, float]
    sar_date_range: str
    optical_date_range: str | None = None
    dem_date_range: str | None = None
    resolution: float = 10.0
    crs: str | None = None
    sar_collection: str = "sentinel-1-rtc"
    optical_collection: str = "sentinel-2-l2a"
    dem_collection: str = "cop-dem-glo-30"
    sar_bands: tuple[str, ...] = ("vv", "vh")
    optical_bands: tuple[str, ...] = ("B04", "B03", "B02", "B08")
    dem_bands: tuple[str, ...] = ("data",)
    max_cloud_cover: float | None = 30.0
    max_items: int = 10


def _resolve_asset_href(item: Any, band: str) -> str | None:
    """Resolve a STAC item's asset href using exact or alias-matched band names."""
    assets = getattr(item, "assets", {}) or {}
    candidates = _BAND_ALIASES.get(band, (band, band.lower(), band.upper()))
    for candidate in candidates:
        if candidate in assets:
            return assets[candidate].href
    lower_map = {k.lower(): v.href for k, v in assets.items()}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def _reproject_and_clip_da(
    da: xr.DataArray,
    bbox: tuple[float, float, float, float],
    target_crs: str,
    resolution: float,
    resampling: Resampling,
    template: xr.DataArray | None = None,
) -> xr.DataArray:
    """Reproject a DataArray to target CRS/resolution (or match a template) and clip to bbox."""
    if da.rio.crs is None:
        da = da.rio.write_crs("EPSG:4326")

    if template is not None:
        return da.rio.reproject_match(template, resampling=resampling)

    minx, miny, maxx, maxy = transform_bounds("EPSG:4326", target_crs, *bbox, densify_pts=21)
    reprojected = da.rio.reproject(
        target_crs,
        resolution=resolution,
        resampling=resampling,
    )
    try:
        return reprojected.rio.clip_box(minx=minx, miny=miny, maxx=maxx, maxy=maxy)
    except (ValueError, RasterioError, rioxarray.exceptions.RioXarrayError):
        return reprojected


class STACIngestor:
    """Discovers and streams cloud-native SAR, optical, and DEM assets via STAC."""

    def __init__(
        self,
        stac_url: str,
        sign_planetary_computer: bool | None = None,
        catalog_client: Any | None = None,
    ) -> None:
        self.stac_url = stac_url
        if sign_planetary_computer is None:
            self.sign_planetary_computer = "planetarycomputer.microsoft.com" in stac_url
        else:
            self.sign_planetary_computer = sign_planetary_computer
        self._catalog_client = catalog_client

    def _open_catalog(self) -> Any:
        """Open a STAC client, optionally attaching Planetary Computer SAS signing."""
        if self._catalog_client is not None:
            return self._catalog_client

        modifier = None
        if self.sign_planetary_computer:
            try:
                import planetary_computer

                modifier = planetary_computer.sign_inplace
            except ImportError:
                logger.warning(
                    "planetary-computer package not installed; STAC assets will not be signed."
                )
        return Client.open(self.stac_url, modifier=modifier)

    def search_items(self, query: STACQuery) -> list[Any]:
        """Query STAC endpoint and return raw PySTAC Item objects."""
        valid_bbox = validate_bbox(query.bbox)
        catalog = self._open_catalog()
        search_kwargs: dict[str, Any] = {
            "collections": [query.collection],
            "bbox": list(valid_bbox),
            "max_items": query.max_items,
        }
        if query.date_range:
            search_kwargs["datetime"] = query.date_range
        if query.query:
            search_kwargs["query"] = query.query

        results = catalog.search(**search_kwargs)
        return list(results.items())

    def search(self, query: STACQuery) -> list[dict[str, Any]]:
        """Query STAC endpoint and return normalized item metadata."""
        items: list[dict[str, Any]] = []
        for item in self.search_items(query):
            items.append(
                {
                    "id": item.id,
                    "collection": item.collection_id,
                    "datetime": item.datetime.isoformat() if item.datetime else None,
                    "bbox": item.bbox,
                    "assets": list(item.assets.keys()),
                    "asset_hrefs": {k: v.href for k, v in item.assets.items()},
                }
            )
        return items

    def load_collection_dataset(
        self,
        items: list[Any],
        bbox: tuple[float, float, float, float],
        bands: tuple[str, ...] | list[str],
        crs: str,
        resolution: float,
        resampling: str = "bilinear",
        groupby: str = "solar_day",
        template: xr.DataArray | None = None,
        use_odc: bool = True,
    ) -> xr.Dataset:
        """Load STAC items into an xarray.Dataset via odc-stac with rioxarray fallback."""
        if not items:
            return xr.Dataset()

        if use_odc and template is None:
            try:
                from odc.stac import load as odc_load

                ds = odc_load(
                    items,
                    bands=list(bands),
                    bbox=list(bbox),
                    crs=crs,
                    resolution=resolution,
                    resampling=resampling,
                    groupby=groupby,
                    chunks={"x": 512, "y": 512},
                )
                if len(ds.data_vars) > 0:
                    return ds
            except (ImportError, ValueError, RuntimeError, OSError, KeyError) as exc:
                logger.info("odc-stac load unavailable or skipped (%s); using rioxarray.", exc)

        return self._load_items_with_rioxarray(
            items=items,
            bbox=bbox,
            bands=bands,
            target_crs=crs,
            resolution=resolution,
            resampling=resampling,
            template=template,
        )

    def _load_items_with_rioxarray(
        self,
        items: list[Any],
        bbox: tuple[float, float, float, float],
        bands: tuple[str, ...] | list[str],
        target_crs: str,
        resolution: float,
        resampling: str = "bilinear",
        template: xr.DataArray | None = None,
    ) -> xr.Dataset:
        """Load and spatially align STAC items directly via rioxarray."""
        resampling_enum = _RESAMPLING_MAP.get(resampling, Resampling.bilinear)
        sorted_items = sorted(
            items,
            key=lambda it: it.datetime.isoformat() if getattr(it, "datetime", None) else "",
        )

        per_band_slices: dict[str, list[xr.DataArray]] = {b: [] for b in bands}
        timestamps: list[np.datetime64] = []
        ref_template = template

        for idx, item in enumerate(sorted_items):
            item_dt = getattr(item, "datetime", None)
            ts = (
                np.datetime64(item_dt.replace(tzinfo=None))
                if item_dt is not None
                else np.datetime64(f"1970-01-01T00:00:{idx:02d}")
            )
            loaded_any = False
            for band in bands:
                href = _resolve_asset_href(item, band)
                if href is None:
                    continue
                with rioxarray.open_rasterio(href, masked=True) as opened:
                    da = opened.squeeze("band", drop=True) if "band" in opened.dims else opened
                    da = da.load()
                aligned = _reproject_and_clip_da(
                    da=da,
                    bbox=bbox,
                    target_crs=target_crs,
                    resolution=resolution,
                    resampling=resampling_enum,
                    template=ref_template,
                )
                if ref_template is None:
                    ref_template = aligned
                per_band_slices[band].append(aligned)
                loaded_any = True
            if loaded_any:
                timestamps.append(ts)

        data_vars: dict[str, xr.DataArray] = {}
        for band, slices in per_band_slices.items():
            if not slices:
                continue
            if len(slices) == 1:
                da = slices[0]
                if getattr(sorted_items[0], "datetime", None) is not None:
                    da = da.expand_dims(time=[timestamps[0]])
                data_vars[band] = da
            else:
                aligned_slices = [
                    s.rio.reproject_match(slices[0], resampling=resampling_enum)
                    if (s.shape != slices[0].shape)
                    else s
                    for s in slices
                ]
                data_vars[band] = xr.concat(
                    aligned_slices,
                    dim=xr.IndexVariable("time", timestamps[: len(aligned_slices)]),
                )

        if not data_vars:
            return xr.Dataset()

        ds = xr.Dataset(data_vars)
        if ref_template is not None and ref_template.rio.crs is not None:
            ds = ds.rio.write_crs(ref_template.rio.crs)
        return ds

    def load_aligned_cube(
        self,
        request: AlignedChipRequest,
        *,
        sar_items: list[Any] | None = None,
        optical_items: list[Any] | None = None,
        dem_items: list[Any] | None = None,
        use_odc: bool = True,
    ) -> xr.Dataset:
        """Discover and co-register Sentinel-1 SAR, Sentinel-2 Optical, and DEM onto one grid."""
        valid_bbox = validate_bbox(request.bbox)
        target_crs = request.crs or estimate_utm_crs(valid_bbox)

        if sar_items is None:
            sar_items = self.search_items(
                STACQuery(
                    bbox=valid_bbox,
                    date_range=request.sar_date_range,
                    collection=request.sar_collection,
                    max_items=request.max_items,
                )
            )
        if not sar_items:
            raise ValueError(
                f"No SAR items found for collection={request.sar_collection} "
                f"bbox={valid_bbox} date_range={request.sar_date_range}"
            )

        sar_ds = self.load_collection_dataset(
            items=sar_items,
            bbox=valid_bbox,
            bands=request.sar_bands,
            crs=target_crs,
            resolution=request.resolution,
            resampling="bilinear",
            use_odc=use_odc,
        )
        if len(sar_ds.data_vars) == 0:
            raise ValueError("Loaded SAR dataset contains no requested bands.")

        first_var = next(iter(sar_ds.data_vars))
        template_da = sar_ds[first_var]
        if "time" in template_da.dims:
            template_da = template_da.isel(time=0, drop=True)
        if template_da.rio.crs is None:
            template_da = template_da.rio.write_crs(target_crs)

        merged_vars: dict[str, xr.DataArray] = {}
        for var in sar_ds.data_vars:
            da = sar_ds[var].astype(np.float32)
            merged_vars[f"sar_{var}"] = da
            safe_linear = xr.where(da > 1e-6, da, np.nan)
            merged_vars[f"sar_{var}_db"] = (10.0 * np.log10(safe_linear)).astype(np.float32)

        if optical_items is None and request.optical_collection:
            opt_query = (
                {"eo:cloud_cover": {"lt": request.max_cloud_cover}}
                if request.max_cloud_cover is not None
                else None
            )
            try:
                optical_items = self.search_items(
                    STACQuery(
                        bbox=valid_bbox,
                        date_range=request.optical_date_range or request.sar_date_range,
                        collection=request.optical_collection,
                        max_items=request.max_items,
                        query=opt_query,
                    )
                )
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning("Optical STAC query failed (%s); continuing SAR-only.", exc)
                optical_items = []

        if optical_items:
            opt_ds = self.load_collection_dataset(
                items=optical_items,
                bbox=valid_bbox,
                bands=request.optical_bands,
                crs=target_crs,
                resolution=request.resolution,
                resampling="bilinear",
                template=template_da,
                use_odc=False,
            )
            for var in opt_ds.data_vars:
                merged_vars[f"optical_{var}"] = (
                    opt_ds[var]
                    .astype(np.float32)
                    .rename({"time": "optical_time"} if "time" in opt_ds[var].dims else {})
                )

        if dem_items is None and request.dem_collection:
            try:
                dem_items = self.search_items(
                    STACQuery(
                        bbox=valid_bbox,
                        date_range=request.dem_date_range or "",
                        collection=request.dem_collection,
                        max_items=4,
                    )
                )
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning("DEM STAC query failed (%s); continuing without DEM.", exc)
                dem_items = []

        if dem_items:
            dem_ds = self.load_collection_dataset(
                items=dem_items,
                bbox=valid_bbox,
                bands=request.dem_bands,
                crs=target_crs,
                resolution=request.resolution,
                resampling="bilinear",
                template=template_da,
                use_odc=False,
            )
            if len(dem_ds.data_vars) > 0:
                dem_var = next(iter(dem_ds.data_vars))
                dem_da = dem_ds[dem_var]
                if "time" in dem_da.dims:
                    dem_da = dem_da.isel(time=0, drop=True)
                merged_vars["dem"] = dem_da.astype(np.float32)

        aligned = xr.Dataset(merged_vars)
        aligned = aligned.rio.write_crs(target_crs)
        aligned.attrs.update(
            {
                "crs": target_crs,
                "resolution": request.resolution,
                "bbox": list(valid_bbox),
                "sar_item_count": len(sar_items),
                "optical_item_count": len(optical_items or []),
                "dem_item_count": len(dem_items or []),
            }
        )
        return aligned

    def load_aligned_chips(
        self,
        request: AlignedChipRequest,
        *,
        sar_items: list[Any] | None = None,
        optical_items: list[Any] | None = None,
        dem_items: list[Any] | None = None,
        use_odc: bool = True,
    ) -> xr.Dataset:
        """Backward-compatible alias for load_aligned_cube()."""
        return self.load_aligned_cube(
            request,
            sar_items=sar_items,
            optical_items=optical_items,
            dem_items=dem_items,
            use_odc=use_odc,
        )

    @staticmethod
    def export_geotiff(
        dataset: xr.Dataset,
        var_names: list[str],
        output_path: Path,
        time_index: int | None = None,
    ) -> Path:
        """Write selected variables from an aligned Dataset into a multi-band GeoTIFF."""
        bands: list[np.ndarray] = []
        ref_da: xr.DataArray | None = None

        for name in var_names:
            if name not in dataset:
                raise KeyError(f"Variable '{name}' not found in aligned dataset.")
            da = dataset[name]
            if "time" in da.dims:
                idx = 0 if time_index is None else time_index
                da = da.isel(time=idx, drop=True)
            elif "optical_time" in da.dims:
                idx = 0 if time_index is None else time_index
                da = da.isel(optical_time=idx, drop=True)
            if ref_da is None:
                ref_da = da
            bands.append(np.asarray(da.values, dtype=np.float32))

        if ref_da is None:
            raise ValueError("No variables provided to export.")

        stack = np.stack(bands, axis=0)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        transform = ref_da.rio.transform()
        crs = ref_da.rio.crs

        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=stack.shape[1],
            width=stack.shape[2],
            count=stack.shape[0],
            dtype="float32",
            crs=crs,
            transform=transform,
            compress="deflate",
            nodata=np.nan,
        ) as dst:
            dst.write(stack)
            dst.descriptions = tuple(var_names)

        return output_path
