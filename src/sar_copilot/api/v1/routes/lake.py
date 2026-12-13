"""Thin HTTP route handlers for DuckDB Spatial Lake queries and GeoJSON export."""

from __future__ import annotations

from typing import Annotated, Any
from urllib.request import urlopen

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile

from sar_copilot.api.deps import get_app_settings, get_lake_service, require_api_key
from sar_copilot.core.config import Settings
from sar_copilot.pipelines.lake.exports import ExportFormat
from sar_copilot.schemas.lake import (
    AssetUploadGeoJSONRequest,
    AssetUploadResponse,
    DatasetCatalogResponse,
    FeatureCollectionResponse,
    SubsidenceQueryRequest,
    SubsidenceQueryResponse,
    TransectProfileRequest,
    TransectProfileResponse,
)
from sar_copilot.services.lake_service import LakeService

router = APIRouter(prefix="/lake", tags=["lake"], dependencies=[Depends(require_api_key)])


@router.post("/query-subsidence", response_model=SubsidenceQueryResponse)
def query_subsidence(
    payload: SubsidenceQueryRequest,
    service: LakeService = Depends(get_lake_service),  # noqa: B008
) -> SubsidenceQueryResponse:
    """Query coherent InSAR deformation points and optional asset polygon intersections."""
    return service.query_subsidence(payload)


@router.get("/export-geojson", response_model=FeatureCollectionResponse)
def export_geojson(
    dataset: str = Query(default="demo_insar.parquet"),
    max_velocity_mm_yr: float | None = Query(default=None),
    min_coherence: float = Query(default=0.0, ge=0.0, le=1.0),
    limit: int = Query(default=5000, ge=1, le=50_000),
    service: LakeService = Depends(get_lake_service),  # noqa: B008
) -> FeatureCollectionResponse:
    """Export filtered InSAR GeoParquet points as a GeoJSON FeatureCollection."""
    return service.export_geojson(
        dataset=dataset,
        max_velocity_mm_yr=max_velocity_mm_yr,
        min_coherence=min_coherence,
        limit=limit,
    )


@router.post("/upload-assets", response_model=AssetUploadResponse)
async def upload_assets_file(
    file: UploadFile = File(...),  # noqa: B008
    dataset_name: str = Form(default="demo_assets.parquet"),
    default_asset_type: str = Form(default="infrastructure"),
    append: bool = Form(default=True),
    service: LakeService = Depends(get_lake_service),  # noqa: B008
) -> AssetUploadResponse:
    """Upload custom asset footprints (GeoJSON, zipped Shapefile, KML, GPKG) to SpatialLake."""
    raw = await file.read()
    return service.ingest_assets_bytes(
        raw,
        filename=file.filename or "assets.geojson",
        dataset_name=dataset_name,
        default_asset_type=default_asset_type,
        append=append,
    )


@router.post("/upload-assets-geojson", response_model=AssetUploadResponse)
def upload_assets_geojson(
    payload: AssetUploadGeoJSONRequest,
    service: LakeService = Depends(get_lake_service),  # noqa: B008
) -> AssetUploadResponse:
    """Register custom asset footprints from inline GeoJSON FeatureCollection."""
    return service.ingest_assets_geojson_dict(
        payload.geojson,
        dataset_name=payload.dataset_name,
        default_asset_type=payload.default_asset_type,
        append=payload.append,
    )


@router.get("/datasets", response_model=DatasetCatalogResponse)
def list_datasets(
    service: LakeService = Depends(get_lake_service),  # noqa: B008
) -> DatasetCatalogResponse:
    """List all GeoParquet datasets and Cloud-Optimized GeoTIFF layers."""
    return service.list_datasets()


@router.get("/titiler-status")
def titiler_status(
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> dict[str, Any]:
    """Check whether external TiTiler COG server is reachable without browser errors."""
    base = settings.titiler_url.rstrip("/")
    available = False
    try:
        with urlopen(f"{base}/healthz", timeout=0.6) as resp:  # noqa: S310
            available = 200 <= resp.status < 400
    except Exception:
        available = False
    return {"available": available, "titiler_url": base}


@router.post("/transect-profile", response_model=TransectProfileResponse)
def transect_profile(
    payload: TransectProfileRequest,
    service: LakeService = Depends(get_lake_service),  # noqa: B008
) -> TransectProfileResponse:
    """Extract ordered distance-along-line displacement profile across a transect."""
    return service.get_transect_profile(payload)


@router.get("/export-format")
def export_format(
    dataset: str = Query(default="demo_insar.parquet"),
    export_fmt: Annotated[ExportFormat, Query(alias="format")] = "dxf",
    max_velocity_mm_yr: float | None = Query(default=None),
    min_coherence: float = Query(default=0.0, ge=0.0, le=1.0),
    service: LakeService = Depends(get_lake_service),  # noqa: B008
) -> Response:
    """Export filtered dataset as DXF, GeoPackage (.gpkg), Shapefile (.zip), GeoJSON, or CSV."""
    payload_bytes, media_type, filename = service.export_dataset_format(
        dataset=dataset,
        export_format=export_fmt,
        max_velocity_mm_yr=max_velocity_mm_yr,
        min_coherence=min_coherence,
    )
    return Response(
        content=payload_bytes,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
