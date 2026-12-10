"""Thin HTTP route handlers for DuckDB Spatial Lake queries and GeoJSON export."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from sar_copilot.api.deps import get_lake_service, require_api_key
from sar_copilot.schemas.lake import (
    FeatureCollectionResponse,
    SubsidenceQueryRequest,
    SubsidenceQueryResponse,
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
