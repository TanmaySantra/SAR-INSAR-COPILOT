"""Thin HTTP route handlers for STAC discovery."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from sar_copilot.api.deps import get_stac_service, require_api_key
from sar_copilot.schemas.stac import STACSearchRequest, STACSearchResponse
from sar_copilot.services.stac_service import STACService

router = APIRouter(prefix="/stac", tags=["stac"], dependencies=[Depends(require_api_key)])


@router.post("/search", response_model=STACSearchResponse)
def search_stac_scenes(
    payload: STACSearchRequest,
    service: STACService = Depends(get_stac_service),  # noqa: B008
) -> STACSearchResponse:
    """Search Sentinel-1 SAR, Sentinel-2 Optical, or DEM scenes via STAC."""
    return service.search_scenes(payload)
