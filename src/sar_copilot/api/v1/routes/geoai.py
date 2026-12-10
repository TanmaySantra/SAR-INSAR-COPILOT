"""Thin HTTP route handlers for multimodal GeoAI inference."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from sar_copilot.api.deps import get_geoai_service, require_api_key
from sar_copilot.schemas.geoai import (
    ChangeDetectionRequest,
    GeoAIResultResponse,
    SARToOpticalRequest,
)
from sar_copilot.services.geoai_service import GeoAIService

router = APIRouter(prefix="/geoai", tags=["geoai"], dependencies=[Depends(require_api_key)])


@router.post("/change-detection", response_model=GeoAIResultResponse)
def change_detection(
    payload: ChangeDetectionRequest,
    service: GeoAIService = Depends(get_geoai_service),  # noqa: B008
) -> GeoAIResultResponse:
    """Run all-weather SAR change detection, emit COG, and vectorize alert polygons."""
    return service.run_change_detection(payload)


@router.post("/sar-to-optical", response_model=GeoAIResultResponse)
def sar_to_optical(
    payload: SARToOpticalRequest,
    service: GeoAIService = Depends(get_geoai_service),  # noqa: B008
) -> GeoAIResultResponse:
    """Translate a SAR scene into a visual RGB COG served by TiTiler."""
    return service.run_sar_to_optical(payload)
