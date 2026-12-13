"""Thin HTTP route handlers for multimodal GeoAI inference."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from sar_copilot.api.deps import get_geoai_service, get_usage_logger, require_api_key
from sar_copilot.core.metering import UsageAuditLogger
from sar_copilot.core.security import AuthPrincipal
from sar_copilot.schemas.geoai import (
    ChangeDetectionRequest,
    CoherenceChangeRequest,
    GeoAIResultResponse,
    SARToOpticalRequest,
)
from sar_copilot.services.geoai_service import GeoAIService

router = APIRouter(prefix="/geoai", tags=["geoai"], dependencies=[Depends(require_api_key)])


@router.post("/change-detection", response_model=GeoAIResultResponse)
def change_detection(
    payload: ChangeDetectionRequest,
    service: GeoAIService = Depends(get_geoai_service),  # noqa: B008
    principal: AuthPrincipal = Depends(require_api_key),  # noqa: B008
    meter: UsageAuditLogger = Depends(get_usage_logger),  # noqa: B008
) -> GeoAIResultResponse:
    """Run all-weather SAR change detection, emit COG, and vectorize alert polygons."""
    res = service.run_change_detection(payload)
    meter.record_event(
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        action=f"geoai.{payload.task}",
        resource=res.output_cog,
        geoai_chips=1,
    )
    return res


@router.post("/coherence-change", response_model=GeoAIResultResponse)
def coherence_change_detection(
    payload: CoherenceChangeRequest,
    service: GeoAIService = Depends(get_geoai_service),  # noqa: B008
    principal: AuthPrincipal = Depends(require_api_key),  # noqa: B008
    meter: UsageAuditLogger = Depends(get_usage_logger),  # noqa: B008
) -> GeoAIResultResponse:
    """Compute SAR Coherence Change Detection (CCD) for stealth/urban structural disturbance."""
    res = service.run_coherence_change(payload)
    meter.record_event(
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        action="geoai.coherence_change",
        resource=res.output_cog,
        geoai_chips=1,
    )
    return res


@router.post("/sar-to-optical", response_model=GeoAIResultResponse)
def sar_to_optical(
    payload: SARToOpticalRequest,
    service: GeoAIService = Depends(get_geoai_service),  # noqa: B008
    principal: AuthPrincipal = Depends(require_api_key),  # noqa: B008
    meter: UsageAuditLogger = Depends(get_usage_logger),  # noqa: B008
) -> GeoAIResultResponse:
    """Translate a SAR scene into a visual RGB COG served by TiTiler."""
    res = service.run_sar_to_optical(payload)
    meter.record_event(
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        action="geoai.sar_to_optical",
        resource=res.output_cog,
        geoai_chips=1,
    )
    return res
