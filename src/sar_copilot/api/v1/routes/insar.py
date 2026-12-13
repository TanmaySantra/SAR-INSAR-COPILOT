"""Thin HTTP route handlers for SBAS InSAR job scheduling and anomaly alerts."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, status

from sar_copilot.api.deps import (
    get_app_settings,
    get_insar_service,
    get_usage_logger,
    require_api_key,
)
from sar_copilot.core.config import Settings
from sar_copilot.core.metering import UsageAuditLogger
from sar_copilot.core.security import AuthPrincipal
from sar_copilot.pipelines.insar.sbas_processor import SBASProcessor
from sar_copilot.schemas.insar import (
    Decompose2DRequest,
    Decompose2DResponse,
    GNSSCalibrateRequest,
    GNSSCalibrateResponse,
    InSARForecastRequest,
    InSARForecastResponse,
    InSARJobRequest,
    InSARJobResponse,
    InSARPointAlert,
    TDADCorrectRequest,
    TDADCorrectResponse,
    ThermalSeparateRequest,
    ThermalSeparateResponse,
    VisibilityPlanRequest,
    VisibilityPlanResponse,
)
from sar_copilot.services.insar_service import InSARService

router = APIRouter(prefix="/insar", tags=["insar"], dependencies=[Depends(require_api_key)])


@router.get("/readiness")
def insar_runtime_readiness(
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> dict[str, Any]:
    """Report installed PyGMTSAR/MintPy/SNAPHU/ISCE3 libraries and ASF credentials status."""
    return SBASProcessor.check_runtime_readiness(
        asf_username=settings.asf_username,
        asf_password=settings.asf_password,
    )


@router.post("/jobs", response_model=InSARJobResponse, status_code=status.HTTP_202_ACCEPTED)
def create_insar_job(
    payload: InSARJobRequest,
    service: InSARService = Depends(get_insar_service),  # noqa: B008
    principal: AuthPrincipal = Depends(require_api_key),  # noqa: B008
    meter: UsageAuditLogger = Depends(get_usage_logger),  # noqa: B008
) -> InSARJobResponse:
    """Schedule an asynchronous SBAS / PS InSAR processing job."""
    job = service.submit_sbas_job(payload)
    km2 = max(
        0.1,
        abs(payload.bbox.max_lon - payload.bbox.min_lon)
        * 111.0
        * abs(payload.bbox.max_lat - payload.bbox.min_lat)
        * 111.0,
    )
    meter.record_event(
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        action="insar.job_submitted",
        resource=job.job_id,
        km2_processed=km2,
        insar_jobs=1,
    )
    return job


@router.get("/jobs/{job_id}", response_model=InSARJobResponse)
def get_insar_job(
    job_id: str,
    service: InSARService = Depends(get_insar_service),  # noqa: B008
) -> InSARJobResponse:
    """Retrieve status and results of an SBAS InSAR job."""
    return service.get_job_status(job_id)


@router.get("/jobs/{job_id}/alerts", response_model=list[InSARPointAlert])
def get_insar_job_alerts(
    job_id: str,
    severity: Literal["low", "medium", "critical"] | None = Query(default=None),
    min_coherence: float | None = Query(default=None, ge=0.0, le=1.0),
    service: InSARService = Depends(get_insar_service),  # noqa: B008
) -> list[InSARPointAlert]:
    """Retrieve anomaly-scored scatterers from a completed InSAR job."""
    return service.get_job_alerts(job_id, severity=severity, min_coherence=min_coherence)


@router.post("/decompose-2d", response_model=Decompose2DResponse)
def decompose_2d_los(
    payload: Decompose2DRequest,
    service: InSARService = Depends(get_insar_service),  # noqa: B008
) -> Decompose2DResponse:
    """Decompose Ascending + Descending LOS velocities into Vertical & East-West vectors."""
    return service.decompose_asc_desc(payload)


@router.post("/forecast", response_model=InSARForecastResponse)
def forecast_insar_aoi(
    payload: InSARForecastRequest,
    service: InSARService = Depends(get_insar_service),  # noqa: B008
) -> InSARForecastResponse:
    """Run displacement trajectory forecasting and Hybrid PEW+AEW early warning."""
    return service.forecast_aoi(payload)


@router.post("/tdad-correct", response_model=TDADCorrectResponse)
def tdad_correct_aoi(
    payload: TDADCorrectRequest,
    service: InSARService = Depends(get_insar_service),  # noqa: B008
) -> TDADCorrectResponse:
    """Mitigate Topography-Dependent Atmospheric Delay across an AOI InSAR table."""
    return service.apply_tdad(payload)


@router.post("/visibility-plan", response_model=VisibilityPlanResponse)
def plan_radar_visibility(
    payload: VisibilityPlanRequest,
    service: InSARService = Depends(get_insar_service),  # noqa: B008
) -> VisibilityPlanResponse:
    """Analyze DEM layover/shadow/foreshortening and recommend Ascending vs Descending orbit."""
    return service.plan_visibility(payload)


@router.post("/thermal-separate", response_model=ThermalSeparateResponse)
def separate_thermal_dilation(
    payload: ThermalSeparateRequest,
    service: InSARService = Depends(get_insar_service),  # noqa: B008
) -> ThermalSeparateResponse:
    """Separate seasonal thermal breathing from irreversible structural settlement."""
    return service.separate_thermal(payload)


@router.post("/calibrate-gnss", response_model=GNSSCalibrateResponse)
def calibrate_gnss_datum(
    payload: GNSSCalibrateRequest,
    service: InSARService = Depends(get_insar_service),  # noqa: B008
) -> GNSSCalibrateResponse:
    """Fit planar orbital ramp from GNSS / Corner Reflector anchors."""
    return service.calibrate_gnss(payload)
