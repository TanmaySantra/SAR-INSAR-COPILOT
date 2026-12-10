"""Thin HTTP route handlers for SBAS InSAR job scheduling and anomaly alerts."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query, status

from sar_copilot.api.deps import get_insar_service, require_api_key
from sar_copilot.schemas.insar import InSARJobRequest, InSARJobResponse, InSARPointAlert
from sar_copilot.services.insar_service import InSARService

router = APIRouter(prefix="/insar", tags=["insar"], dependencies=[Depends(require_api_key)])


@router.post("/jobs", response_model=InSARJobResponse, status_code=status.HTTP_202_ACCEPTED)
def create_insar_job(
    payload: InSARJobRequest,
    service: InSARService = Depends(get_insar_service),  # noqa: B008
) -> InSARJobResponse:
    """Schedule an asynchronous SBAS InSAR processing job."""
    return service.submit_sbas_job(payload)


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
