"""Pydantic v2 schemas for SBAS InSAR jobs and deformation point alerts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from sar_copilot.schemas.common import BBox, DateRange


class InSARJobRequest(BaseModel):
    """Input contract to schedule an asynchronous SBAS InSAR processing job."""

    aoi_name: str = Field(..., min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9_-]+$")
    bbox: BBox
    date_range: DateRange
    orbit_direction: Literal["ASCENDING", "DESCENDING"] = "DESCENDING"
    coherence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    backend: Literal["auto", "pygmtsar_mintpy", "synthetic"] = "auto"


class InSARPointAlert(BaseModel):
    """Persistent scatterer deformation time-series and anomaly score."""

    point_id: str
    lat: float
    lon: float
    velocity_mm_yr: float
    coherence: float
    recent_velocity_mm_yr: float
    velocity_delta_mm_yr: float
    acceleration_mm_yr2: float
    changepoints: list[int] = Field(default_factory=list)
    changepoint_dates: list[str] = Field(default_factory=list)
    severity: Literal["low", "medium", "critical"]
    aoi_name: str | None = None
    dates: list[str] | None = None
    displacement_series_mm: list[float] | None = None


class InSARJobResponse(BaseModel):
    """Status and result envelope for an InSAR background job."""

    job_id: str
    aoi_name: str
    status: Literal["queued", "running", "completed", "failed"]
    output_parquet: str
    created_at: str
    updated_at: str
    result: dict[str, Any] | None = None
    error: str | None = None
