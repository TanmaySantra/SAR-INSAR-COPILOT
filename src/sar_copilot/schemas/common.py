"""Shared Pydantic v2 schemas for geospatial bounds, time windows, health, and jobs."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class BBox(BaseModel):
    """WGS84 bounding box (min_lon, min_lat, max_lon, max_lat)."""

    min_lon: float = Field(..., ge=-180.0, le=180.0)
    min_lat: float = Field(..., ge=-90.0, le=90.0)
    max_lon: float = Field(..., ge=-180.0, le=180.0)
    max_lat: float = Field(..., ge=-90.0, le=90.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> BBox:
        if self.min_lon >= self.max_lon:
            raise ValueError("min_lon must be strictly less than max_lon")
        if self.min_lat >= self.max_lat:
            raise ValueError("min_lat must be strictly less than max_lat")
        return self

    def as_tuple(self) -> tuple[float, float, float, float]:
        """Return bounding box as (min_lon, min_lat, max_lon, max_lat)."""
        return (self.min_lon, self.min_lat, self.max_lon, self.max_lat)


class DateRange(BaseModel):
    """Inclusive ISO date range."""

    start_date: date
    end_date: date

    @model_validator(mode="after")
    def _validate_dates(self) -> DateRange:
        if self.start_date > self.end_date:
            raise ValueError("start_date must be on or before end_date")
        return self

    def as_stac_datetime(self) -> str:
        """Format date range as STAC datetime interval string."""
        return f"{self.start_date.isoformat()}/{self.end_date.isoformat()}"


class HealthResponse(BaseModel):
    """Service liveness payload."""

    status: Literal["ok"] = "ok"
    app: str
    version: str
    env: str


class ReadinessResponse(BaseModel):
    """Service readiness payload."""

    ready: bool
    checks: dict[str, bool] = Field(default_factory=dict)


class JobStatusResponse(BaseModel):
    """Standardized background job status response."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    detail: str | None = None
    result: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    """Standardized domain error response."""

    error: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
