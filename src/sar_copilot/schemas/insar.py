"""Pydantic v2 schemas for SBAS InSAR jobs and deformation point alerts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from sar_copilot.schemas.common import BBox, DateRange


class InSARJobRequest(BaseModel):
    """Input contract to schedule an asynchronous SBAS / PS InSAR processing job."""

    aoi_name: str = Field(..., min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9_-]+$")
    bbox: BBox
    date_range: DateRange
    orbit_direction: Literal["ASCENDING", "DESCENDING"] = "DESCENDING"
    coherence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    backend: Literal["auto", "pygmtsar_mintpy", "synthetic"] = "auto"
    sensor: Literal["SENTINEL1_C", "NISAR_L"] = "SENTINEL1_C"
    processing_mode: Literal["sbas", "ps", "hybrid_ps_sbas"] = "sbas"
    apply_tdad: bool = False


class Decompose2DRequest(BaseModel):
    """Request to decompose Ascending + Descending LOS velocities into Vertical & East-West."""

    asc_aoi_name: str = Field(..., min_length=1)
    desc_aoi_name: str = Field(..., min_length=1)
    max_distance_deg: float = Field(default=0.0025, gt=0.0, le=0.05)
    asc_incidence_deg: float = Field(default=39.0, ge=15.0, le=60.0)
    asc_heading_deg: float = Field(default=-12.0, ge=-180.0, le=180.0)
    desc_incidence_deg: float = Field(default=39.0, ge=15.0, le=60.0)
    desc_heading_deg: float = Field(default=-168.0, ge=-180.0, le=180.0)


class DecomposedPoint2D(BaseModel):
    """Decomposed 2D surface motion vector in mm/yr."""

    asc_point_id: str
    desc_point_id: str
    lat: float
    lon: float
    asc_los_velocity_mm_yr: float
    desc_los_velocity_mm_yr: float
    vertical_mm_yr: float
    east_west_mm_yr: float
    dominant_mode: Literal["vertical", "horizontal_ew"]
    geometry_condition_number: float
    pair_distance_deg: float


class Decompose2DResponse(BaseModel):
    """Response from Ascending/Descending 2D deformation decomposition."""

    paired_count: int
    points: list[DecomposedPoint2D]


class InSARForecastRequest(BaseModel):
    """Request displacement trajectory forecast & hybrid PEW+AEW early warning."""

    aoi_name: str = Field(..., min_length=1)
    horizon_days: int = Field(default=90, ge=12, le=365)
    critical_displacement_mm: float = Field(default=-50.0)
    rainfall_mm_recent: float = Field(default=0.0, ge=0.0)
    reservoir_delta_m: float = Field(default=0.0)
    top_k: int = Field(default=20, ge=1, le=200)


class InSARForecastResponse(BaseModel):
    """Hybrid PEW+AEW early-warning assessment and per-point trajectories."""

    aoi_name: str
    pew_triggered_points: int
    aew_cluster_count: int
    aew_affected_area_m2: float
    combined_alert_level: Literal["normal", "watch", "warning", "alarm"]
    point_forecasts: list[dict[str, Any]]


class TDADCorrectRequest(BaseModel):
    """Request Topography-Dependent Atmospheric Delay correction on an AOI parquet."""

    aoi_name: str = Field(..., min_length=1)
    overwrite: bool = False


class TDADCorrectResponse(BaseModel):
    """TDAD variance reduction report."""

    aoi_name: str
    stddev_before_mm: float
    stddev_after_mm: float
    reduction_pct: float
    point_count: int
    output_parquet: str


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


class VisibilityPlanRequest(BaseModel):
    """Request DEM layover/shadow/foreshortening radar visibility analysis."""

    aoi_name: str = Field(default="visibility_aoi", min_length=1, max_length=80)
    bbox: BBox
    incidence_deg: float = Field(default=39.0, ge=15.0, le=60.0)


class VisibilityPlanResponse(BaseModel):
    """Orbit recommendation and visibility COG response."""

    recommended_orbit: Literal["ASCENDING", "DESCENDING"]
    ascending: dict[str, Any]
    descending: dict[str, Any]
    output_cog: str
    valid_cog: bool
    bounds: list[float]
    cog_url_param: str
    info_url: str
    tilejson_url: str
    tiles_url: str


class ThermalSeparateRequest(BaseModel):
    """Request separation of cyclic thermal dilation from irreversible settlement."""

    aoi_name: str = Field(..., min_length=1)
    temperatures_c: list[float] | None = None
    top_k: int = Field(default=25, ge=1, le=200)


class ThermalSeparateResponse(BaseModel):
    """Thermal separation summary across scatterers."""

    aoi_name: str
    point_count: int
    points: list[dict[str, Any]]


class GNSSAnchorInput(BaseModel):
    """Surveyed GNSS station or artificial Corner Reflector anchor."""

    station_id: str = Field(..., min_length=1)
    lat: float
    lon: float
    known_velocity_mm_yr: float


class GNSSCalibrateRequest(BaseModel):
    """Request datum calibration and planar orbital ramp removal."""

    aoi_name: str = Field(..., min_length=1)
    anchors: list[GNSSAnchorInput] = Field(..., min_length=1)
    overwrite: bool = False
    top_k: int = Field(default=20, ge=1, le=200)


class GNSSCalibrateResponse(BaseModel):
    """GNSS/Corner Reflector calibration summary."""

    aoi_name: str
    rmse_before_mm_yr: float
    rmse_after_mm_yr: float
    offset_mm_yr: float
    lat_slope_mm_yr_per_deg: float
    lon_slope_mm_yr_per_deg: float
    point_count: int
    output_parquet: str
    top_calibrated_points: list[dict[str, Any]]
