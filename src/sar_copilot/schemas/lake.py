"""Pydantic schemas for DuckDB Spatial Lake subsidence and GeoJSON queries."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from sar_copilot.schemas.common import BBox


class SubsidenceQueryRequest(BaseModel):
    """Filter parameters for querying InSAR deformation points and asset intersections."""

    dataset: str = Field(default="demo_insar.parquet", min_length=1)
    assets_dataset: str = Field(default="demo_assets.parquet", min_length=1)
    max_velocity_mm_yr: float | None = Field(default=-10.0)
    min_coherence: float = Field(default=0.45, ge=0.0, le=1.0)
    bbox: BBox | None = None
    asset_name: str | None = None
    asset_type: str | None = None
    buffer_meters: float = Field(default=0.0, ge=0.0, le=10_000.0)
    limit: int = Field(default=1000, ge=1, le=50_000)


class SubsidenceAlertPoint(BaseModel):
    """Single InSAR persistent scatterer record."""

    point_id: str
    lat: float
    lon: float
    velocity_mm_yr: float
    coherence: float
    asset_id: str | None = None
    asset_name: str | None = None
    asset_type: str | None = None


class FeatureCollectionResponse(BaseModel):
    """Standard GeoJSON FeatureCollection response."""

    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[dict[str, Any]] = Field(default_factory=list)


class SubsidenceQueryResponse(BaseModel):
    """Structured subsidence query result with tabular alerts and GeoJSON."""

    count: int
    alerts: list[SubsidenceAlertPoint]
    geojson: FeatureCollectionResponse


class AssetUploadGeoJSONRequest(BaseModel):
    """JSON payload to register custom infrastructure asset polygons in SpatialLake."""

    dataset_name: str = Field(default="demo_assets.parquet", min_length=1)
    default_asset_type: str = Field(default="infrastructure", min_length=1)
    geojson: dict[str, Any]
    append: bool = True


class AssetUploadResponse(BaseModel):
    """Summary after uploading custom asset footprints into GeoParquet."""

    dataset: str
    asset_count: int
    asset_types: list[str]
    bounds: list[float]
    output_parquet: str
    geojson: FeatureCollectionResponse


class DatasetCatalogResponse(BaseModel):
    """Inventory of GeoParquet tables and COG overlays in the Spatial Lake."""

    parquets: list[dict[str, Any]] = Field(default_factory=list)
    cogs: list[dict[str, Any]] = Field(default_factory=list)


class TransectProfileRequest(BaseModel):
    """Cross-section transect line coordinates over an InSAR dataset."""

    dataset: str = Field(default="demo_insar.parquet", min_length=1)
    start_lon: float
    start_lat: float
    end_lon: float
    end_lat: float
    buffer_m: float = Field(default=200.0, gt=0.0, le=5000.0)
    min_coherence: float = Field(default=0.0, ge=0.0, le=1.0)


class TransectProfileResponse(BaseModel):
    """Ordered displacement and elevation samples along a transect profile."""

    length_m: float
    sample_count: int
    samples: list[dict[str, Any]] = Field(default_factory=list)
