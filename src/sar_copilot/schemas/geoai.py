"""Pydantic v2 schemas for multimodal GeoAI change detection and SAR-to-Optical translation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from sar_copilot.schemas.lake import FeatureCollectionResponse


class ChangeDetectionRequest(BaseModel):
    """Input contract for all-weather SAR (+ optional Optical/DEM) change detection."""

    task: Literal["flood_change", "construction_change", "coherence_change"] = "flood_change"
    sar_before_path: str = Field(..., min_length=1)
    sar_after_path: str = Field(..., min_length=1)
    dem_path: str | None = None
    optical_before_path: str | None = None
    optical_after_path: str | None = None
    output_filename: str | None = None
    vector_filename: str | None = None
    threshold: float = Field(default=0.5, ge=0.05, le=0.99)
    min_area_m2: float = Field(default=100.0, ge=0.0)
    chip_size: int | None = Field(default=None, ge=16, le=1024)
    overlap: int = Field(default=32, ge=0, le=256)
    backend: Literal["auto", "terratorch", "sar_physics"] = "auto"
    refine_with_sam: bool = False
    use_prior_attention_head: bool = False
    ccd_window_size: int = Field(default=5, ge=3, le=15)


class CoherenceChangeRequest(BaseModel):
    """Dedicated request for SAR Coherence Change Detection (CCD)."""

    sar_before_path: str = Field(..., min_length=1)
    sar_after_path: str = Field(..., min_length=1)
    window_size: int = Field(default=5, ge=3, le=15)
    threshold: float = Field(default=0.5, ge=0.05, le=0.99)
    min_area_m2: float = Field(default=100.0, ge=0.0)
    output_filename: str | None = None
    vector_filename: str | None = None
    backend: Literal["auto", "terratorch", "sar_physics"] = "sar_physics"


class SARToOpticalRequest(BaseModel):
    """Input contract for SAR-to-Optical visual translation."""

    sar_path: str = Field(..., min_length=1)
    sar_before_path: str | None = None
    output_filename: str | None = None
    chip_size: int | None = Field(default=None, ge=16, le=1024)
    overlap: int = Field(default=32, ge=0, le=256)
    backend: Literal["auto", "terratorch", "sar_physics"] = "auto"


class GeoAIResultResponse(BaseModel):
    """Output contract containing COG metadata, TiTiler URLs, and vectorized alerts."""

    status: str
    task: str
    model_id: str
    backend: str
    device: str
    output_cog: str
    valid_cog: bool
    crs: str | None = None
    bounds: list[float]
    cog_url_param: str
    info_url: str
    tilejson_url: str
    tiles_url: str

    # Change detection metrics & vectorized polygons
    bands: int | None = None
    dtype: str | None = None
    threshold: float | None = None
    changed_pixels: int | None = None
    changed_area_pct: float | None = None
    changed_area_m2: float | None = None
    mean_probability: float | None = None
    mean_uncertainty: float | None = None
    mean_coherence: float | None = None
    mean_coherence_loss: float | None = None
    feature_count: int | None = None
    vector_area_m2: float | None = None
    output_parquet: str | None = None
    geojson: FeatureCollectionResponse | None = None

    # SAR-to-Optical metrics
    valid_pixels: int | None = None
    structural_confidence_score: float | None = None
    hallucination_risk: str | None = None
