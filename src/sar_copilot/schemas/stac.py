"""Pydantic schemas for STAC search and item metadata."""

from __future__ import annotations

from pydantic import BaseModel, Field

from sar_copilot.schemas.common import BBox, DateRange


class STACSearchRequest(BaseModel):
    """Search request for Sentinel-1, Sentinel-2, or DEM STAC collections."""

    bbox: BBox
    date_range: DateRange
    collection: str = Field(default="sentinel-1-rtc", min_length=1)
    max_items: int = Field(default=20, ge=1, le=200)
    max_cloud_cover: float | None = Field(default=None, ge=0.0, le=100.0)


class STACItemSummary(BaseModel):
    """Normalized STAC item summary returned by /stac/search."""

    id: str
    collection: str | None = None
    datetime: str | None = None
    bbox: list[float] | None = None
    assets: list[str] = Field(default_factory=list)
    asset_hrefs: dict[str, str] = Field(default_factory=dict)


class STACSearchResponse(BaseModel):
    """Response envelope for STAC scene discovery."""

    count: int
    collection: str
    items: list[STACItemSummary]
