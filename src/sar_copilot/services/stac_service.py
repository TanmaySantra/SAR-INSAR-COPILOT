"""Service orchestrating STAC scene discovery and aligned cube loading."""

from __future__ import annotations

from typing import Any

import xarray as xr

from sar_copilot.core.config import Settings
from sar_copilot.core.exceptions import ExternalServiceError
from sar_copilot.pipelines.ingestion.stac_client import (
    AlignedChipRequest,
    STACIngestor,
    STACQuery,
)
from sar_copilot.schemas.stac import STACItemSummary, STACSearchRequest, STACSearchResponse


class STACService:
    """Coordinates STAC discovery and multimodal chip alignment."""

    def __init__(self, settings: Settings, ingestor: STACIngestor | None = None) -> None:
        self.settings = settings
        self.ingestor = ingestor or STACIngestor(settings.stac_api_url)

    def search_scenes(self, request: STACSearchRequest) -> STACSearchResponse:
        """Query STAC catalog and return normalized item summaries."""
        extra_query: dict[str, Any] | None = None
        if request.max_cloud_cover is not None:
            extra_query = {"eo:cloud_cover": {"lt": request.max_cloud_cover}}

        stac_query = STACQuery(
            bbox=request.bbox.as_tuple(),
            date_range=request.date_range.as_stac_datetime(),
            collection=request.collection,
            max_items=request.max_items,
            query=extra_query,
        )
        try:
            raw_items = self.ingestor.search(stac_query)
        except Exception as exc:
            raise ExternalServiceError(
                f"STAC catalog search failed: {exc}",
                details={"stac_url": self.settings.stac_api_url, "collection": request.collection},
            ) from exc

        summaries = [STACItemSummary(**item) for item in raw_items]
        return STACSearchResponse(
            count=len(summaries),
            collection=request.collection,
            items=summaries,
        )

    def load_aligned_cube(self, request: AlignedChipRequest) -> xr.Dataset:
        """Load co-registered Sentinel-1, Sentinel-2, and DEM layers."""
        return self.ingestor.load_aligned_cube(request)
