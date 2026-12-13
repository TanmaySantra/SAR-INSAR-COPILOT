"""Service orchestrating STAC scene discovery and aligned cube loading."""

from __future__ import annotations

from typing import Any

import xarray as xr

from sar_copilot.core.cache import CircuitBreaker, TTLCacheStore, get_circuit_breaker
from sar_copilot.core.config import Settings
from sar_copilot.core.exceptions import ExternalServiceError
from sar_copilot.core.metrics import METRICS
from sar_copilot.pipelines.ingestion.stac_client import (
    AlignedChipRequest,
    STACIngestor,
    STACQuery,
)
from sar_copilot.schemas.stac import STACItemSummary, STACSearchRequest, STACSearchResponse


class STACService:
    """Coordinates STAC discovery and multimodal chip alignment with TTL cache & breaker."""

    def __init__(
        self,
        settings: Settings,
        ingestor: STACIngestor | None = None,
        cache: TTLCacheStore | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.settings = settings
        self.ingestor = ingestor or STACIngestor(settings.stac_api_url)
        self.cache = cache or TTLCacheStore(settings.data_dir / "cache" / "stac")
        self.breaker = breaker or get_circuit_breaker(f"stac:{settings.data_dir}")

    def search_scenes(self, request: STACSearchRequest) -> STACSearchResponse:
        """Query STAC catalog (with TTL cache & circuit breaker) and return summaries."""
        extra_query: dict[str, Any] | None = None
        if request.max_cloud_cover is not None:
            extra_query = {"eo:cloud_cover": {"lt": request.max_cloud_cover}}

        cache_key = self.cache.make_key(
            "stac_search",
            {
                "url": self.settings.stac_api_url,
                "bbox": request.bbox.as_tuple(),
                "start": request.date_range.start_date.isoformat(),
                "end": request.date_range.end_date.isoformat(),
                "collection": request.collection,
                "max_items": request.max_items,
                "cloud": request.max_cloud_cover,
            },
        )
        cached = self.cache.get(cache_key)
        if isinstance(cached, list):
            METRICS.inc("stac_cache_hits")
            summaries = [STACItemSummary(**item) for item in cached]
            return STACSearchResponse(
                count=len(summaries),
                collection=request.collection,
                items=summaries,
            )

        METRICS.inc("stac_cache_misses")
        if not self.breaker.allow_request():
            METRICS.inc("circuit_breaker_rejections")
            raise ExternalServiceError(
                "STAC upstream circuit breaker is open; retry shortly.",
                details={
                    "stac_url": self.settings.stac_api_url,
                    "circuit_state": self.breaker.state,
                },
            )

        stac_query = STACQuery(
            bbox=request.bbox.as_tuple(),
            date_range=request.date_range.as_stac_datetime(),
            collection=request.collection,
            max_items=request.max_items,
            query=extra_query,
        )
        try:
            raw_items = self.ingestor.search(stac_query)
            self.breaker.record_success()
        except Exception as exc:
            self.breaker.record_failure()
            raise ExternalServiceError(
                f"STAC catalog search failed: {exc}",
                details={"stac_url": self.settings.stac_api_url, "collection": request.collection},
            ) from exc

        summaries = [STACItemSummary(**item) for item in raw_items]
        self.cache.set(cache_key, [item.model_dump() for item in summaries])
        return STACSearchResponse(
            count=len(summaries),
            collection=request.collection,
            items=summaries,
        )

    def load_aligned_cube(self, request: AlignedChipRequest) -> xr.Dataset:
        """Load co-registered Sentinel-1, Sentinel-2, and DEM layers."""
        return self.ingestor.load_aligned_cube(request)
