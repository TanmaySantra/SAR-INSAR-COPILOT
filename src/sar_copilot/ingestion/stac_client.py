"""Backward-compatible re-export shim for STAC ingestion."""

from sar_copilot.pipelines.ingestion.stac_client import (
    AlignedChipRequest,
    STACIngestor,
    STACQuery,
)
from sar_copilot.utils.geo import estimate_utm_crs

__all__ = ["AlignedChipRequest", "STACIngestor", "STACQuery", "estimate_utm_crs"]
