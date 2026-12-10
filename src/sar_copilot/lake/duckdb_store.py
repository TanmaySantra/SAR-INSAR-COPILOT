"""Backward-compatible re-export shim for DuckDB SpatialLake."""

from sar_copilot.pipelines.lake.duckdb_store import SpatialLake

__all__ = ["SpatialLake"]
