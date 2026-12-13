"""Prometheus exposition (/metrics) and JSON telemetry endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response

from sar_copilot.core.metrics import METRICS

router = APIRouter(tags=["observability"])


@router.get("/metrics")
def prometheus_metrics() -> Response:
    """Expose Prometheus text exposition metrics for Grafana scraping."""
    return Response(
        content=METRICS.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get("/metrics/json")
def json_metrics() -> dict[str, Any]:
    """Expose metrics summary in structured JSON format."""
    return METRICS.snapshot()
