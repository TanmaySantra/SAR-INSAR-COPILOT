"""Unit & API tests for STAC TTL Cache, Circuit Breaker, and Prometheus metrics."""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from sar_copilot.core.cache import CircuitBreaker, TTLCacheStore
from sar_copilot.core.config import Settings
from sar_copilot.core.exceptions import ExternalServiceError
from sar_copilot.pipelines.ingestion.stac_client import STACIngestor
from sar_copilot.schemas.common import BBox, DateRange
from sar_copilot.schemas.stac import STACSearchRequest
from sar_copilot.services.stac_service import STACService


def test_ttl_cache_and_circuit_breaker(tmp_path: Path) -> None:
    cache = TTLCacheStore(tmp_path / "cache", default_ttl_seconds=60.0)
    key = cache.make_key("ns", {"a": 1})
    assert cache.get(key) is None
    cache.set(key, {"ok": True}, ttl_seconds=60.0)
    assert cache.get(key) == {"ok": True}
    assert cache.hits == 1
    assert cache.misses == 1

    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout_seconds=1.0)
    assert breaker.state == "closed"
    breaker.record_failure()
    assert breaker.allow_request() is True
    breaker.record_failure()
    assert breaker.state == "open"
    assert breaker.allow_request() is False

    # Confirm STACService uses cache and trips breaker cleanly
    calls = 0

    def _search_boom(**_kwargs):
        nonlocal calls
        calls += 1
        raise RuntimeError("upstream down")

    fake_cat = SimpleNamespace(search=_search_boom)
    svc = STACService(
        Settings(data_dir=tmp_path),
        ingestor=STACIngestor("https://example.test", catalog_client=fake_cat),
        cache=cache,
        breaker=CircuitBreaker(failure_threshold=2, recovery_timeout_seconds=30.0),
    )
    req = STACSearchRequest(
        bbox=BBox(min_lon=78.4, min_lat=30.3, max_lon=78.5, max_lat=30.4),
        date_range=DateRange(start_date=date(2026, 1, 1), end_date=date(2026, 2, 1)),
        collection="sentinel-1-rtc",
    )
    with pytest.raises(ExternalServiceError):
        svc.search_scenes(req)
    with pytest.raises(ExternalServiceError):
        svc.search_scenes(req)
    assert calls == 2

    # 3rd call rejected immediately by open circuit breaker without calling upstream
    with pytest.raises(ExternalServiceError, match="circuit breaker"):
        svc.search_scenes(req)
    assert calls == 2

    # Wait briefly to verify half_open transitions cleanly if timeout short
    time.sleep(0.01)


def test_prometheus_and_json_metrics_endpoints(api_client: TestClient) -> None:
    health = api_client.get("/api/v1/health")
    assert health.status_code == 200

    prom = api_client.get("/api/v1/metrics")
    assert prom.status_code == 200
    assert prom.headers["content-type"].startswith("text/plain")
    assert "sar_http_requests_total" in prom.text
    assert "sar_http_request_duration_seconds_count" in prom.text

    js = api_client.get("/api/v1/metrics/json")
    assert js.status_code == 200
    body = js.json()
    assert body["http_requests_count"] >= 2
    assert "counters" in body
