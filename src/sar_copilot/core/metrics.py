"""Lightweight thread-safe Prometheus exposition metrics and HTTP latency tracking."""

from __future__ import annotations

from threading import RLock
from typing import Any


class MetricsRegistry:
    """Collects API request, latency, cache, and domain pipeline telemetry."""

    def __init__(self) -> None:
        self._lock = RLock()
        self.http_requests_total: dict[tuple[str, int], int] = {}
        self.http_duration_seconds_sum: float = 0.0
        self.http_duration_seconds_count: int = 0
        self.counters: dict[str, int] = {
            "stac_cache_hits": 0,
            "stac_cache_misses": 0,
            "circuit_breaker_rejections": 0,
        }

    def observe_http(self, path: str, status_code: int, duration_seconds: float) -> None:
        """Record one completed HTTP request."""
        key = (path, int(status_code))
        with self._lock:
            self.http_requests_total[key] = self.http_requests_total.get(key, 0) + 1
            self.http_duration_seconds_sum += max(0.0, float(duration_seconds))
            self.http_duration_seconds_count += 1

    def inc(self, metric_name: str, amount: int = 1) -> None:
        """Increment a named scalar counter."""
        with self._lock:
            self.counters[metric_name] = self.counters.get(metric_name, 0) + amount

    def snapshot(self) -> dict[str, Any]:
        """Return JSON summary of current runtime telemetry."""
        with self._lock:
            avg_ms = (
                (self.http_duration_seconds_sum / self.http_duration_seconds_count) * 1000.0
                if self.http_duration_seconds_count > 0
                else 0.0
            )
            return {
                "http_requests_count": self.http_duration_seconds_count,
                "avg_http_latency_ms": round(avg_ms, 3),
                "routes": {
                    f"{path}:{status}": count
                    for (path, status), count in sorted(self.http_requests_total.items())
                },
                "counters": dict(self.counters),
            }

    def render_prometheus(self) -> str:
        """Render counters and latency totals in Prometheus text exposition format 0.0.4."""
        lines: list[str] = [
            "# HELP sar_http_requests_total Total HTTP requests by path and status.",
            "# TYPE sar_http_requests_total counter",
        ]
        with self._lock:
            for (path, status), count in sorted(self.http_requests_total.items()):
                lines.append(
                    f'sar_http_requests_total{{path="{path}",status="{status}"}} {count}'
                )
            lines.extend(
                [
                    "# HELP sar_http_request_duration_seconds HTTP latency summary.",
                    "# TYPE sar_http_request_duration_seconds summary",
                    f"sar_http_request_duration_seconds_sum {self.http_duration_seconds_sum:.6f}",
                    f"sar_http_request_duration_seconds_count {self.http_duration_seconds_count}",
                ]
            )
            for name, val in sorted(self.counters.items()):
                lines.extend(
                    [
                        f"# HELP sar_{name}_total Domain telemetry counter {name}.",
                        f"# TYPE sar_{name}_total counter",
                        f"sar_{name}_total {val}",
                    ]
                )
        return "\n".join(lines) + "\n"


METRICS = MetricsRegistry()
