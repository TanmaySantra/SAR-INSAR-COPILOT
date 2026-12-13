"""Persistent TTL cache and circuit breaker for external STAC / DEM queries."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date, datetime
from pathlib import Path
from threading import RLock
from typing import Any


def _normalize_cache_value(value: Any) -> Any:
    """Normalize arbitrary Python types into deterministic JSON primitives."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda x: str(x[0]))
        return {str(k): _normalize_cache_value(v) for k, v in items}
    if isinstance(value, (list, tuple)):
        return [_normalize_cache_value(item) for item in value]
    if isinstance(value, set):
        return sorted(_normalize_cache_value(item) for item in value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class TTLCacheStore:
    """Thread-safe disk + memory JSON TTL cache keyed by deterministic SHA-256."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        default_ttl_seconds: float = 600.0,
        sweep_every: int = 100,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.default_ttl_seconds = default_ttl_seconds
        self.sweep_every = max(1, sweep_every)
        self._writes_since_sweep = 0
        self._lock = RLock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(namespace: str, payload: dict[str, Any]) -> str:
        """Compute deterministic hash key for a query dictionary."""
        normalized = _normalize_cache_value({"ns": namespace, "payload": payload})
        raw = json.dumps(normalized, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def cleanup_expired(self, *, now: float | None = None) -> int:
        """Delete expired or corrupt cache files and return count removed."""
        cutoff = time.time() if now is None else now
        removed = 0
        with self._lock:
            for path in self.cache_dir.glob("*.json"):
                try:
                    blob = json.loads(path.read_text(encoding="utf-8"))
                    if float(blob.get("expires_at", 0.0)) < cutoff:
                        path.unlink(missing_ok=True)
                        removed += 1
                except Exception:
                    path.unlink(missing_ok=True)
                    removed += 1
        return removed

    def get(self, key: str) -> Any | None:
        """Return cached value if present and unexpired, else None."""
        path = self._entry_path(key)
        with self._lock:
            if not path.exists():
                self.misses += 1
                return None
            try:
                blob = json.loads(path.read_text(encoding="utf-8"))
                if float(blob.get("expires_at", 0.0)) < time.time():
                    path.unlink(missing_ok=True)
                    self.misses += 1
                    return None
                self.hits += 1
                return blob.get("value")
            except Exception:
                self.misses += 1
                return None

    def set(self, key: str, value: Any, *, ttl_seconds: float | None = None) -> None:
        """Store a JSON-serializable value with expiration timestamp."""
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        blob = {"expires_at": time.time() + max(1.0, ttl), "value": value}
        path = self._entry_path(key)
        with self._lock:
            path.write_text(json.dumps(blob, default=str), encoding="utf-8")
            self._writes_since_sweep += 1
            if self._writes_since_sweep >= self.sweep_every:
                self._writes_since_sweep = 0
                self.cleanup_expired()


class CircuitBreaker:
    """Simple state-machine circuit breaker (closed -> open -> half_open)."""

    def __init__(
        self, *, failure_threshold: int = 3, recovery_timeout_seconds: float = 30.0
    ) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_timeout_seconds = max(1.0, recovery_timeout_seconds)
        self._lock = RLock()
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> str:
        """Return 'closed', 'open', or 'half_open'."""
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if (time.monotonic() - self._opened_at) >= self.recovery_timeout_seconds:
                return "half_open"
            return "open"

    def allow_request(self) -> bool:
        """Return True if an upstream attempt is permitted."""
        return self.state in {"closed", "half_open"}

    def record_success(self) -> None:
        """Reset failure counters and close circuit after successful call."""
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        """Increment failure count and open circuit when threshold is reached."""
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = time.monotonic()


_BREAKERS: dict[str, CircuitBreaker] = {}
_BREAKERS_LOCK = RLock()


def get_circuit_breaker(name: str) -> CircuitBreaker:
    """Retrieve or create a named process-level CircuitBreaker."""
    with _BREAKERS_LOCK:
        if name not in _BREAKERS:
            _BREAKERS[name] = CircuitBreaker()
        return _BREAKERS[name]
