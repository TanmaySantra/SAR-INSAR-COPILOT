"""Persistent AOI watchlist store and recurring Sentinel-1 monitoring runner."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from sar_copilot.core.config import Settings
from sar_copilot.pipelines.insar.sbas_processor import InSARJobConfig, SBASProcessor
from sar_copilot.workers.notifications import NotificationChannel, dispatch_notification


class WatchlistItem(BaseModel):
    """Registered recurring AOI monitoring schedule."""

    watchlist_id: str
    aoi_name: str
    tenant_id: str = "default"
    bbox: list[float]
    revisit_days: int = Field(default=6, ge=1, le=60)
    alert_velocity_mm_yr: float = -10.0
    orbit_direction: Literal["ASCENDING", "DESCENDING"] = "DESCENDING"
    notify_channels: list[NotificationChannel] = Field(default_factory=lambda: ["webhook"])
    webhook_url: str = ""
    email_to: str = ""
    dry_run_notifications: bool = True
    active: bool = True
    created_at: str
    last_run_at: str | None = None
    last_critical_count: int = 0


class WatchlistStore:
    """Thread-safe Watchlist persistence backed by SQL (Postgres/SQLite) or JSON."""

    def __init__(self, path: Path, *, db_dsn: str = "") -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._sql = None
        if db_dsn.strip():
            from sar_copilot.core.state_db import SQLStateStore

            self._sql = SQLStateStore(db_dsn.strip())

    def _read_all_unlocked(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        return dict(json.loads(self.path.read_text(encoding="utf-8")))

    def _write_all_unlocked(self, data: dict[str, dict[str, Any]]) -> None:
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def create(self, item: WatchlistItem) -> WatchlistItem:
        if self._sql is not None:
            self._sql.save_watchlist(item.model_dump())
            return item
        with self._lock:
            data = self._read_all_unlocked()
            data[item.watchlist_id] = item.model_dump()
            self._write_all_unlocked(data)
        return item

    def list_items(self, *, tenant_id: str | None = None) -> list[WatchlistItem]:
        if self._sql is not None:
            return [WatchlistItem(**row) for row in self._sql.list_watchlists(tenant_id=tenant_id)]
        with self._lock:
            data = self._read_all_unlocked()
        items = [WatchlistItem(**v) for v in data.values()]
        if tenant_id is not None:
            items = [item for item in items if item.tenant_id == tenant_id]
        return items

    def get(self, watchlist_id: str) -> WatchlistItem | None:
        if self._sql is not None:
            raw = self._sql.get_watchlist(watchlist_id)
            return WatchlistItem(**raw) if raw else None
        with self._lock:
            data = self._read_all_unlocked()
            raw = data.get(watchlist_id)
        return WatchlistItem(**raw) if raw else None

    def delete(self, watchlist_id: str) -> bool:
        if self._sql is not None:
            return self._sql.delete_watchlist(watchlist_id)
        with self._lock:
            data = self._read_all_unlocked()
            if watchlist_id not in data:
                return False
            del data[watchlist_id]
            self._write_all_unlocked(data)
        return True

    def update_run_status(self, watchlist_id: str, *, critical_count: int) -> WatchlistItem | None:
        if self._sql is not None:
            raw = self._sql.get_watchlist(watchlist_id)
            if not raw:
                return None
            raw["last_run_at"] = datetime.now(UTC).isoformat()
            raw["last_critical_count"] = int(critical_count)
            self._sql.save_watchlist(raw)
            return WatchlistItem(**raw)
        with self._lock:
            data = self._read_all_unlocked()
            raw = data.get(watchlist_id)
            if not raw:
                return None
            raw["last_run_at"] = datetime.now(UTC).isoformat()
            raw["last_critical_count"] = int(critical_count)
            self._write_all_unlocked(data)
            return WatchlistItem(**raw)


def create_watchlist_record(
    *,
    aoi_name: str,
    bbox: list[float],
    tenant_id: str = "default",
    revisit_days: int = 6,
    alert_velocity_mm_yr: float = -10.0,
    orbit_direction: Literal["ASCENDING", "DESCENDING"] = "DESCENDING",
    notify_channels: list[NotificationChannel] | None = None,
    webhook_url: str = "",
    email_to: str = "",
    dry_run_notifications: bool = True,
) -> WatchlistItem:
    """Construct a validated WatchlistItem with generated ID and timestamp."""
    return WatchlistItem(
        watchlist_id=f"wl_{uuid4().hex[:10]}",
        aoi_name=aoi_name,
        tenant_id=tenant_id,
        bbox=bbox,
        revisit_days=revisit_days,
        alert_velocity_mm_yr=alert_velocity_mm_yr,
        orbit_direction=orbit_direction,
        notify_channels=notify_channels or ["webhook"],
        webhook_url=webhook_url,
        email_to=email_to,
        dry_run_notifications=dry_run_notifications,
        created_at=datetime.now(UTC).isoformat(),
    )


def run_watchlist_once(
    item: WatchlistItem,
    settings: Settings,
    *,
    store: WatchlistStore | None = None,
) -> dict[str, Any]:
    """Execute one SBAS watchlist pass and dispatch notifications if critical alerts fire."""
    now = datetime.now(UTC).date()
    start = now.replace(month=max(1, now.month - 2) if now.month > 2 else 1)
    out_parquet = settings.geoparquet_dir / f"{item.aoi_name}_insar.parquet"
    cfg = InSARJobConfig(
        aoi_name=item.aoi_name,
        bbox=(item.bbox[0], item.bbox[1], item.bbox[2], item.bbox[3]),
        start_date=start.isoformat(),
        end_date=now.isoformat(),
        orbit_direction=item.orbit_direction,
        coherence_threshold=settings.insar_coherence_threshold,
        min_scenes=settings.insar_min_scenes,
        alert_velocity_mm_yr=item.alert_velocity_mm_yr,
        output_parquet=out_parquet,
        backend="auto",
    )
    summary = SBASProcessor().execute_sbas(cfg, work_dir=settings.raw_dir / item.aoi_name)
    critical_count = int(summary.get("critical_alerts", 0))

    dispatches: list[dict[str, Any]] = []
    if critical_count > 0:
        for ch in item.notify_channels:
            dispatches.append(
                dispatch_notification(
                    channel=ch,
                    aoi_name=item.aoi_name,
                    critical_count=critical_count,
                    max_velocity_mm_yr=item.alert_velocity_mm_yr * 1.5,
                    target_url=item.webhook_url,
                    email_to=item.email_to,
                    dry_run=item.dry_run_notifications,
                    details=summary,
                )
            )

    if store is not None:
        store.update_run_status(item.watchlist_id, critical_count=critical_count)

    return {
        "watchlist_id": item.watchlist_id,
        "aoi_name": item.aoi_name,
        "sbas_summary": summary,
        "notifications": dispatches,
    }
