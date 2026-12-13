"""Multi-tenant usage metering (processed km2/jobs/chips) and compliance audit logging."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any


class UsageAuditLogger:
    """Audit trail and tenant usage metering backed by SQL (Postgres/SQLite) or JSONL."""

    def __init__(self, audit_dir: Path, *, db_dsn: str = "") -> None:
        self.audit_dir = audit_dir
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.audit_log_path = self.audit_dir / "audit_log.jsonl"
        self.usage_path = self.audit_dir / "usage_metering.json"
        self._lock = RLock()
        self._sql = None
        if db_dsn.strip():
            from sar_copilot.core.state_db import SQLStateStore

            self._sql = SQLStateStore(db_dsn.strip())

    def record_event(
        self,
        *,
        tenant_id: str,
        user_id: str,
        action: str,
        resource: str = "",
        km2_processed: float = 0.0,
        insar_jobs: int = 0,
        geoai_chips: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append an audit log entry and accumulate tenant metering counters."""
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "tenant_id": tenant_id,
            "user_id": user_id,
            "action": action,
            "resource": resource,
            "km2_processed": round(float(km2_processed), 3),
            "insar_jobs": int(insar_jobs),
            "geoai_chips": int(geoai_chips),
            "metadata": metadata or {},
        }
        if self._sql is not None:
            self._sql.record_usage_and_audit(entry)
            return entry
        with self._lock:
            with self.audit_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")

            usage = self._load_usage_unlocked()
            bucket = usage.setdefault(
                tenant_id,
                {"requests": 0, "km2_processed": 0.0, "insar_jobs": 0, "geoai_chips": 0},
            )
            bucket["requests"] += 1
            bucket["km2_processed"] = round(float(bucket["km2_processed"]) + km2_processed, 3)
            bucket["insar_jobs"] += int(insar_jobs)
            bucket["geoai_chips"] += int(geoai_chips)
            self.usage_path.write_text(json.dumps(usage, indent=2), encoding="utf-8")
        return entry

    def _load_usage_unlocked(self) -> dict[str, dict[str, Any]]:
        if not self.usage_path.exists():
            return {}
        return dict(json.loads(self.usage_path.read_text(encoding="utf-8")))

    def get_usage(self, tenant_id: str | None = None) -> dict[str, Any]:
        """Return aggregated metering totals across all or a specific tenant."""
        if self._sql is not None:
            return self._sql.get_usage(tenant_id=tenant_id)
        with self._lock:
            usage = self._load_usage_unlocked()
            if tenant_id is not None:
                return {tenant_id: usage.get(tenant_id, {})}
            return usage

    def list_audit_logs(
        self, *, tenant_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Read latest audit records, optionally filtered by tenant_id."""
        if self._sql is not None:
            return self._sql.list_audit_logs(tenant_id=tenant_id, limit=limit)
        if not self.audit_log_path.exists():
            return []
        with self._lock:
            lines = self.audit_log_path.read_text(encoding="utf-8").splitlines()
        events = [json.loads(ln) for ln in lines if ln.strip()]
        if tenant_id is not None:
            events = [e for e in events if e.get("tenant_id") == tenant_id]
        return list(reversed(events[-limit:]))
