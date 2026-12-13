"""Transactional multi-replica SQL state repository (PostgreSQL / SQLite via SQLAlchemy)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    desc,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

_METADATA = MetaData()

JOBS_TABLE = Table(
    "sar_jobs",
    _METADATA,
    Column("job_id", String(128), primary_key=True),
    Column("job_type", String(64), nullable=False),
    Column("status", String(32), nullable=False),
    Column("created_at", String(64), nullable=False),
    Column("updated_at", String(64), nullable=False),
    Column("payload_json", Text, nullable=False, default="{}"),
    Column("result_json", Text, nullable=True),
    Column("error", Text, nullable=True),
)

WATCHLISTS_TABLE = Table(
    "sar_watchlists",
    _METADATA,
    Column("watchlist_id", String(64), primary_key=True),
    Column("aoi_name", String(128), nullable=False),
    Column("tenant_id", String(64), nullable=False, default="default"),
    Column("active", Boolean, nullable=False, default=True),
    Column("data_json", Text, nullable=False),
)

USAGE_TABLE = Table(
    "sar_usage_metering",
    _METADATA,
    Column("tenant_id", String(64), primary_key=True),
    Column("requests", Integer, nullable=False, default=0),
    Column("km2_processed", Float, nullable=False, default=0.0),
    Column("insar_jobs", Integer, nullable=False, default=0),
    Column("geoai_chips", Integer, nullable=False, default=0),
)

AUDIT_TABLE = Table(
    "sar_audit_events",
    _METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("timestamp", String(64), nullable=False),
    Column("tenant_id", String(64), nullable=False),
    Column("user_id", String(128), nullable=False),
    Column("action", String(128), nullable=False),
    Column("data_json", Text, nullable=False),
)

SESSIONS_TABLE = Table(
    "sar_copilot_sessions",
    _METADATA,
    Column("session_id", String(128), primary_key=True),
    Column("updated_at", String(64), nullable=False),
    Column("state_json", Text, nullable=False),
)

_ENGINES: dict[str, Engine] = {}


def get_state_engine(dsn: str) -> Engine:
    """Create or return a cached SQLAlchemy Engine with schema initialized."""
    normalized = dsn.strip()
    if normalized.startswith("postgresql://"):
        normalized = normalized.replace("postgresql://", "postgresql+psycopg://", 1)

    if normalized in _ENGINES:
        return _ENGINES[normalized]

    kwargs: dict[str, Any] = {"future": True, "pool_pre_ping": True}
    if normalized.startswith("sqlite:///:memory:"):
        kwargs["connect_args"] = {"check_same_thread": False}
        kwargs["poolclass"] = StaticPool
    elif normalized.startswith("sqlite:///"):
        db_file = Path(normalized.removeprefix("sqlite:///"))
        db_file.parent.mkdir(parents=True, exist_ok=True)
        kwargs["connect_args"] = {"check_same_thread": False}

    engine = create_engine(normalized, **kwargs)
    _METADATA.create_all(engine)
    _ENGINES[normalized] = engine
    return engine


class SQLStateStore:
    """Shared transactional operations backing jobs, watchlists, metering, audit, & sessions."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self.engine = get_state_engine(dsn)

    # --- Jobs ---
    def save_job(self, record: dict[str, Any]) -> None:
        jid = str(record["job_id"])
        row = {
            "job_id": jid,
            "job_type": str(record["job_type"]),
            "status": str(record["status"]),
            "created_at": str(record["created_at"]),
            "updated_at": str(record["updated_at"]),
            "payload_json": json.dumps(record.get("payload", {}), default=str),
            "result_json": (
                json.dumps(record["result"], default=str)
                if record.get("result") is not None
                else None
            ),
            "error": record.get("error"),
        }
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(JOBS_TABLE.c.job_id).where(JOBS_TABLE.c.job_id == jid)
            ).first()
            if existing:
                conn.execute(JOBS_TABLE.update().where(JOBS_TABLE.c.job_id == jid).values(**row))
            else:
                conn.execute(JOBS_TABLE.insert().values(**row))

    def load_job(self, job_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(JOBS_TABLE).where(JOBS_TABLE.c.job_id == job_id)
            ).mappings().first()
        if not row:
            return None
        return {
            "job_id": row["job_id"],
            "job_type": row["job_type"],
            "status": row["status"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "payload": json.loads(row["payload_json"] or "{}"),
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "error": row["error"],
        }

    def list_jobs(self, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 1000))
        safe_offset = max(0, offset)
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    select(JOBS_TABLE)
                    .order_by(desc(JOBS_TABLE.c.created_at))
                    .limit(safe_limit)
                    .offset(safe_offset)
                )
                .mappings()
                .all()
            )
        return [
            {
                "job_id": r["job_id"],
                "job_type": r["job_type"],
                "status": r["status"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "payload": json.loads(r["payload_json"] or "{}"),
                "result": json.loads(r["result_json"]) if r["result_json"] else None,
                "error": r["error"],
            }
            for r in rows
        ]

    # --- Watchlists ---
    def save_watchlist(self, item: dict[str, Any]) -> None:
        wid = str(item["watchlist_id"])
        values = {
            "watchlist_id": wid,
            "aoi_name": str(item["aoi_name"]),
            "tenant_id": str(item.get("tenant_id", "default")),
            "active": bool(item.get("active", True)),
            "data_json": json.dumps(item, default=str),
        }
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(WATCHLISTS_TABLE.c.watchlist_id).where(
                    WATCHLISTS_TABLE.c.watchlist_id == wid
                )
            ).first()
            if existing:
                conn.execute(
                    WATCHLISTS_TABLE.update()
                    .where(WATCHLISTS_TABLE.c.watchlist_id == wid)
                    .values(**values)
                )
            else:
                conn.execute(WATCHLISTS_TABLE.insert().values(**values))

    def get_watchlist(self, watchlist_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    select(WATCHLISTS_TABLE.c.data_json).where(
                        WATCHLISTS_TABLE.c.watchlist_id == watchlist_id
                    )
                )
                .first()
            )
        return dict(json.loads(row[0])) if row else None

    def list_watchlists(self, *, tenant_id: str | None = None) -> list[dict[str, Any]]:
        stmt = select(WATCHLISTS_TABLE.c.data_json)
        if tenant_id is not None:
            stmt = stmt.where(WATCHLISTS_TABLE.c.tenant_id == tenant_id)
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).all()
        return [dict(json.loads(r[0])) for r in rows]

    def delete_watchlist(self, watchlist_id: str) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(
                delete(WATCHLISTS_TABLE).where(WATCHLISTS_TABLE.c.watchlist_id == watchlist_id)
            )
        return bool(res.rowcount and res.rowcount > 0)

    # --- Usage Metering & Audit ---
    def record_usage_and_audit(self, entry: dict[str, Any]) -> None:
        tid = str(entry["tenant_id"])
        with self.engine.begin() as conn:
            conn.execute(
                AUDIT_TABLE.insert().values(
                    timestamp=str(entry["timestamp"]),
                    tenant_id=tid,
                    user_id=str(entry["user_id"]),
                    action=str(entry["action"]),
                    data_json=json.dumps(entry, default=str),
                )
            )
            cur = (
                conn.execute(select(USAGE_TABLE).where(USAGE_TABLE.c.tenant_id == tid))
                .mappings()
                .first()
            )
            if cur:
                conn.execute(
                    USAGE_TABLE.update()
                    .where(USAGE_TABLE.c.tenant_id == tid)
                    .values(
                        requests=int(cur["requests"]) + 1,
                        km2_processed=round(
                            float(cur["km2_processed"]) + float(entry.get("km2_processed", 0.0)),
                            3,
                        ),
                        insar_jobs=int(cur["insar_jobs"]) + int(entry.get("insar_jobs", 0)),
                        geoai_chips=int(cur["geoai_chips"]) + int(entry.get("geoai_chips", 0)),
                    )
                )
            else:
                conn.execute(
                    USAGE_TABLE.insert().values(
                        tenant_id=tid,
                        requests=1,
                        km2_processed=round(float(entry.get("km2_processed", 0.0)), 3),
                        insar_jobs=int(entry.get("insar_jobs", 0)),
                        geoai_chips=int(entry.get("geoai_chips", 0)),
                    )
                )

    def get_usage(self, tenant_id: str | None = None) -> dict[str, Any]:
        stmt = select(USAGE_TABLE)
        if tenant_id is not None:
            stmt = stmt.where(USAGE_TABLE.c.tenant_id == tenant_id)
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        out = {
            str(r["tenant_id"]): {
                "requests": int(r["requests"]),
                "km2_processed": float(r["km2_processed"]),
                "insar_jobs": int(r["insar_jobs"]),
                "geoai_chips": int(r["geoai_chips"]),
            }
            for r in rows
        }
        if tenant_id is not None and tenant_id not in out:
            return {tenant_id: {}}
        return out

    def list_audit_logs(
        self, *, tenant_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        stmt = select(AUDIT_TABLE.c.data_json).order_by(desc(AUDIT_TABLE.c.id)).limit(limit)
        if tenant_id is not None:
            stmt = (
                select(AUDIT_TABLE.c.data_json)
                .where(AUDIT_TABLE.c.tenant_id == tenant_id)
                .order_by(desc(AUDIT_TABLE.c.id))
                .limit(limit)
            )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).all()
        return [dict(json.loads(r[0])) for r in rows]

    # --- Copilot Session Memory ---
    def save_session(self, session_id: str, updated_at: str, state: dict[str, Any]) -> None:
        raw = json.dumps(state, default=str)
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(SESSIONS_TABLE.c.session_id).where(SESSIONS_TABLE.c.session_id == session_id)
            ).first()
            if existing:
                conn.execute(
                    SESSIONS_TABLE.update()
                    .where(SESSIONS_TABLE.c.session_id == session_id)
                    .values(updated_at=updated_at, state_json=raw)
                )
            else:
                conn.execute(
                    SESSIONS_TABLE.insert().values(
                        session_id=session_id, updated_at=updated_at, state_json=raw
                    )
                )

    def load_session(self, session_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    select(SESSIONS_TABLE.c.state_json).where(
                        SESSIONS_TABLE.c.session_id == session_id
                    )
                )
                .first()
            )
        return dict(json.loads(row[0])) if row else None
