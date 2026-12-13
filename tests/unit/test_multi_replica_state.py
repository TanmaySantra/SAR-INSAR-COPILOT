"""Multi-replica shared SQL state persistence tests across simulated independent workers/APIs."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sar_copilot.copilot.agent import SessionMemoryStore
from sar_copilot.core.config import get_settings
from sar_copilot.core.metering import UsageAuditLogger
from sar_copilot.main import create_app
from sar_copilot.workers.queue import JobRecord, PersistentJobStore
from sar_copilot.workers.watchlists import WatchlistStore, create_watchlist_record
from scripts.seed_demo_lake import seed_demo_lake


def test_shared_sql_persistence_across_independent_replicas(tmp_path: Path) -> None:
    db_dsn = f"sqlite:///{tmp_path / 'shared_state.db'}"

    # Replica 1 writes Job, Watchlist, Usage/Audit, Session
    jobs_r1 = PersistentJobStore(tmp_path / "jobs_r1", db_dsn=db_dsn)
    jobs_r1.save(
        JobRecord(
            job_id="job_sql_001",
            job_type="insar_sbas",
            status="completed",
            created_at="2026-06-01T00:00:00Z",
            updated_at="2026-06-01T00:01:00Z",
            payload={"aoi_name": "dam_x"},
            result={"critical_alerts": 3},
        )
    )

    wl_r1 = WatchlistStore(tmp_path / "wl_r1.json", db_dsn=db_dsn)
    wl_item = create_watchlist_record(aoi_name="replica_wl", bbox=[78.4, 30.3, 78.5, 30.4])
    wl_r1.create(wl_item)

    meter_r1 = UsageAuditLogger(tmp_path / "audit_r1", db_dsn=db_dsn)
    meter_r1.record_event(
        tenant_id="org_a", user_id="u1", action="insar.job", km2_processed=5.5, insar_jobs=1
    )

    sess_r1 = SessionMemoryStore(db_dsn=db_dsn)
    ctx = sess_r1.get("shared_sess")
    ctx.last_asset_name = "Dam A"
    ctx.last_max_velocity = -15.0
    sess_r1.append_turn("shared_sess", "Show Dam A alerts", "Found 1 alert.")

    # Completely fresh Replica 2 pointing to same db_dsn sees ALL state without shared JSON disk!
    jobs_r2 = PersistentJobStore(tmp_path / "jobs_r2", db_dsn=db_dsn)
    loaded_job = jobs_r2.load("job_sql_001")
    assert loaded_job is not None
    assert loaded_job.result == {"critical_alerts": 3}

    wl_r2 = WatchlistStore(tmp_path / "wl_r2.json", db_dsn=db_dsn)
    assert any(item.aoi_name == "replica_wl" for item in wl_r2.list_items())

    meter_r2 = UsageAuditLogger(tmp_path / "audit_r2", db_dsn=db_dsn)
    assert meter_r2.get_usage("org_a")["org_a"]["insar_jobs"] == 1
    assert meter_r2.list_audit_logs(tenant_id="org_a")[0]["action"] == "insar.job"

    sess_r2 = SessionMemoryStore(db_dsn=db_dsn)
    rehydrated = sess_r2.get("shared_sess")
    assert rehydrated.last_asset_name == "Dam A"
    assert len(rehydrated.history) == 2


def test_app_end_to_end_with_postgres_dsn_sqlite_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_dsn = f"sqlite:///{tmp_path / 'app_state.db'}"
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GEOPARQUET_DIR", str(tmp_path / "geoparquet"))
    monkeypatch.setenv("COG_DIR", str(tmp_path / "cogs"))
    monkeypatch.setenv("POSTGRES_DSN", db_dsn)
    get_settings.cache_clear()
    try:
        app = create_app()
        with TestClient(app) as client:
            seed_demo_lake(tmp_path / "geoparquet")
            wl_resp = client.post(
                "/api/v1/watchlists",
                json={
                    "aoi_name": "sql_dam",
                    "bbox": {
                        "min_lon": 78.47,
                        "min_lat": 30.37,
                        "max_lon": 78.49,
                        "max_lat": 30.39,
                    },
                },
            )
            assert wl_resp.status_code == 201
            chat_resp = client.post(
                "/api/v1/copilot/chat",
                json={
                    "prompt": "Show critical subsidence alerts intersecting Dam A",
                    "session_id": "sql_sess",
                },
            )
            assert chat_resp.status_code == 200
            assert len(chat_resp.json()["alerts"]) >= 1
    finally:
        get_settings.cache_clear()
