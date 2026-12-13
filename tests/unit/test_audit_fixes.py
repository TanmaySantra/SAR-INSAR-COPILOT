"""Regression tests verifying all confirmed codebase audit fixes."""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from sar_copilot.copilot.agent import CopilotOrchestrator, SessionMemoryStore
from sar_copilot.core.cache import TTLCacheStore
from sar_copilot.core.config import Settings
from sar_copilot.core.state_db import SQLStateStore
from sar_copilot.pipelines.insar.anomaly import score_insar_dataframe
from sar_copilot.pipelines.insar.sbas_processor import InSARJobConfig, SBASProcessor
from sar_copilot.workers.queue import JobQueueManager, JobRecord, PersistentJobStore
from sar_copilot.workers.tasks import _get_job_store


def test_job_queue_prunes_completed_futures_and_paginates(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    manager = JobQueueManager(jobs_dir, max_workers=2, backend="local")
    try:
        j1 = manager.submit("t1", lambda: {"idx": 1})
        j2 = manager.submit("t2", lambda: {"idx": 2})
        j3 = manager.submit("t3", lambda: {"idx": 3})
        for j in (j1, j2, j3):
            manager.wait(j.job_id, timeout=5.0)

        # Wait briefly for finally block to pop completed future references.
        deadline = time.monotonic() + 2.0
        while manager._futures and time.monotonic() < deadline:
            time.sleep(0.02)
        assert manager._futures == {}

        page1 = manager.list_jobs(limit=2, offset=0)
        page2 = manager.list_jobs(limit=2, offset=2)
        assert len(page1) == 2
        assert len(page2) == 1
        assert {r.job_id for r in [*page1, *page2]} == {j1.job_id, j2.job_id, j3.job_id}
    finally:
        manager.shutdown(wait=True, cancel_pending=True)


def test_sql_list_jobs_supports_pagination(tmp_path: Path) -> None:
    dsn = f"sqlite:///{tmp_path / 'state.db'}"
    sql = SQLStateStore(dsn)
    for i in range(5):
        sql.save_job(
            JobRecord(
                job_id=f"job_{i:02d}",
                job_type="test",
                status="completed",
                created_at=f"2026-01-0{i + 1}T00:00:00+00:00",
                updated_at=f"2026-01-0{i + 1}T00:00:00+00:00",
            ).model_dump()
        )
    page = sql.list_jobs(limit=2, offset=1)
    assert [r["job_id"] for r in page] == ["job_03", "job_02"]


def test_celery_dispatch_failure_marks_job_failed(tmp_path: Path) -> None:
    class _BrokenCelery:
        def send_task(self, name: str, kwargs: dict, task_id: str) -> None:
            raise ConnectionError("Redis unreachable")

    manager = JobQueueManager(
        tmp_path / "jobs",
        backend="celery",
        celery_app_instance=_BrokenCelery(),
    )
    with pytest.raises(ConnectionError, match="Redis unreachable"):
        manager.submit_celery(
            "insar_sbas",
            "sar_copilot.workers.tasks.execute_sbas_celery",
            task_kwargs={"job_payload": {"aoi_name": "test"}},
            job_id="fail_dispatch_1",
        )
    rec = PersistentJobStore(tmp_path / "jobs").load("fail_dispatch_1")
    assert rec is not None
    assert rec.status == "failed"
    assert "Broker dispatch failed" in (rec.error or "")


def test_worker_store_cache_reuses_instance(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    s1 = _get_job_store(jobs_dir, "")
    s2 = _get_job_store(jobs_dir, "")
    assert s1 is s2


def test_ttl_cache_normalizes_keys_and_cleans_expired(tmp_path: Path) -> None:
    cache = TTLCacheStore(tmp_path / "cache", default_ttl_seconds=1.0, sweep_every=2)
    k1 = cache.make_key("stac", {"start": date(2026, 1, 1), "tags": {"b", "a"}})
    k2 = cache.make_key("stac", {"tags": ["a", "b"], "start": "2026-01-01"})
    assert k1 == k2

    # Write a pre-expired cache entry directly and trigger automatic sweep via set().
    stale_path = cache._entry_path("stale_entry")
    stale_payload = json.dumps({"expires_at": time.time() - 50, "value": 1})
    stale_path.write_text(stale_payload, encoding="utf-8")
    assert stale_path.exists()

    cache.set("fresh_1", {"ok": True}, ttl_seconds=60.0)
    cache.set("fresh_2", {"ok": True}, ttl_seconds=60.0)
    assert not stale_path.exists()


def test_sbas_processor_blocks_path_traversal(tmp_path: Path) -> None:
    proc = SBASProcessor()
    with pytest.raises(ValueError, match="Unsafe"):
        proc.execute_sbas(
            InSARJobConfig(
                aoi_name="../escape",
                bbox=(78.47, 30.37, 78.49, 30.39),
                start_date="2026-01-01",
                end_date="2026-05-01",
                output_parquet=tmp_path / "geoparquet" / "ok.parquet",
                backend="synthetic",
            )
        )
    with pytest.raises(ValueError, match="Unsafe"):
        proc.execute_sbas(
            InSARJobConfig(
                aoi_name="valid_aoi",
                bbox=(78.47, 30.37, 78.49, 30.39),
                start_date="2026-01-01",
                end_date="2026-05-01",
                output_parquet=tmp_path / "geoparquet" / ".." / "escape.parquet",
                backend="synthetic",
            )
        )


def test_score_insar_dataframe_empty_and_batch(tmp_path: Path) -> None:
    empty_out = score_insar_dataframe(pd.DataFrame())
    assert empty_out.empty

    df = pd.DataFrame(
        [
            {
                "point_id": "p1",
                "coherence": 0.9,
                "dates": [f"2026-01-{1 + i * 2:02d}" for i in range(6)],
                "displacement_series_mm": [0.0, -2.0, -4.0, -6.0, -8.0, -10.0],
            }
        ]
    )
    scored = score_insar_dataframe(df)
    assert scored.iloc[0]["velocity_mm_yr"] < -15.0
    assert scored.iloc[0]["severity"] == "critical"


def test_copilot_stac_parses_prompt_bbox_and_surfaces_errors(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        geoparquet_dir=tmp_path / "data" / "geoparquet",
        cog_dir=tmp_path / "data" / "cogs",
        raw_dir=tmp_path / "data" / "raw",
        models_weights_dir=tmp_path / "weights",
        llm_provider="deterministic",
        postgres_dsn=f"sqlite:///{tmp_path / 'copilot.db'}",
    )
    settings.ensure_dirs()
    recorded_args: list[dict] = []

    class _FakeToolset:
        def search_sar_scenes(self, **kwargs):
            recorded_args.append(kwargs)
            return {"count": 0, "error": "STAC endpoint timeout"}

        def get_insar_job_status(self, job_id: str):
            return {"status": "unknown"}

        def query_subsidence_alerts(self, **kwargs):
            return {"count": 0}

        def intersect_alerts_with_assets(self, **kwargs):
            return {"count": 0}

    orch = CopilotOrchestrator(settings, toolset=SimpleNamespace(**{
        "search_sar_scenes": _FakeToolset().search_sar_scenes,
        "get_insar_job_status": _FakeToolset().get_insar_job_status,
        "query_subsidence_alerts": _FakeToolset().query_subsidence_alerts,
        "intersect_alerts_with_assets": _FakeToolset().intersect_alerts_with_assets,
    }))
    res = orch.handle_prompt(
        "Search Sentinel-1 SAR scenes in bbox 72.10, 18.50, 72.40, 18.80",
        session_id="sess_audit",
    )
    assert recorded_args[0]["min_lon"] == 72.10
    assert recorded_args[0]["max_lat"] == 18.80
    assert "Unable to search" in res["reply"]
    assert "STAC endpoint timeout" in res["reply"]

    # Confirm SessionMemoryStore persisted turn without lock issues
    reloaded = SessionMemoryStore(db_dsn=settings.postgres_dsn).get("sess_audit")
    assert len(reloaded.history) == 2


def test_spatial_lake_rejects_sql_injection_strings_with_static_queries(tmp_path: Path) -> None:
    import geopandas as gpd
    from shapely.geometry import Point, Polygon

    from sar_copilot.pipelines.lake.duckdb_store import SpatialLake

    pq_dir = tmp_path / "gpq"
    lake = SpatialLake(pq_dir)
    pts_path = pq_dir / "pts.parquet"
    assets_path = pq_dir / "assets.parquet"

    gpd.GeoDataFrame(
        [
            {
                "point_id": "p1",
                "lat": 30.38,
                "lon": 78.48,
                "velocity_mm_yr": -15.0,
                "coherence": 0.9,
            },
        ],
        geometry=[Point(78.48, 30.38)],
        crs="EPSG:4326",
    ).to_parquet(pts_path)
    gpd.GeoDataFrame(
        [
            {
                "asset_id": "a1",
                "asset_name": "Dam A",
                "asset_type": "dam",
                "geometry_wkt": Polygon(
                    [(78.47, 30.37), (78.49, 30.37), (78.49, 30.39), (78.47, 30.39)]
                ).wkt,
            }
        ],
        geometry=[Polygon([(78.47, 30.37), (78.49, 30.37), (78.49, 30.39), (78.47, 30.39)])],
        crs="EPSG:4326",
    ).to_parquet(assets_path)

    # Adversarial SQL string should cleanly return 0 rows, never execute SQL syntax.
    inj = lake.query_points_intersecting_assets(
        pts_path,
        assets_path,
        asset_name="Dam A'; DROP TABLE assets; --",
        max_velocity_mm_yr=-10.0,
        buffer_meters=0.0,
    )
    assert inj == []

    # Valid buffered ST_DWithin path also works with static query + NULL optional filters.
    hit = lake.query_points_intersecting_assets(
        pts_path,
        assets_path,
        asset_name="Dam",
        buffer_meters=100.0,
    )
    assert len(hit) == 1
    assert hit[0]["point_id"] == "p1"

    hr = lake.query_high_risk_points(pts_path, bbox=(78.47, 30.37, 78.49, 30.39))
    assert len(hr) == 1


def test_shapefile_dedup_columns_prevents_collisions_and_settings_penalty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import geopandas as gpd
    from shapely.geometry import Point

    from sar_copilot.core.config import get_settings
    from sar_copilot.pipelines.insar.anomaly import analyze_deformation_series
    from sar_copilot.pipelines.lake.exports import _dedup_shapefile_columns, export_vector_artifact

    col_map = _dedup_shapefile_columns(
        ["point_id", "changepoints", "changepoint_dates", "changepoint_extra", "geometry"],
        "geometry",
    )
    assert len(set(v.upper() for v in col_map.values())) == 4
    assert all(len(v) <= 10 for v in col_map.values())

    pq = tmp_path / "colliding.parquet"
    gpd.GeoDataFrame(
        [{"changepoints": "[2]", "changepoint_dates": "['2026-02-01']", "val": 1.0}],
        geometry=[Point(78.48, 30.38)],
        crs="EPSG:4326",
    ).to_parquet(pq)
    zip_bytes, media_type, fname = export_vector_artifact(pq, export_format="shapefile_zip")
    assert media_type == "application/zip"
    assert fname.endswith(".zip")
    assert len(zip_bytes) > 0

    # Aligned batch vectorization parity with row-by-row analyze_deformation_series
    dates = [f"2026-01-{1 + i * 2:02d}" for i in range(8)]
    s1 = [0.0, -1.0, -2.0, -3.0, -7.0, -12.0, -18.0, -25.0]
    s2 = [0.0, -0.1, -0.2, -0.2, -0.3, -0.4, -0.4, -0.5]
    batch_df = score_insar_dataframe(
        pd.DataFrame(
            [
                {"point_id": "a", "coherence": 0.9, "dates": dates, "displacement_series_mm": s1},
                {"point_id": "b", "coherence": 0.95, "dates": dates, "displacement_series_mm": s2},
            ]
        )
    )
    ref1 = analyze_deformation_series(s1, dates, coherence=0.9)
    ref2 = analyze_deformation_series(s2, dates, coherence=0.95)
    assert abs(batch_df.iloc[0]["velocity_mm_yr"] - ref1.velocity_mm_yr) < 1e-2
    assert abs(batch_df.iloc[0]["acceleration_mm_yr2"] - ref1.acceleration_mm_yr2) < 1e-2
    assert batch_df.iloc[0]["severity"] == ref1.severity
    assert batch_df.iloc[1]["severity"] == ref2.severity

    # Settings changepoint_penalty env wiring
    monkeypatch.setenv("INSAR_CHANGEPOINT_PENALTY", "5.5")
    get_settings.cache_clear()
    try:
        assert get_settings().insar_changepoint_penalty == 5.5
    finally:
        get_settings.cache_clear()


def test_celery_dispatch_timeout_fails_fast(tmp_path: Path) -> None:
    class _HangingCelery:
        def send_task(self, name: str, kwargs: dict, task_id: str) -> None:
            time.sleep(0.5)

    manager = JobQueueManager(
        tmp_path / "jobs",
        backend="celery",
        celery_app_instance=_HangingCelery(),
    )
    with pytest.raises(TimeoutError):
        manager.submit_celery(
            "insar_sbas",
            "sar_copilot.workers.tasks.execute_sbas_celery",
            task_kwargs={"job_payload": {"aoi_name": "hang"}},
            job_id="hang_job_1",
            dispatch_timeout=0.05,
        )
    rec = PersistentJobStore(tmp_path / "jobs").load("hang_job_1")
    assert rec is not None
    assert rec.status == "failed"
    assert "Broker dispatch failed" in (rec.error or "")
