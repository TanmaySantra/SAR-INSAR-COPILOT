"""Unit tests for SBASProcessor GeoParquet output and PersistentJobStore/JobQueueManager."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import xarray as xr

from sar_copilot.core.config import Settings, get_settings
from sar_copilot.pipelines.insar.sbas_processor import InSARJobConfig, SBASProcessor
from sar_copilot.pipelines.lake.duckdb_store import SpatialLake
from sar_copilot.schemas.common import BBox, DateRange
from sar_copilot.schemas.insar import InSARJobRequest
from sar_copilot.services.insar_service import InSARService
from sar_copilot.workers.celery_app import create_celery_app
from sar_copilot.workers.queue import JobQueueManager, PersistentJobStore
from sar_copilot.workers.tasks import execute_sbas_celery


def test_sbas_processor_executes_and_writes_queryable_geoparquet(tmp_path: Path) -> None:
    out_pq = tmp_path / "geoparquet" / "dam_sbas.parquet"
    cfg = InSARJobConfig(
        aoi_name="dam_sbas",
        bbox=(78.47, 30.37, 78.49, 30.39),
        start_date="2026-01-01",
        end_date="2026-05-01",
        output_parquet=out_pq,
        backend="synthetic",
    )
    res = SBASProcessor().execute_sbas(cfg, work_dir=tmp_path / "raw")
    assert res["status"] == "completed"
    assert res["point_count"] == 24
    assert res["critical_alerts"] >= 1
    assert out_pq.exists()

    lake = SpatialLake(out_pq.parent)
    high_risk = lake.query_high_risk_points(out_pq, max_velocity_mm_yr=-10.0, min_coherence=0.45)
    assert len(high_risk) >= 4


def test_sbas_processor_explicit_pygmtsar_raises_when_missing(tmp_path: Path) -> None:
    cfg = InSARJobConfig(
        aoi_name="strict_test",
        bbox=(77.1, 28.5, 77.3, 28.7),
        start_date="2026-01-01",
        end_date="2026-05-01",
        output_parquet=tmp_path / "out.parquet",
        backend="pygmtsar_mintpy",
    )
    with pytest.raises(ImportError, match="PyGMTSAR"):
        SBASProcessor().execute_sbas(cfg)


def test_job_queue_manager_persists_completed_and_failed_jobs(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    manager = JobQueueManager(jobs_dir, max_workers=1)
    try:
        rec = manager.submit(
            "demo_task",
            lambda x: {"doubled": x * 2},
            21,
            payload={"aoi_name": "test_aoi"},
        )
        assert rec.status in {"queued", "running", "completed"}

        done = manager.wait(rec.job_id, timeout=5.0)
        assert done is not None
        assert done.status == "completed"
        assert done.result == {"doubled": 42}

        def _boom() -> dict[str, str]:
            raise RuntimeError("synthetic worker failure")

        fail_rec = manager.submit("fail_task", _boom)
        failed = manager.wait(fail_rec.job_id, timeout=5.0)
        assert failed is not None
        assert failed.status == "failed"
        assert "synthetic worker failure" in (failed.error or "")

        # Verify persistence across a fresh PersistentJobStore instance
        reloaded = PersistentJobStore(jobs_dir).load(rec.job_id)
        assert reloaded is not None
        assert reloaded.status == "completed"
        assert reloaded.result == {"doubled": 42}
    finally:
        manager.shutdown(wait=True)


def test_celery_app_queue_and_task_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    celery_inst = create_celery_app(
        broker_url="redis://localhost:6379/0",
        result_backend="redis://localhost:6379/1",
    )
    assert celery_inst.conf.task_serializer == "json"
    assert celery_inst.conf.task_default_queue == "sar_insar_default"

    sent_calls: list[dict[str, Any]] = []
    fake_state = {"state": "STARTED", "result": None}

    class _FakeCelery:
        def send_task(self, name: str, kwargs: dict[str, Any], task_id: str) -> None:
            sent_calls.append({"name": name, "kwargs": kwargs, "task_id": task_id})

        def AsyncResult(self, task_id: str) -> SimpleNamespace:
            return SimpleNamespace(state=fake_state["state"], result=fake_state["result"])

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GEOPARQUET_DIR", str(tmp_path / "data" / "geoparquet"))
    monkeypatch.setenv("JOB_BACKEND", "celery")
    get_settings.cache_clear()
    try:
        settings: Settings = get_settings()
        manager = JobQueueManager(
            tmp_path / "data" / "jobs",
            backend="celery",
            celery_app_instance=_FakeCelery(),
        )
        svc = InSARService(settings, job_manager=manager)

        submitted = svc.submit_sbas_job(
            InSARJobRequest(
                aoi_name="celery_dam",
                bbox=BBox(min_lon=78.47, min_lat=30.37, max_lon=78.49, max_lat=30.39),
                date_range=DateRange(start_date=date(2026, 1, 1), end_date=date(2026, 5, 1)),
                backend="synthetic",
            )
        )
        assert submitted.status == "queued"
        assert len(sent_calls) == 1
        assert sent_calls[0]["name"] == "sar_copilot.workers.tasks.execute_sbas_celery"

        # Status syncs from Celery AsyncResult
        running = svc.get_job_status(submitted.job_id)
        assert running.status == "running"

        # Execute the real Celery task synchronously with eager payload
        task_kwargs = sent_calls[0]["kwargs"]
        eager_res = execute_sbas_celery.apply(kwargs=task_kwargs, task_id=submitted.job_id).get()
        assert eager_res["status"] == "completed"
        assert Path(eager_res["output_parquet"]).exists()

        fake_state["state"] = "SUCCESS"
        fake_state["result"] = eager_res
        completed = svc.get_job_status(submitted.job_id)
        assert completed.status == "completed"
    finally:
        get_settings.cache_clear()


def test_pygmtsar_mintpy_pipeline_executes_with_mocked_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slc_dir = tmp_path / "work" / "slc"
    slc_dir.mkdir(parents=True, exist_ok=True)
    for i in range(6):
        (slc_dir / f"S1A_IW_SLC_{i}.SAFE").mkdir()

    # Build a synthetic (time=6, y=4, x=4) displacement cube in mm (C-band rad -> mm)
    dates = ["2026-01-01", "2026-01-13", "2026-01-25", "2026-02-06", "2026-02-18", "2026-03-02"]
    t = np.arange(6, dtype=float)[:, None, None]
    # Negative velocity ~ -60 mm/yr on half the grid
    disp_mm = np.zeros((6, 4, 4), dtype=float)
    disp_mm[:, :2, :2] = -3.0 * t
    disp_mm[:, 2:, 2:] = -0.1 * t
    # Convert mm -> phase rad so _invert_with_mintpy Phase->mm branch converts back accurately
    phase_rad = disp_mm * (4.0 * np.pi / 55.465)

    y_coords = np.linspace(30.39, 30.37, 4)
    x_coords = np.linspace(78.47, 78.49, 4)
    unwrap_da = xr.DataArray(
        phase_rad,
        dims=("time", "y", "x"),
        coords={"time": dates, "y": y_coords, "x": x_coords},
        attrs={"crs": "EPSG:4326"},
    )
    corr_da = xr.DataArray(
        np.full((4, 4), 0.85, dtype=float),
        dims=("y", "x"),
        coords={"y": y_coords, "x": x_coords},
        attrs={"crs": "EPSG:4326"},
    )

    class _FakeStack:
        def __init__(self, workdir: str, drop_if_exists: bool = False) -> None:
            self.workdir = workdir

        def set_scenes(self, scenes: Any) -> None:
            self.scenes = scenes

        def download_orbits(self) -> None:
            pass

        def download_dem(self) -> None:
            pass

        def wavelet_coregistration(self) -> None:
            pass

        def topo_phase(self) -> None:
            pass

        def sbas_pairs(self, days: int = 90, meters: int = 150) -> list[tuple[int, int]]:
            return [(0, 1)]

        def sbas_interferograms(self) -> None:
            pass

        def sbas_unwrap(self) -> xr.DataArray:
            return unwrap_da

        def sbas_coherence(self) -> xr.DataArray:
            return corr_da

    fake_pygmtsar = ModuleType("pygmtsar")
    fake_pygmtsar.Stack = _FakeStack  # type: ignore[attr-defined]
    fake_pygmtsar.S1 = SimpleNamespace(scan_slc=lambda d: [f"scene_{i}" for i in range(6)])  # type: ignore[attr-defined]

    fake_mintpy = ModuleType("mintpy")
    fake_mintpy_cli = ModuleType("mintpy.cli")
    fake_mintpy_app = ModuleType("mintpy.cli.smallbaselineApp")
    fake_mintpy_app.main = lambda args: None  # type: ignore[attr-defined]
    fake_mintpy_utils = ModuleType("mintpy.utils")
    fake_mintpy_readfile = ModuleType("mintpy.utils.readfile")
    fake_mintpy_readfile.read = lambda p: (np.zeros((6, 4, 4)), {})  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "pygmtsar", fake_pygmtsar)
    monkeypatch.setitem(sys.modules, "mintpy", fake_mintpy)
    monkeypatch.setitem(sys.modules, "mintpy.cli", fake_mintpy_cli)
    monkeypatch.setitem(sys.modules, "mintpy.cli.smallbaselineApp", fake_mintpy_app)
    monkeypatch.setitem(sys.modules, "mintpy.utils", fake_mintpy_utils)
    monkeypatch.setitem(sys.modules, "mintpy.utils.readfile", fake_mintpy_readfile)

    out_pq = tmp_path / "geoparquet" / "real_sbas.parquet"
    cfg = InSARJobConfig(
        aoi_name="real_sbas",
        bbox=(78.47, 30.37, 78.49, 30.39),
        start_date="2026-01-01",
        end_date="2026-03-10",
        output_parquet=out_pq,
        backend="pygmtsar_mintpy",
    )
    res = SBASProcessor().execute_sbas(cfg, work_dir=tmp_path / "work")
    assert res["status"] == "completed"
    assert res["backend"] == "pygmtsar_mintpy"
    assert res["point_count"] == 16
    assert res["critical_alerts"] >= 4
    assert out_pq.exists()
