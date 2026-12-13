"""Task wrappers executed by local workers or Celery + Redis workers."""

from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sar_copilot.core.config import get_settings
from sar_copilot.pipelines.geoai.terramind_runner import GeoAIInferenceRequest, TerraMindRunner
from sar_copilot.pipelines.insar.sbas_processor import (
    InSARJobConfig,
    SBASProcessor,
    _resolve_safe_subpath,
)
from sar_copilot.workers.celery_app import celery_app
from sar_copilot.workers.queue import JobRecord, PersistentJobStore
from sar_copilot.workers.watchlists import WatchlistStore, run_watchlist_once

logger = logging.getLogger(__name__)
_STORE_LOCK = threading.RLock()
_JOB_STORES: dict[tuple[str, str], PersistentJobStore] = {}


def _get_job_store(jobs_dir: Path, db_dsn: str) -> PersistentJobStore:
    """Return a cached PersistentJobStore per (jobs_dir, db_dsn) to avoid per-call allocation."""
    key = (str(jobs_dir.resolve()), db_dsn.strip())
    with _STORE_LOCK:
        store = _JOB_STORES.get(key)
        if store is None:
            store = PersistentJobStore(jobs_dir, db_dsn=db_dsn)
            _JOB_STORES[key] = store
        return store


def run_sbas_job_task(
    job_config: InSARJobConfig,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute an SBAS InSAR stack job and persist scored GeoParquet alerts."""
    processor = SBASProcessor()
    return processor.execute_sbas(job_config, work_dir=work_dir)


def _update_store_status(
    jobs_dir: Path,
    job_id: str,
    job_type: str,
    status: str,
    *,
    result: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    settings = get_settings()
    store = _get_job_store(jobs_dir, settings.postgres_dsn)
    now = datetime.now(UTC).isoformat()
    existing = store.load(job_id) or JobRecord(
        job_id=job_id,
        job_type=job_type,
        status="queued",
        created_at=now,
        updated_at=now,
    )
    store.save(
        existing.model_copy(
            update={
                "status": status,
                "result": result if result is not None else existing.result,
                "error": error,
                "updated_at": now,
            }
        )
    )


@celery_app.task(bind=True, name="sar_copilot.workers.tasks.execute_sbas_celery")
def execute_sbas_celery(self: Any, job_payload: dict[str, Any]) -> dict[str, Any]:
    """Celery task executing SBAS InSAR deformation processing via Redis."""
    settings = get_settings()
    jobs_dir = Path(job_payload.get("jobs_dir") or (settings.data_dir / "jobs"))
    job_id = str(job_payload.get("job_id") or getattr(self.request, "id", None) or "celery_sbas")

    _update_store_status(jobs_dir, job_id, "insar_sbas", "running")
    try:
        raw_out = Path(str(job_payload["output_parquet"]))
        geo_root = settings.geoparquet_dir.resolve()
        resolved_out = (raw_out if raw_out.is_absolute() else geo_root / raw_out).resolve()
        if geo_root not in resolved_out.parents:
            raise ValueError(f"output_parquet {raw_out!r} escapes {settings.geoparquet_dir}")
        safe_out = _resolve_safe_subpath(geo_root, resolved_out.name)
        cfg = InSARJobConfig(
            aoi_name=str(job_payload["aoi_name"]),
            bbox=tuple(float(v) for v in job_payload["bbox"]),  # type: ignore[arg-type]
            start_date=str(job_payload["start_date"]),
            end_date=str(job_payload["end_date"]),
            orbit_direction=job_payload.get("orbit_direction", "DESCENDING"),
            coherence_threshold=float(
                job_payload.get("coherence_threshold", settings.insar_coherence_threshold)
            ),
            min_scenes=int(job_payload.get("min_scenes", settings.insar_min_scenes)),
            alert_velocity_mm_yr=float(
                job_payload.get(
                    "alert_velocity_mm_yr", settings.insar_subsidence_alert_mm_per_year
                )
            ),
            changepoint_penalty=float(
                job_payload.get("changepoint_penalty", settings.insar_changepoint_penalty)
            ),
            output_parquet=safe_out,
            backend=job_payload.get("backend", "auto"),
            sensor=job_payload.get("sensor", "SENTINEL1_C"),
            processing_mode=job_payload.get("processing_mode", "sbas"),
            apply_tdad=bool(job_payload.get("apply_tdad", False)),
            asf_username=job_payload.get("asf_username") or settings.asf_username or None,
            asf_password=job_payload.get("asf_password") or settings.asf_password or None,
        )
        work_dir = Path(str(job_payload["work_dir"])) if job_payload.get("work_dir") else None
        result = run_sbas_job_task(cfg, work_dir=work_dir)
        _update_store_status(jobs_dir, job_id, "insar_sbas", "completed", result=result)
        return result
    except Exception as exc:
        logger.exception("Celery SBAS task %s failed", job_id)
        _update_store_status(jobs_dir, job_id, "insar_sbas", "failed", error=str(exc))
        raise


@celery_app.task(bind=True, name="sar_copilot.workers.tasks.execute_geoai_celery")
def execute_geoai_celery(self: Any, job_payload: dict[str, Any]) -> dict[str, Any]:
    """Celery task executing multimodal TerraMind GeoAI inference via Redis."""
    settings = get_settings()
    jobs_dir = Path(job_payload.get("jobs_dir") or (settings.data_dir / "jobs"))
    job_id = str(job_payload.get("job_id") or getattr(self.request, "id", None) or "celery_geoai")

    _update_store_status(jobs_dir, job_id, "geoai_predict", "running")
    try:
        runner = TerraMindRunner(
            model_id=settings.geoai_model_id,
            device=settings.geoai_device,
            weights_dir=settings.models_weights_dir,
        )
        req = GeoAIInferenceRequest(
            task=job_payload["task"],
            sar_before_path=Path(job_payload["sar_before_path"]),
            sar_after_path=Path(job_payload["sar_after_path"]),
            output_cog_path=Path(job_payload["output_cog_path"]),
            dem_path=Path(job_payload["dem_path"]) if job_payload.get("dem_path") else None,
            chip_size=int(job_payload.get("chip_size", settings.geoai_chip_size)),
            threshold=float(job_payload.get("threshold", 0.5)),
            backend=job_payload.get("backend", "auto"),
            titiler_url=settings.titiler_url,
            cog_dir=settings.cog_dir,
        )
        result = runner.predict(req)
        _update_store_status(jobs_dir, job_id, "geoai_predict", "completed", result=result)
        return result
    except Exception as exc:
        logger.exception("Celery GeoAI task %s failed", job_id)
        _update_store_status(jobs_dir, job_id, "geoai_predict", "failed", error=str(exc))
        raise


@celery_app.task(name="sar_copilot.workers.tasks.poll_watchlists_celery")
def poll_watchlists_celery() -> list[dict[str, Any]]:
    """Celery Beat scheduled task polling all active AOI monitoring watchlists."""
    settings = get_settings()
    store = WatchlistStore(settings.data_dir / "watchlists.json")
    results: list[dict[str, Any]] = []
    for item in store.list_items():
        if not item.active:
            continue
        results.append(run_watchlist_once(item, settings, store=store))
    return results
