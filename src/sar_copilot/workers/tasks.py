"""Task wrappers executed by local workers or Celery + Redis workers."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sar_copilot.core.config import get_settings
from sar_copilot.pipelines.geoai.terramind_runner import GeoAIInferenceRequest, TerraMindRunner
from sar_copilot.pipelines.insar.sbas_processor import InSARJobConfig, SBASProcessor
from sar_copilot.workers.celery_app import celery_app
from sar_copilot.workers.queue import JobRecord, PersistentJobStore

logger = logging.getLogger(__name__)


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
    store = PersistentJobStore(jobs_dir)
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
            output_parquet=Path(str(job_payload["output_parquet"])),
            backend=job_payload.get("backend", "auto"),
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
