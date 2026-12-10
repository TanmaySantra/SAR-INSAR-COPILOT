"""Persistent background job queue manager supporting local threads & Celery/Redis."""

from __future__ import annotations

import contextlib
import logging
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

JobStatus = Literal["queued", "running", "completed", "failed"]

_CELERY_STATUS_MAP: dict[str, JobStatus] = {
    "PENDING": "queued",
    "RECEIVED": "queued",
    "STARTED": "running",
    "RETRY": "running",
    "SUCCESS": "completed",
    "FAILURE": "failed",
    "REVOKED": "failed",
}


class JobRecord(BaseModel):
    """Persistent state snapshot for an asynchronous background job."""

    job_id: str
    job_type: str
    status: JobStatus = "queued"
    created_at: str
    updated_at: str
    payload: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None


class PersistentJobStore:
    """Thread-safe JSON-backed job registry surviving process restarts."""

    def __init__(self, jobs_dir: Path) -> None:
        self.jobs_dir = jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def save(self, record: JobRecord) -> JobRecord:
        """Persist a JobRecord atomically to disk."""
        with self._lock:
            target = self._path(record.job_id)
            tmp_path = target.with_suffix(".json.tmp")
            tmp_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
            tmp_path.replace(target)
        return record

    def load(self, job_id: str) -> JobRecord | None:
        """Load a JobRecord by ID if it exists."""
        target = self._path(job_id)
        with self._lock:
            if not target.exists():
                return None
            return JobRecord.model_validate_json(target.read_text(encoding="utf-8"))

    def list_all(self) -> list[JobRecord]:
        """Return all persisted job records sorted newest first."""
        with self._lock:
            records = [
                JobRecord.model_validate_json(p.read_text(encoding="utf-8"))
                for p in self.jobs_dir.glob("*.json")
            ]
        return sorted(records, key=lambda r: r.created_at, reverse=True)


class JobQueueManager:
    """Executes background tasks locally or via Redis-backed Celery workers."""

    def __init__(
        self,
        jobs_dir: Path,
        max_workers: int = 2,
        *,
        backend: Literal["local", "celery"] = "local",
        celery_app_instance: Any | None = None,
    ) -> None:
        self.store = PersistentJobStore(jobs_dir)
        self.backend = backend
        self._celery_app = celery_app_instance
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="sar-job")
        self._futures: dict[str, Future[Any]] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(UTC).isoformat()

    def _get_celery(self) -> Any:
        if self._celery_app is not None:
            return self._celery_app
        from sar_copilot.workers.celery_app import celery_app

        self._celery_app = celery_app
        return celery_app

    def submit_celery(
        self,
        job_type: str,
        task_name: str,
        *,
        task_kwargs: dict[str, Any],
        payload: dict[str, Any] | None = None,
        job_id: str | None = None,
    ) -> JobRecord:
        """Dispatch a task to Celery/Redis while persisting local job metadata."""
        jid = job_id or f"{job_type}_{uuid.uuid4().hex[:12]}"
        now = self._now_iso()
        record = JobRecord(
            job_id=jid,
            job_type=job_type,
            status="queued",
            created_at=now,
            updated_at=now,
            payload=payload or {},
        )
        self.store.save(record)

        celery_client = self._get_celery()
        enriched_kwargs = dict(task_kwargs)
        if "job_payload" in enriched_kwargs and isinstance(enriched_kwargs["job_payload"], dict):
            enriched_kwargs["job_payload"] = {
                **enriched_kwargs["job_payload"],
                "job_id": jid,
                "jobs_dir": str(self.store.jobs_dir),
            }
        celery_client.send_task(task_name, kwargs=enriched_kwargs, task_id=jid)
        return record

    def submit(
        self,
        job_type: str,
        fn: Callable[..., dict[str, Any]],
        *args: Any,
        payload: dict[str, Any] | None = None,
        job_id: str | None = None,
        **kwargs: Any,
    ) -> JobRecord:
        """Enqueue a background task locally and return the queued JobRecord immediately."""
        jid = job_id or f"{job_type}_{uuid.uuid4().hex[:12]}"
        now = self._now_iso()
        record = JobRecord(
            job_id=jid,
            job_type=job_type,
            status="queued",
            created_at=now,
            updated_at=now,
            payload=payload or {},
        )
        self.store.save(record)

        def _runner() -> dict[str, Any]:
            current = self.store.load(jid) or record
            self.store.save(
                current.model_copy(update={"status": "running", "updated_at": self._now_iso()})
            )
            try:
                res = fn(*args, **kwargs)
                latest = self.store.load(jid) or current
                self.store.save(
                    latest.model_copy(
                        update={
                            "status": "completed",
                            "result": res,
                            "updated_at": self._now_iso(),
                        }
                    )
                )
                return res
            except Exception as exc:
                logger.exception("Background job %s failed", jid)
                latest = self.store.load(jid) or current
                self.store.save(
                    latest.model_copy(
                        update={
                            "status": "failed",
                            "error": str(exc),
                            "updated_at": self._now_iso(),
                        }
                    )
                )
                raise

        future = self._executor.submit(_runner)
        with self._lock:
            self._futures[jid] = future
        return record

    def get(self, job_id: str) -> JobRecord | None:
        """Fetch current persistent state of a job, syncing Celery AsyncResult if enabled."""
        record = self.store.load(job_id)
        if record is None:
            return None

        if self.backend == "celery" and record.status in {"queued", "running"}:
            with contextlib.suppress(Exception):
                async_res = self._get_celery().AsyncResult(job_id)
                mapped = _CELERY_STATUS_MAP.get(str(async_res.state), record.status)
                updates: dict[str, Any] = {}
                if mapped != record.status:
                    updates["status"] = mapped
                    updates["updated_at"] = self._now_iso()
                if mapped == "completed" and isinstance(async_res.result, dict):
                    updates["result"] = async_res.result
                elif mapped == "failed" and async_res.result is not None:
                    updates["error"] = str(async_res.result)
                if updates:
                    record = self.store.save(record.model_copy(update=updates))
        return record

    def list_jobs(self) -> list[JobRecord]:
        """List all persisted jobs."""
        return self.store.list_all()

    def wait(self, job_id: str, timeout: float = 15.0) -> JobRecord | None:
        """Wait for an active job future or Celery AsyncResult to complete."""
        with self._lock:
            future = self._futures.get(job_id)
        if future is not None:
            with contextlib.suppress(Exception):
                future.result(timeout=timeout)
        elif self.backend == "celery":
            with contextlib.suppress(Exception):
                self._get_celery().AsyncResult(job_id).get(timeout=timeout)
        return self.get(job_id)

    def shutdown(self, wait: bool = True) -> None:
        """Shutdown local background worker pool cleanly."""
        self._executor.shutdown(wait=wait)
