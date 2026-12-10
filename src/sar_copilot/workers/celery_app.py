"""Celery application configured for Redis-backed distributed GeoAI & InSAR workers."""

from __future__ import annotations

from celery import Celery

from sar_copilot.core.config import get_settings


def create_celery_app(
    broker_url: str | None = None,
    result_backend: str | None = None,
) -> Celery:
    """Create and configure a Celery instance from Settings."""
    settings = get_settings()
    app = Celery(
        "sar_copilot",
        broker=broker_url or settings.celery_broker_url,
        backend=result_backend or settings.celery_result_backend,
        include=["sar_copilot.workers.tasks"],
    )
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        enable_utc=True,
        task_track_started=True,
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        task_default_queue="sar_insar_default",
    )
    return app


celery_app = create_celery_app()
