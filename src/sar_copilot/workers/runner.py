"""Standalone background worker entrypoint (Celery+Redis or local watcher)."""

from __future__ import annotations

import argparse
import logging
import signal
import time

from sar_copilot.core.config import get_settings
from sar_copilot.core.logging import configure_logging
from sar_copilot.workers.celery_app import celery_app
from sar_copilot.workers.queue import PersistentJobStore

logger = logging.getLogger(__name__)


def main() -> None:
    """Run Celery worker when JOB_BACKEND=celery, else monitor local job store."""
    parser = argparse.ArgumentParser(description="SAR + InSAR background worker.")
    parser.add_argument(
        "--mode",
        choices=["auto", "celery", "local"],
        default="auto",
        help="Worker execution mode (default reads Settings.job_backend).",
    )
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(
        level=settings.log_level,
        json_format=settings.log_json or settings.app_env == "production",
    )

    mode = settings.job_backend if args.mode == "auto" else args.mode
    if mode == "celery":
        logger.info(
            "Starting Celery worker (broker=%s, concurrency=%d)",
            settings.celery_broker_url,
            args.concurrency,
        )
        celery_app.worker_main(
            [
                "worker",
                f"--loglevel={settings.log_level}",
                f"--concurrency={args.concurrency}",
                "-Q",
                "sar_insar_default",
            ]
        )
        return

    store = PersistentJobStore(settings.data_dir / "jobs")
    running = True

    def _handle_stop(signum: int, _frame: object) -> None:
        nonlocal running
        logger.info("Worker received signal %s; shutting down.", signum)
        running = False

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    logger.info("Local SAR + InSAR worker watcher started (jobs_dir=%s)", store.jobs_dir)
    while running:
        time.sleep(2.0)


if __name__ == "__main__":
    main()
