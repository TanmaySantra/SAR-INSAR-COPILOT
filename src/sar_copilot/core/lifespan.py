"""FastAPI lifespan hooks for startup initialization and clean shutdown."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from sar_copilot.core.config import get_settings
from sar_copilot.core.logging import configure_logging
from sar_copilot.services.copilot_service import CopilotService
from sar_copilot.services.geoai_service import GeoAIService
from sar_copilot.services.insar_service import InSARService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize runtime directories, logging, and shared application state."""
    settings = get_settings()
    settings.ensure_dirs()
    configure_logging(
        level=settings.log_level,
        json_format=settings.log_json or settings.app_env == "production",
    )

    geoai_service = GeoAIService(settings)
    insar_service = InSARService(settings)
    copilot_service = CopilotService(
        settings,
        geoai_service=geoai_service,
        insar_service=insar_service,
    )
    app.state.settings = settings
    app.state.geoai_service = geoai_service
    app.state.insar_service = insar_service
    app.state.copilot_service = copilot_service
    app.state.ready = True
    logger.info("Started %s in env=%s", settings.app_name, settings.app_env)
    try:
        yield
    finally:
        app.state.ready = False
        insar_service.shutdown()
        app.state.copilot_service = None
        app.state.insar_service = None
        app.state.geoai_service = None
        logger.info("Shutting down %s", settings.app_name)
