"""Health and readiness routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from sar_copilot import __version__
from sar_copilot.api.deps import get_app_settings
from sar_copilot.core.config import Settings
from sar_copilot.schemas.common import HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_app_settings)) -> HealthResponse:  # noqa: B008
    """Liveness probe."""
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=__version__,
        env=settings.app_env,
    )


@router.get("/ready", response_model=ReadinessResponse)
def ready(
    request: Request,
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> ReadinessResponse:
    """Readiness probe verifying storage directories and lifespan state."""
    checks = {
        "lifespan_ready": bool(getattr(request.app.state, "ready", False)),
        "geoparquet_dir": settings.geoparquet_dir.exists(),
        "cog_dir": settings.cog_dir.exists(),
        "models_weights_dir": settings.models_weights_dir.exists(),
    }
    return ReadinessResponse(ready=all(checks.values()), checks=checks)
