"""Shared FastAPI dependency providers."""

from __future__ import annotations

from fastapi import Depends, Request

from sar_copilot.core.config import Settings, get_settings
from sar_copilot.core.metering import UsageAuditLogger
from sar_copilot.core.security import AuthPrincipal, verify_api_key
from sar_copilot.services.copilot_service import CopilotService
from sar_copilot.services.geoai_service import GeoAIService
from sar_copilot.services.insar_service import InSARService
from sar_copilot.services.lake_service import LakeService
from sar_copilot.services.report_service import ReportService
from sar_copilot.services.stac_service import STACService


def get_app_settings(settings: Settings = Depends(get_settings)) -> Settings:  # noqa: B008
    """Provide runtime Settings for route handlers and services."""
    return settings


def require_api_key(
    principal: AuthPrincipal = Depends(verify_api_key),  # noqa: B008
) -> AuthPrincipal:
    """Enforce API key or JWT auth when configured and return AuthPrincipal."""
    return principal


def get_usage_logger(
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> UsageAuditLogger:
    """Provide UsageAuditLogger backed by Postgres/SQLite (when configured) or JSONL."""
    return UsageAuditLogger(settings.data_dir / "audit", db_dsn=settings.postgres_dsn)


def get_stac_service(settings: Settings = Depends(get_app_settings)) -> STACService:  # noqa: B008
    """Provide STACService wired with current Settings."""
    return STACService(settings)


def get_lake_service(settings: Settings = Depends(get_app_settings)) -> LakeService:  # noqa: B008
    """Provide LakeService wired with current Settings."""
    return LakeService(settings)


def get_report_service(
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> ReportService:
    """Provide ReportService wired with current Settings."""
    return ReportService(settings)


def get_geoai_service(
    request: Request,
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> GeoAIService:
    """Provide singleton GeoAIService initialized during app lifespan."""
    service = getattr(request.app.state, "geoai_service", None)
    if isinstance(service, GeoAIService):
        return service
    return GeoAIService(settings)


def get_insar_service(
    request: Request,
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> InSARService:
    """Provide singleton InSARService initialized during app lifespan."""
    service = getattr(request.app.state, "insar_service", None)
    if isinstance(service, InSARService):
        return service
    return InSARService(settings)


def get_copilot_service(
    request: Request,
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> CopilotService:
    """Provide singleton CopilotService initialized during app lifespan."""
    service = getattr(request.app.state, "copilot_service", None)
    if isinstance(service, CopilotService):
        return service
    return CopilotService(settings)
