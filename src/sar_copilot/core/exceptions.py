"""Custom domain exceptions and global FastAPI exception handlers."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse


class SarCopilotError(Exception):
    """Base domain exception for SAR + InSAR Copilot."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: str = "internal_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ResourceNotFoundError(SarCopilotError):
    """Raised when a requested raster, GeoParquet table, or job cannot be found."""

    status_code = status.HTTP_404_NOT_FOUND
    error_code = "not_found"


class ValidationDomainError(SarCopilotError):
    """Raised when geospatial inputs (bbox, CRS, date range) fail domain validation."""

    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    error_code = "validation_error"


class ExternalServiceError(SarCopilotError):
    """Raised when STAC, ASF, TiTiler, or LLM endpoints fail."""

    status_code = status.HTTP_502_BAD_GATEWAY
    error_code = "external_service_error"


class UnauthorizedError(SarCopilotError):
    """Raised when API key or bearer authentication fails."""

    status_code = status.HTTP_401_UNAUTHORIZED
    error_code = "unauthorized"


def register_exception_handlers(app: FastAPI) -> None:
    """Attach global domain and fallback exception handlers to the FastAPI app."""

    @app.exception_handler(SarCopilotError)
    async def _domain_error_handler(_: Request, exc: SarCopilotError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.error_code,
                "message": exc.message,
                "details": exc.details,
            },
        )
