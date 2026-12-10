"""Lean FastAPI application entrypoint."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from sar_copilot import __version__
from sar_copilot.api.v1.router import api_router
from sar_copilot.core.config import get_settings
from sar_copilot.core.exceptions import register_exception_handlers
from sar_copilot.core.lifespan import lifespan


def create_app() -> FastAPI:
    """Instantiate and configure the FastAPI application."""
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version=__version__,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_exception_handlers(application)
    application.include_router(api_router, prefix=settings.api_prefix)

    frontend_dir = Path("frontend")
    if frontend_dir.is_dir():

        @application.get("/", include_in_schema=False)
        def _serve_index() -> FileResponse:
            return FileResponse(frontend_dir / "index.html")

        @application.get("/app.js", include_in_schema=False)
        def _serve_app_js() -> FileResponse:
            return FileResponse(frontend_dir / "app.js", media_type="application/javascript")

    return application


app = create_app()
