"""Lean FastAPI application entrypoint."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from sar_copilot import __version__
from sar_copilot.api.v1.router import api_router
from sar_copilot.core.config import get_settings
from sar_copilot.core.exceptions import register_exception_handlers
from sar_copilot.core.lifespan import lifespan
from sar_copilot.core.metrics import METRICS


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

    @application.middleware("http")
    async def _metrics_middleware(request: Request, call_next: Any) -> Any:
        t0 = time.perf_counter()
        response = await call_next(request)
        METRICS.observe_http(request.url.path, response.status_code, time.perf_counter() - t0)
        return response

    register_exception_handlers(application)
    application.include_router(api_router, prefix=settings.api_prefix)

    @application.get("/favicon.ico", include_in_schema=False)
    def _favicon() -> Response:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
            'stroke="#38bdf8" stroke-width="2">'
            '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/>'
            '<line x1="12" y1="12" x2="17" y2="7"/></svg>'
        )
        return Response(
            content=svg,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    cwd_frontend = Path("frontend")
    repo_frontend = Path(__file__).resolve().parents[2] / "frontend"
    frontend_dir = cwd_frontend if cwd_frontend.is_dir() else repo_frontend
    dist_dir = frontend_dir / "dist"
    if dist_dir.is_dir() and (dist_dir / "index.html").is_file():

        @application.get("/", include_in_schema=False)
        def _serve_vue_index() -> FileResponse:
            return FileResponse(dist_dir / "index.html")

        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            application.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
    elif frontend_dir.is_dir():

        @application.get("/", include_in_schema=False)
        def _serve_index() -> FileResponse:
            return FileResponse(frontend_dir / "index.html")

        if (frontend_dir / "app.js").is_file():

            @application.get("/app.js", include_in_schema=False)
            def _serve_app_js() -> FileResponse:
                return FileResponse(frontend_dir / "app.js", media_type="application/javascript")

        vendor_dir = frontend_dir / "vendor"
        if vendor_dir.is_dir():
            application.mount("/vendor", StaticFiles(directory=vendor_dir), name="vendor")

    return application


app = create_app()
