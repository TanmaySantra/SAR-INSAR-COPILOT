"""Aggregates all API v1 route modules."""

from fastapi import APIRouter

from sar_copilot.api.v1.routes import (
    admin,
    basemap,
    copilot,
    geoai,
    health,
    insar,
    lake,
    metrics,
    reports,
    stac,
    watchlists,
)

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(metrics.router)
api_router.include_router(basemap.router)
api_router.include_router(stac.router)
api_router.include_router(geoai.router)
api_router.include_router(insar.router)
api_router.include_router(lake.router)
api_router.include_router(copilot.router)
api_router.include_router(reports.router)
api_router.include_router(watchlists.router)
api_router.include_router(admin.router)
