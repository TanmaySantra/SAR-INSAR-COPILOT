"""Aggregates all API v1 route modules."""

from fastapi import APIRouter

from sar_copilot.api.v1.routes import copilot, geoai, health, insar, lake, stac

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(stac.router)
api_router.include_router(geoai.router)
api_router.include_router(insar.router)
api_router.include_router(lake.router)
api_router.include_router(copilot.router)
