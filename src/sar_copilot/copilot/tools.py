"""Service-backed toolset shared by FastMCP and the LangGraph Copilot agent."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from sar_copilot.core.config import Settings, get_settings
from sar_copilot.core.exceptions import SarCopilotError
from sar_copilot.schemas.common import BBox, DateRange
from sar_copilot.schemas.geoai import ChangeDetectionRequest
from sar_copilot.schemas.insar import (
    Decompose2DRequest,
    InSARForecastRequest,
    InSARJobRequest,
)
from sar_copilot.schemas.lake import SubsidenceQueryRequest
from sar_copilot.schemas.stac import STACSearchRequest
from sar_copilot.services.geoai_service import GeoAIService
from sar_copilot.services.insar_service import InSARService
from sar_copilot.services.lake_service import LakeService
from sar_copilot.services.stac_service import STACService


class CopilotToolset:
    """Typed geospatial tools delegating strictly to application services."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        stac_service: STACService | None = None,
        lake_service: LakeService | None = None,
        geoai_service: GeoAIService | None = None,
        insar_service: InSARService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.stac_service = stac_service or STACService(self.settings)
        self.lake_service = lake_service or LakeService(self.settings)
        self.geoai_service = geoai_service or GeoAIService(self.settings)
        self.insar_service = insar_service or InSARService(self.settings)

    def search_sar_scenes(
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
        start_date: str,
        end_date: str,
        collection: str = "sentinel-1-rtc",
        max_items: int = 10,
    ) -> dict[str, Any]:
        """Search cloud-native STAC archives for SAR, optical, or DEM scenes in an AOI."""
        try:
            res = self.stac_service.search_scenes(
                STACSearchRequest(
                    bbox=BBox(
                        min_lon=min_lon,
                        min_lat=min_lat,
                        max_lon=max_lon,
                        max_lat=max_lat,
                    ),
                    date_range=DateRange(
                        start_date=date.fromisoformat(start_date[:10]),
                        end_date=date.fromisoformat(end_date[:10]),
                    ),
                    collection=collection,
                    max_items=max_items,
                )
            )
            return res.model_dump()
        except (SarCopilotError, ValueError) as exc:
            return {"error": str(exc), "count": 0, "items": []}

    def query_subsidence_alerts(
        self,
        max_velocity_mm_yr: float = -10.0,
        min_coherence: float = 0.45,
        dataset: str = "demo_insar.parquet",
        limit: int = 100,
    ) -> dict[str, Any]:
        """Query GeoParquet via DuckDB for coherent InSAR points exceeding velocity thresholds."""
        try:
            res = self.lake_service.query_subsidence(
                SubsidenceQueryRequest(
                    dataset=dataset,
                    max_velocity_mm_yr=max_velocity_mm_yr,
                    min_coherence=min_coherence,
                    limit=limit,
                )
            )
            return res.model_dump()
        except SarCopilotError as exc:
            return {
                "error": str(exc),
                "count": 0,
                "alerts": [],
                "geojson": {"type": "FeatureCollection", "features": []},
            }

    def intersect_alerts_with_assets(
        self,
        asset_name: str | None = None,
        asset_type: str | None = None,
        max_velocity_mm_yr: float = -10.0,
        min_coherence: float = 0.45,
        buffer_meters: float = 0.0,
        dataset: str = "demo_insar.parquet",
        assets_dataset: str = "demo_assets.parquet",
    ) -> dict[str, Any]:
        """Join InSAR deformation points with infrastructure polygons using DuckDB Spatial."""
        try:
            res = self.lake_service.query_subsidence(
                SubsidenceQueryRequest(
                    dataset=dataset,
                    assets_dataset=assets_dataset,
                    asset_name=asset_name,
                    asset_type=asset_type,
                    max_velocity_mm_yr=max_velocity_mm_yr,
                    min_coherence=min_coherence,
                    buffer_meters=buffer_meters,
                )
            )
            return res.model_dump()
        except SarCopilotError as exc:
            return {
                "error": str(exc),
                "count": 0,
                "alerts": [],
                "geojson": {"type": "FeatureCollection", "features": []},
            }

    def run_sar_change_detection(
        self,
        sar_before_path: str,
        sar_after_path: str,
        task: Literal[
            "flood_change", "construction_change", "coherence_change"
        ] = "flood_change",
        dem_path: str | None = None,
        threshold: float = 0.5,
        min_area_m2: float = 100.0,
    ) -> dict[str, Any]:
        """Run all-weather SAR change detection, write COG, and vectorize alert polygons."""
        try:
            res = self.geoai_service.run_change_detection(
                ChangeDetectionRequest(
                    task=task,
                    sar_before_path=sar_before_path,
                    sar_after_path=sar_after_path,
                    dem_path=dem_path,
                    threshold=threshold,
                    min_area_m2=min_area_m2,
                )
            )
            return res.model_dump()
        except SarCopilotError as exc:
            return {"error": str(exc), "status": "failed"}

    def schedule_insar_stack(
        self,
        aoi_name: str,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
        start_date: str,
        end_date: str,
        orbit_direction: Literal["ASCENDING", "DESCENDING"] = "DESCENDING",
        backend: Literal["auto", "pygmtsar_mintpy", "synthetic"] = "auto",
    ) -> dict[str, Any]:
        """Schedule an asynchronous SBAS InSAR ground deformation job for an AOI."""
        try:
            res = self.insar_service.submit_sbas_job(
                InSARJobRequest(
                    aoi_name=aoi_name,
                    bbox=BBox(
                        min_lon=min_lon,
                        min_lat=min_lat,
                        max_lon=max_lon,
                        max_lat=max_lat,
                    ),
                    date_range=DateRange(
                        start_date=date.fromisoformat(start_date[:10]),
                        end_date=date.fromisoformat(end_date[:10]),
                    ),
                    orbit_direction=orbit_direction,
                    backend=backend,
                )
            )
            return res.model_dump()
        except (SarCopilotError, ValueError) as exc:
            return {"error": str(exc), "status": "failed"}

    def get_insar_job_status(self, job_id: str) -> dict[str, Any]:
        """Fetch status and results of a scheduled SBAS InSAR job."""
        try:
            return self.insar_service.get_job_status(job_id).model_dump()
        except SarCopilotError as exc:
            return {"error": str(exc), "job_id": job_id, "status": "not_found"}

    def forecast_insar_risk(
        self,
        aoi_name: str,
        horizon_days: int = 90,
        critical_displacement_mm: float = -50.0,
        rainfall_mm_recent: float = 0.0,
    ) -> dict[str, Any]:
        """Forecast displacement trajectory and Hybrid PEW+AEW early-warning tier."""
        try:
            res = self.insar_service.forecast_aoi(
                InSARForecastRequest(
                    aoi_name=aoi_name,
                    horizon_days=horizon_days,
                    critical_displacement_mm=critical_displacement_mm,
                    rainfall_mm_recent=rainfall_mm_recent,
                )
            )
            return res.model_dump()
        except SarCopilotError as exc:
            return {"error": str(exc), "aoi_name": aoi_name}

    def decompose_2d_los(
        self,
        asc_aoi_name: str,
        desc_aoi_name: str,
    ) -> dict[str, Any]:
        """Decompose Ascending + Descending LOS into Vertical and East-West vectors."""
        try:
            res = self.insar_service.decompose_asc_desc(
                Decompose2DRequest(
                    asc_aoi_name=asc_aoi_name,
                    desc_aoi_name=desc_aoi_name,
                )
            )
            return res.model_dump()
        except SarCopilotError as exc:
            return {"error": str(exc), "paired_count": 0}

    def as_langchain_tools(self) -> list[Any]:
        """Expose all tools as LangChain StructuredTools for LangGraph binding."""
        from langchain_core.tools import StructuredTool

        callables = [
            self.search_sar_scenes,
            self.query_subsidence_alerts,
            self.intersect_alerts_with_assets,
            self.run_sar_change_detection,
            self.schedule_insar_stack,
            self.get_insar_job_status,
            self.forecast_insar_risk,
            self.decompose_2d_los,
        ]
        return [StructuredTool.from_function(fn) for fn in callables]
