"""FastMCP server exposing STAC, DuckDB Spatial, GeoAI, and InSAR tools to AI agents."""

from __future__ import annotations

from typing import Any, Literal

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - mcp < 2.0 fallback
    from mcp.server.fastmcp import FastMCP as MCPServer

from sar_copilot.copilot.tools import CopilotToolset


def build_mcp_server(toolset: CopilotToolset | None = None) -> MCPServer:
    """Create a FastMCP/MCPServer bound to a specific CopilotToolset (for DI & testing)."""
    server = MCPServer("sar-insar-copilot")
    active_tools = toolset or CopilotToolset()

    @server.tool()
    def search_sar_scenes(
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
        return active_tools.search_sar_scenes(
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            start_date=start_date,
            end_date=end_date,
            collection=collection,
            max_items=max_items,
        )

    @server.tool()
    def query_subsidence_alerts(
        max_velocity_mm_yr: float = -10.0,
        min_coherence: float = 0.45,
        dataset: str = "demo_insar.parquet",
        limit: int = 100,
    ) -> dict[str, Any]:
        """Query InSAR GeoParquet store for coherent points exceeding subsidence thresholds."""
        return active_tools.query_subsidence_alerts(
            max_velocity_mm_yr=max_velocity_mm_yr,
            min_coherence=min_coherence,
            dataset=dataset,
            limit=limit,
        )

    @server.tool()
    def intersect_alerts_with_assets(
        asset_name: str | None = None,
        asset_type: str | None = None,
        max_velocity_mm_yr: float = -10.0,
        min_coherence: float = 0.45,
        buffer_meters: float = 0.0,
        dataset: str = "demo_insar.parquet",
        assets_dataset: str = "demo_assets.parquet",
    ) -> dict[str, Any]:
        """Join InSAR deformation points against infrastructure polygons via DuckDB Spatial."""
        return active_tools.intersect_alerts_with_assets(
            asset_name=asset_name,
            asset_type=asset_type,
            max_velocity_mm_yr=max_velocity_mm_yr,
            min_coherence=min_coherence,
            buffer_meters=buffer_meters,
            dataset=dataset,
            assets_dataset=assets_dataset,
        )

    @server.tool()
    def run_sar_change_detection(
        sar_before_path: str,
        sar_after_path: str,
        task: Literal[
            "flood_change", "construction_change", "coherence_change"
        ] = "flood_change",
        dem_path: str | None = None,
        threshold: float = 0.5,
        min_area_m2: float = 100.0,
    ) -> dict[str, Any]:
        """Run all-weather SAR change detection, emit COG, and vectorize alert polygons."""
        return active_tools.run_sar_change_detection(
            sar_before_path=sar_before_path,
            sar_after_path=sar_after_path,
            task=task,
            dem_path=dem_path,
            threshold=threshold,
            min_area_m2=min_area_m2,
        )

    @server.tool()
    def schedule_insar_stack(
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
        """Schedule an SBAS InSAR ground deformation job for an Area of Interest."""
        return active_tools.schedule_insar_stack(
            aoi_name=aoi_name,
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            start_date=start_date,
            end_date=end_date,
            orbit_direction=orbit_direction,
            backend=backend,
        )

    @server.tool()
    def get_insar_job_status(job_id: str) -> dict[str, Any]:
        """Check the execution status and results of a scheduled InSAR SBAS job."""
        return active_tools.get_insar_job_status(job_id)

    @server.tool()
    def forecast_insar_risk(
        aoi_name: str,
        horizon_days: int = 90,
        critical_displacement_mm: float = -50.0,
        rainfall_mm_recent: float = 0.0,
    ) -> dict[str, Any]:
        """Forecast displacement trajectory and Hybrid PEW+AEW early-warning level."""
        return active_tools.forecast_insar_risk(
            aoi_name=aoi_name,
            horizon_days=horizon_days,
            critical_displacement_mm=critical_displacement_mm,
            rainfall_mm_recent=rainfall_mm_recent,
        )

    @server.tool()
    def decompose_2d_los(
        asc_aoi_name: str,
        desc_aoi_name: str,
    ) -> dict[str, Any]:
        """Decompose Ascending + Descending LOS into Vertical & East-West vectors."""
        return active_tools.decompose_2d_los(
            asc_aoi_name=asc_aoi_name,
            desc_aoi_name=desc_aoi_name,
        )

    return server


mcp = build_mcp_server()

if __name__ == "__main__":
    mcp.run()
