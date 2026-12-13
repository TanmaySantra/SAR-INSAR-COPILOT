"""Integration tests for FastMCP tool registration/invocation and LangGraph Copilot loop."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from sar_copilot.copilot.agent import CopilotOrchestrator
from sar_copilot.copilot.mcp_server import build_mcp_server
from sar_copilot.copilot.tools import CopilotToolset
from sar_copilot.core.config import Settings
from sar_copilot.pipelines.ingestion.stac_client import STACIngestor
from sar_copilot.services.stac_service import STACService
from scripts.seed_demo_lake import seed_demo_lake


def _extract_mcp_json(result: Any) -> dict[str, Any]:
    """Normalize FastMCP/MCPServer call_tool return values across mcp versions."""
    structured = getattr(result, "structured_content", None) or getattr(
        result, "structuredContent", None
    )
    if isinstance(structured, dict):
        return structured
    content = getattr(result, "content", None)
    if isinstance(content, list) and content:
        text = getattr(content[0], "text", None)
        if text:
            return json.loads(text)
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return result[1]
    if isinstance(result, list) and result:
        text = getattr(result[0], "text", None)
        if text:
            return json.loads(text)
    if isinstance(result, dict):
        return result
    raise AssertionError(f"Unexpected MCP call_tool payload: {result!r}")


@pytest.mark.asyncio
async def test_fastmcp_registers_and_invokes_all_geospatial_tools(app_settings: Settings) -> None:
    seed_demo_lake(Path(app_settings.geoparquet_dir))

    mock_item = SimpleNamespace(
        id="S1A_MCP_TEST",
        collection_id="sentinel-1-rtc",
        datetime=datetime(2026, 5, 10, 6, 0, tzinfo=UTC),
        bbox=[77.1, 28.5, 77.3, 28.7],
        assets={"vv": SimpleNamespace(href="https://example.org/vv.tif")},
    )
    fake_catalog = SimpleNamespace(
        search=lambda **kwargs: SimpleNamespace(items=lambda: [mock_item])
    )
    stac_svc = STACService(
        app_settings,
        ingestor=STACIngestor(app_settings.stac_api_url, catalog_client=fake_catalog),
    )

    toolset = CopilotToolset(app_settings, stac_service=stac_svc)
    try:
        server = build_mcp_server(toolset)
        tools = await server.list_tools()
        tool_names = {t.name for t in tools}
        assert tool_names == {
            "search_sar_scenes",
            "query_subsidence_alerts",
            "intersect_alerts_with_assets",
            "run_sar_change_detection",
            "schedule_insar_stack",
            "get_insar_job_status",
            "forecast_insar_risk",
            "decompose_2d_los",
        }

        dam_res = _extract_mcp_json(
            await server.call_tool(
                "intersect_alerts_with_assets",
                {"asset_name": "Dam A", "max_velocity_mm_yr": -10.0, "min_coherence": 0.45},
            )
        )
        assert dam_res["count"] == 2
        assert dam_res["geojson"]["type"] == "FeatureCollection"

        stac_res = _extract_mcp_json(
            await server.call_tool(
                "search_sar_scenes",
                {
                    "min_lon": 77.1,
                    "min_lat": 28.5,
                    "max_lon": 77.3,
                    "max_lat": 28.7,
                    "start_date": "2026-05-01",
                    "end_date": "2026-05-15",
                },
            )
        )
        assert stac_res["count"] == 1
        assert stac_res["items"][0]["id"] == "S1A_MCP_TEST"

        job_res = _extract_mcp_json(
            await server.call_tool(
                "schedule_insar_stack",
                {
                    "aoi_name": "mcp_test_aoi",
                    "min_lon": 77.1,
                    "min_lat": 28.5,
                    "max_lon": 77.3,
                    "max_lat": 28.7,
                    "start_date": "2026-01-01",
                    "end_date": "2026-05-01",
                    "backend": "synthetic",
                },
            )
        )
        toolset.insar_service.job_manager.wait(job_res["job_id"], timeout=10.0)
        status_res = _extract_mcp_json(
            await server.call_tool("get_insar_job_status", {"job_id": job_res["job_id"]})
        )
        assert status_res["status"] == "completed"
    finally:
        toolset.insar_service.shutdown()


def test_langgraph_agent_executes_tool_calling_loop(app_settings: Settings) -> None:
    seed_demo_lake(Path(app_settings.geoparquet_dir))

    class _FakeToolCallingLLM:
        def bind_tools(self, tools: list[Any]) -> _FakeToolCallingLLM:
            return self

        def invoke(self, messages: list[Any]) -> AIMessage:
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            if not tool_msgs:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "intersect_alerts_with_assets",
                            "args": {
                                "asset_name": "Dam A",
                                "max_velocity_mm_yr": -15.0,
                                "min_coherence": 0.45,
                            },
                            "id": "call_dam_1",
                            "type": "tool_call",
                        }
                    ],
                )
            payload = json.loads(str(tool_msgs[-1].content))
            return AIMessage(
                content=(
                    f"Dam A has {payload['count']} critical point(s) <= -15.0 mm/yr "
                    f"(coherence >= 0.45, CRS: EPSG:4326)."
                )
            )

    toolset = CopilotToolset(app_settings)
    try:
        orchestrator = CopilotOrchestrator(
            settings=app_settings,
            toolset=toolset,
            llm=_FakeToolCallingLLM(),
        )
        result = orchestrator.handle_prompt("Show critical subsidence alerts intersecting Dam A")
        assert result["mode"] == "langgraph"
        assert len(result["tool_trace"]) == 1
        assert result["tool_trace"][0]["tool"] == "intersect_alerts_with_assets"
        assert len(result["alerts"]) == 1
        assert result["alerts"][0]["point_id"] == "ps_dam_001"
        assert result["map_layers"][0]["geojson"]["type"] == "FeatureCollection"
        assert "EPSG:4326" in result["reply"]
    finally:
        toolset.insar_service.shutdown()


@pytest.mark.parametrize(
    "module_name",
    [
        "sar_copilot.copilot.mcp_server",
        "sar_copilot.copilot.tools",
        "sar_copilot.copilot.agent",
        "sar_copilot.services.copilot_service",
    ],
)
def test_fresh_subprocess_imports_have_no_circular_import(module_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
