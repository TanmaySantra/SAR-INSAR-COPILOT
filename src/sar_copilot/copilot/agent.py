"""LangGraph tool-calling agent with air-gapped Ollama/vLLM and deterministic fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from sar_copilot.copilot.prompts import COPILOT_SYSTEM_PROMPT
from sar_copilot.copilot.tools import CopilotToolset
from sar_copilot.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


class _AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _extract_artifacts_from_payload(
    payload: dict[str, Any],
    *,
    tool_name: str,
    alerts: list[dict[str, Any]],
    map_layers: list[dict[str, Any]],
) -> None:
    """Extract GeoJSON layers, TiTiler URLs, and InSAR alerts from a tool output dict."""
    if isinstance(payload.get("alerts"), list):
        alerts.extend(payload["alerts"])

    geojson = payload.get("geojson")
    if isinstance(geojson, dict) and geojson.get("type") == "FeatureCollection":
        map_layers.append(
            {
                "name": f"{tool_name}_features",
                "layer_type": "geojson",
                "geojson": geojson,
            }
        )

    if payload.get("tilejson_url") or payload.get("tiles_url"):
        map_layers.append(
            {
                "name": f"{tool_name}_cog",
                "layer_type": "cog_tiles",
                "tilejson_url": payload.get("tilejson_url"),
                "tiles_url": payload.get("tiles_url"),
                "cog_url_param": payload.get("cog_url_param"),
                "bounds": payload.get("bounds"),
            }
        )


def _parse_asset_filter(prompt: str) -> tuple[str | None, str | None]:
    """Extract infrastructure asset name or type hints from a natural-language query."""
    lowered = prompt.lower()
    # Explicit named Dam/Corridor patterns like "Dam A", "Dam B", "North Pit"
    dam_match = re.search(r"\b(dam\s+[a-z0-9_-]+)\b", prompt, re.IGNORECASE)
    if dam_match:
        return dam_match.group(1), None
    if "metro" in lowered or "tunnel" in lowered:
        return None, "tunnel"
    if "mine" in lowered or "bench" in lowered or "slope" in lowered:
        return None, "mine_slope"
    if "dam" in lowered:
        return None, "dam"
    return None, None


class CopilotOrchestrator:
    """Executes tool-backed geospatial queries via LangGraph + MCP tools."""

    def __init__(
        self,
        settings: Settings | None = None,
        toolset: CopilotToolset | None = None,
        llm: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.toolset = toolset or CopilotToolset(self.settings)
        self._injected_llm = llm

    def _build_llm(self) -> Any | None:
        """Instantiate an OpenAI-compatible chat model (Ollama / vLLM / Cloud) if configured."""
        if self._injected_llm is not None:
            return self._injected_llm

        provider = self.settings.llm_provider.lower().strip()
        if provider in {"deterministic", "none", "off"}:
            return None
        if not self.settings.llm_base_url and not self.settings.llm_api_key:
            return None

        try:
            from langchain_openai import ChatOpenAI

            kwargs: dict[str, Any] = {
                "model": self.settings.llm_model,
                "api_key": self.settings.llm_api_key or "ollama",
                "temperature": 0.0,
                "timeout": 8.0,
                "max_retries": 0,
            }
            if self.settings.llm_base_url:
                kwargs["base_url"] = self.settings.llm_base_url
            return ChatOpenAI(**kwargs)
        except Exception as exc:
            logger.warning("Failed to initialize ChatOpenAI client: %s", exc)
            return None

    def _build_langgraph(self, llm_with_tools: Any, tools: list[Any]) -> Any:
        """Build a compiled LangGraph tool-calling state machine."""

        def _assistant_node(state: _AgentState) -> dict[str, list[BaseMessage]]:
            messages = [SystemMessage(content=COPILOT_SYSTEM_PROMPT), *state["messages"]]
            response = llm_with_tools.invoke(messages)
            return {"messages": [response]}

        graph = StateGraph(_AgentState)
        graph.add_node("assistant", _assistant_node)
        graph.add_node("tools", ToolNode(tools))
        graph.add_edge(START, "assistant")
        graph.add_conditional_edges("assistant", tools_condition)
        graph.add_edge("tools", "assistant")
        return graph.compile()

    def _run_langgraph(self, prompt: str, llm: Any) -> dict[str, Any]:
        """Run the LangGraph ReAct/tool-calling loop and extract structured spatial outputs."""
        tools = self.toolset.as_langchain_tools()
        llm_with_tools = llm.bind_tools(tools)
        compiled = self._build_langgraph(llm_with_tools, tools)

        final_state = compiled.invoke(
            {"messages": [HumanMessage(content=prompt)]},
            config={"recursion_limit": 8},
        )

        messages: list[BaseMessage] = final_state["messages"]
        tool_trace: list[dict[str, Any]] = []
        alerts: list[dict[str, Any]] = []
        map_layers: list[dict[str, Any]] = []

        # Map tool_call_id -> args from AIMessages for clean trace auditing.
        call_args: dict[str, dict[str, Any]] = {}
        for msg in messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    call_args[tc["id"]] = dict(tc.get("args", {}))
            elif isinstance(msg, ToolMessage):
                raw_content = msg.content
                parsed: dict[str, Any]
                if isinstance(raw_content, dict):
                    parsed = raw_content
                else:
                    try:
                        parsed = json.loads(str(raw_content))
                    except (json.JSONDecodeError, TypeError):
                        parsed = {"raw": str(raw_content)}

                tool_name = msg.name or "unknown_tool"
                tool_trace.append(
                    {
                        "tool": tool_name,
                        "args": call_args.get(msg.tool_call_id, {}),
                        "output_summary": {
                            k: parsed[k]
                            for k in ("count", "status", "job_id", "error")
                            if k in parsed
                        },
                    }
                )
                if isinstance(parsed, dict):
                    _extract_artifacts_from_payload(
                        parsed, tool_name=tool_name, alerts=alerts, map_layers=map_layers
                    )

        reply = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                reply = str(msg.content)
                break

        return {
            "reply": reply or "Completed spatial analysis.",
            "mode": "langgraph",
            "alerts": alerts,
            "map_layers": map_layers,
            "tool_trace": tool_trace,
        }

    def _run_deterministic(self, prompt: str) -> dict[str, Any]:
        """Execute deterministic service-backed tool routing when no LLM is reachable."""
        lowered = prompt.lower()
        tool_trace: list[dict[str, Any]] = []
        alerts: list[dict[str, Any]] = []
        map_layers: list[dict[str, Any]] = []

        # 1. Job status lookup
        job_match = re.search(r"\b(insar_sbas_[a-f0-9]+)\b", prompt, re.IGNORECASE)
        if job_match and ("status" in lowered or "job" in lowered):
            jid = job_match.group(1)
            res = self.toolset.get_insar_job_status(jid)
            tool_trace.append(
                {
                    "tool": "get_insar_job_status",
                    "args": {"job_id": jid},
                    "output_summary": {"status": res.get("status"), "job_id": jid},
                }
            )
            return {
                "reply": (
                    f"InSAR job `{jid}` status is `{res.get('status')}` "
                    f"(AOI: {res.get('aoi_name', 'unknown')})."
                ),
                "mode": "deterministic",
                "alerts": alerts,
                "map_layers": map_layers,
                "tool_trace": tool_trace,
            }

        # 2. Asset polygon intersection vs. regional subsidence query
        asset_name, asset_type = _parse_asset_filter(prompt)
        coh = self.settings.insar_coherence_threshold
        base_thresh = self.settings.insar_subsidence_alert_mm_per_year
        vel_thresh = base_thresh * 1.5 if "critical" in lowered else base_thresh

        if asset_name or asset_type or "intersect" in lowered:
            args = {
                "asset_name": asset_name,
                "asset_type": asset_type,
                "max_velocity_mm_yr": vel_thresh,
                "min_coherence": coh,
            }
            res = self.toolset.intersect_alerts_with_assets(**args)
            tool_trace.append(
                {
                    "tool": "intersect_alerts_with_assets",
                    "args": args,
                    "output_summary": {"count": res.get("count", 0), "error": res.get("error")},
                }
            )
            _extract_artifacts_from_payload(
                res, tool_name="intersect_alerts_with_assets", alerts=alerts, map_layers=map_layers
            )
            target_label = asset_name or asset_type or "monitored infrastructure assets"
            if res.get("error"):
                reply = (
                    f"Unable to query asset intersections for {target_label}: {res['error']}."
                )
            else:
                reply = (
                    f"Found {len(alerts)} coherent InSAR subsidence alerts intersecting "
                    f"{target_label} (velocity <= {vel_thresh:.1f} mm/yr, "
                    f"coherence >= {coh:.2f}, CRS: EPSG:4326)."
                )
            return {
                "reply": reply,
                "mode": "deterministic",
                "alerts": alerts,
                "map_layers": map_layers,
                "tool_trace": tool_trace,
            }

        if any(
            word in lowered
            for word in ("subsidence", "deformation", "alert", "risk", "sink", "velocity")
        ):
            args = {"max_velocity_mm_yr": vel_thresh, "min_coherence": coh}
            res = self.toolset.query_subsidence_alerts(**args)
            tool_trace.append(
                {
                    "tool": "query_subsidence_alerts",
                    "args": args,
                    "output_summary": {"count": res.get("count", 0), "error": res.get("error")},
                }
            )
            _extract_artifacts_from_payload(
                res, tool_name="query_subsidence_alerts", alerts=alerts, map_layers=map_layers
            )
            if res.get("error"):
                reply = f"Unable to query subsidence lake: {res['error']}."
            else:
                reply = (
                    f"Found {len(alerts)} high-risk subsiding points "
                    f"(velocity <= {vel_thresh:.1f} mm/yr, coherence >= {coh:.2f}, CRS: EPSG:4326)."
                )
            return {
                "reply": reply,
                "mode": "deterministic",
                "alerts": alerts,
                "map_layers": map_layers,
                "tool_trace": tool_trace,
            }

        # 3. STAC archive search
        if any(word in lowered for word in ("stac", "scene", "sentinel", "imagery", "search")):
            args = {
                "min_lon": 77.1,
                "min_lat": 28.5,
                "max_lon": 77.3,
                "max_lat": 28.7,
                "start_date": "2026-01-01",
                "end_date": "2026-06-01",
                "collection": self.settings.stac_sar_collection,
            }
            res = self.toolset.search_sar_scenes(**args)
            tool_trace.append(
                {
                    "tool": "search_sar_scenes",
                    "args": args,
                    "output_summary": {"count": res.get("count", 0), "error": res.get("error")},
                }
            )
            return {
                "reply": (
                    f"Found {res.get('count', 0)} {args['collection']} scenes in EPSG:4326 "
                    f"bbox {tuple(args[k] for k in ('min_lon', 'min_lat', 'max_lon', 'max_lat'))}."
                ),
                "mode": "deterministic",
                "alerts": [],
                "map_layers": [],
                "tool_trace": tool_trace,
            }

        return {
            "reply": (
                "All-Weather SAR + InSAR Copilot is ready. Ask to query subsidence alerts, "
                "intersect alerts with infrastructure assets (e.g., Dam A), search STAC SAR "
                "scenes, or inspect InSAR job status."
            ),
            "mode": "deterministic",
            "alerts": [],
            "map_layers": [],
            "tool_trace": [],
        }

    def handle_prompt(self, prompt: str) -> dict[str, Any]:
        """Execute a natural-language geospatial query via LangGraph or deterministic fallback."""
        llm = self._build_llm()
        if llm is not None:
            try:
                return self._run_langgraph(prompt, llm)
            except Exception as exc:
                logger.warning(
                    "LLM/LangGraph execution failed (%s); falling back to deterministic router.",
                    exc,
                )
        return self._run_deterministic(prompt)
