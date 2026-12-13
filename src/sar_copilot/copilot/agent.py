"""LangGraph tool-calling agent with air-gapped Ollama/vLLM and deterministic fallback."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import RLock
from typing import Annotated, Any, TypedDict
from uuid import uuid4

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


@dataclass
class SessionContext:
    """In-memory multi-turn spatial conversation context."""

    history: list[BaseMessage] = field(default_factory=list)
    last_asset_name: str | None = None
    last_asset_type: str | None = None
    last_max_velocity: float | None = None
    last_min_coherence: float | None = None


class SessionMemoryStore:
    """Thread-safe session memory store backed by SQL (Postgres/SQLite) or memory."""

    def __init__(self, max_turns: int = 12, *, db_dsn: str = "") -> None:
        self._lock = RLock()
        self._sessions: dict[str, SessionContext] = {}
        self.max_turns = max_turns
        self._sql = None
        if db_dsn.strip():
            from sar_copilot.core.state_db import SQLStateStore

            self._sql = SQLStateStore(db_dsn.strip())

    @staticmethod
    def _serialize_ctx(ctx: SessionContext) -> dict[str, Any]:
        return {
            "history": [
                {
                    "role": "human" if isinstance(m, HumanMessage) else "ai",
                    "content": str(m.content),
                }
                for m in ctx.history
            ],
            "last_asset_name": ctx.last_asset_name,
            "last_asset_type": ctx.last_asset_type,
            "last_max_velocity": ctx.last_max_velocity,
            "last_min_coherence": ctx.last_min_coherence,
        }

    @staticmethod
    def _deserialize_ctx(raw: dict[str, Any]) -> SessionContext:
        history: list[BaseMessage] = []
        for item in raw.get("history", []):
            if item.get("role") == "human":
                history.append(HumanMessage(content=str(item.get("content", ""))))
            else:
                history.append(AIMessage(content=str(item.get("content", ""))))
        return SessionContext(
            history=history,
            last_asset_name=raw.get("last_asset_name"),
            last_asset_type=raw.get("last_asset_type"),
            last_max_velocity=raw.get("last_max_velocity"),
            last_min_coherence=raw.get("last_min_coherence"),
        )

    def _get_or_load_unlocked(self, session_id: str) -> SessionContext:
        if session_id not in self._sessions:
            if self._sql is not None:
                raw = self._sql.load_session(session_id)
                if raw is not None:
                    self._sessions[session_id] = self._deserialize_ctx(raw)
                    return self._sessions[session_id]
            self._sessions[session_id] = SessionContext()
        return self._sessions[session_id]

    def get(self, session_id: str) -> SessionContext:
        with self._lock:
            return self._get_or_load_unlocked(session_id)

    def append_turn(self, session_id: str, user_prompt: str, reply: str) -> None:
        snapshot: dict[str, Any] | None = None
        with self._lock:
            ctx = self._get_or_load_unlocked(session_id)
            ctx.history.append(HumanMessage(content=user_prompt))
            ctx.history.append(AIMessage(content=reply))
            max_msgs = self.max_turns * 2
            if len(ctx.history) > max_msgs:
                ctx.history = ctx.history[-max_msgs:]
            if self._sql is not None:
                snapshot = self._serialize_ctx(ctx)
        if self._sql is not None and snapshot is not None:
            self._sql.save_session(session_id, datetime.now(UTC).isoformat(), snapshot)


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
        session_store: SessionMemoryStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.toolset = toolset or CopilotToolset(self.settings)
        self._injected_llm = llm
        self.session_store = session_store or SessionMemoryStore(
            db_dsn=self.settings.postgres_dsn
        )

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

    @staticmethod
    def _build_plan(prompt: str) -> list[str]:
        """Decompose user query into explicit Plan-and-React execution steps."""
        lowered = prompt.lower()
        steps: list[str] = ["Validate spatial bounds, CRS (EPSG:4326), and threshold parameters."]
        if any(w in lowered for w in ("intersect", "dam", "bridge", "tunnel", "mine", "asset")):
            steps.append("Execute DuckDB Spatial polygon intersection against InSAR scatterers.")
        elif any(w in lowered for w in ("subsidence", "deformation", "alert", "velocity", "risk")):
            steps.append("Query coherent InSAR deformation scatterers from SpatialLake.")
        if any(w in lowered for w in ("stac", "scene", "sentinel", "imagery")):
            steps.append("Query STAC catalog for Sentinel-1 / Sentinel-2 acquisitions.")
        if "job" in lowered or "status" in lowered:
            steps.append("Inspect persistent background InSAR job status.")
        steps.append("Verify tool outputs and synthesize coordinate-grounded response.")
        return steps

    def _build_langgraph(self, llm_with_tools: Any, tools: list[Any]) -> Any:
        """Build a Plan-and-React + Reflection LangGraph state machine."""

        def _assistant_node(state: _AgentState) -> dict[str, list[BaseMessage]]:
            messages = [SystemMessage(content=COPILOT_SYSTEM_PROMPT), *state["messages"]]
            response = llm_with_tools.invoke(messages)
            return {"messages": [response]}

        def _reflector_node(state: _AgentState) -> dict[str, list[BaseMessage]]:
            msgs = state["messages"]
            if msgs and isinstance(msgs[-1], ToolMessage):
                txt = str(msgs[-1].content)
                if '"error"' in txt:
                    return {
                        "messages": [
                            HumanMessage(
                                content=(
                                    "Reflection check: The previous tool call returned an error. "
                                    "Verify BBox/CRS/parameter formatting and retry or explain."
                                )
                            )
                        ]
                    }
            return {"messages": []}

        graph = StateGraph(_AgentState)
        graph.add_node("assistant", _assistant_node)
        graph.add_node("tools", ToolNode(tools))
        graph.add_node("reflector", _reflector_node)
        graph.add_edge(START, "assistant")
        graph.add_conditional_edges("assistant", tools_condition)
        graph.add_edge("tools", "reflector")
        graph.add_edge("reflector", "assistant")
        return graph.compile()

    def _run_langgraph(
        self,
        prompt: str,
        llm: Any,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Run Plan-and-React LangGraph loop with multi-turn memory and extract outputs."""
        tools = self.toolset.as_langchain_tools()
        llm_with_tools = llm.bind_tools(tools)
        compiled = self._build_langgraph(llm_with_tools, tools)
        plan = self._build_plan(prompt)

        history = self.session_store.get(session_id).history if session_id else []
        final_state = compiled.invoke(
            {"messages": [*history, HumanMessage(content=prompt)]},
            config={"recursion_limit": 10},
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

        retries = sum(1 for step in tool_trace if step.get("output_summary", {}).get("error"))
        return {
            "reply": reply or "Completed spatial analysis.",
            "mode": "langgraph",
            "session_id": session_id,
            "plan": plan,
            "reflection_retries": retries,
            "alerts": alerts,
            "map_layers": map_layers,
            "tool_trace": tool_trace,
        }

    def _run_deterministic(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute Plan-and-React deterministic routing with session context & error reflection."""
        lowered = prompt.lower()
        plan = self._build_plan(prompt)
        ctx = self.session_store.get(session_id) if session_id else SessionContext()
        tool_trace: list[dict[str, Any]] = []
        alerts: list[dict[str, Any]] = []
        map_layers: list[dict[str, Any]] = []
        retries = 0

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
                "session_id": session_id,
                "plan": plan,
                "reflection_retries": retries,
                "alerts": alerts,
                "map_layers": map_layers,
                "tool_trace": tool_trace,
            }

        # 2. Asset polygon intersection vs. regional subsidence query (with session carry-over)
        asset_name, asset_type = _parse_asset_filter(prompt)
        if not asset_name and not asset_type and ("those" in lowered or "only" in lowered):
            asset_name = ctx.last_asset_name
            asset_type = ctx.last_asset_type

        vel_match = re.search(r"(-\d+(?:\.\d+)?)\s*mm", lowered)
        coh = self.settings.insar_coherence_threshold
        base_thresh = self.settings.insar_subsidence_alert_mm_per_year
        if vel_match:
            vel_thresh = float(vel_match.group(1))
        elif "critical" in lowered:
            vel_thresh = base_thresh * 1.5
        elif ctx.last_max_velocity is not None and ("those" in lowered or "same" in lowered):
            vel_thresh = ctx.last_max_velocity
        else:
            vel_thresh = base_thresh

        ctx.last_asset_name = asset_name
        ctx.last_asset_type = asset_type
        ctx.last_max_velocity = vel_thresh
        ctx.last_min_coherence = coh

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
            # Reflection fallback: if asset_name had zero match due to strict naming, widen to type.
            if res.get("error") and asset_name and not asset_type:
                retries += 1
                fallback_args = {**args, "asset_name": None, "asset_type": None}
                res = self.toolset.intersect_alerts_with_assets(**fallback_args)
                tool_trace.append(
                    {
                        "tool": "intersect_alerts_with_assets",
                        "args": fallback_args,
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
                "session_id": session_id,
                "plan": plan,
                "reflection_retries": retries,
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
                "session_id": session_id,
                "plan": plan,
                "reflection_retries": retries,
                "alerts": alerts,
                "map_layers": map_layers,
                "tool_trace": tool_trace,
            }

        # 3. STAC archive search
        if any(word in lowered for word in ("stac", "scene", "sentinel", "imagery", "search")):
            bbox_match = re.search(
                r"(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)\s*[,\s]\s*"
                r"(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)",
                prompt,
            )
            min_lon, min_lat, max_lon, max_lat = 78.47, 30.37, 78.49, 30.39
            if bbox_match:
                cand = tuple(float(bbox_match.group(i)) for i in range(1, 5))
                if (
                    -180.0 <= cand[0] < cand[2] <= 180.0
                    and -90.0 <= cand[1] < cand[3] <= 90.0
                ):
                    min_lon, min_lat, max_lon, max_lat = cand

            args = {
                "min_lon": min_lon,
                "min_lat": min_lat,
                "max_lon": max_lon,
                "max_lat": max_lat,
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
            if res.get("error"):
                reply = f"Unable to search {args['collection']} scenes: {res['error']}."
            else:
                reply = (
                    f"Found {res.get('count', 0)} {args['collection']} scenes in EPSG:4326 "
                    f"bbox {tuple(args[k] for k in ('min_lon', 'min_lat', 'max_lon', 'max_lat'))}."
                )
            return {
                "reply": reply,
                "mode": "deterministic",
                "session_id": session_id,
                "plan": plan,
                "reflection_retries": retries,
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
            "session_id": session_id,
            "plan": plan,
            "reflection_retries": retries,
            "alerts": [],
            "map_layers": [],
            "tool_trace": [],
        }

    def handle_prompt(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute Plan-and-React query with optional multi-turn session memory."""
        sid = session_id or f"sess_{uuid4().hex[:10]}"
        llm = self._build_llm()
        result: dict[str, Any] | None = None
        if llm is not None:
            try:
                result = self._run_langgraph(prompt, llm, session_id=sid)
            except Exception as exc:
                logger.warning(
                    "LLM/LangGraph execution failed (%s); falling back to deterministic router.",
                    exc,
                )
        if result is None:
            result = self._run_deterministic(prompt, session_id=sid)
        self.session_store.append_turn(sid, prompt, str(result.get("reply", "")))
        return result

    def handle_prompt_stream(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
    ) -> Iterator[str]:
        """Yield Server-Sent Events (SSE) for live Plan-and-React execution updates."""
        sid = session_id or f"sess_{uuid4().hex[:10]}"
        plan = self._build_plan(prompt)
        yield f"event: plan\ndata: {json.dumps({'session_id': sid, 'plan': plan})}\n\n"

        result = self.handle_prompt(prompt, session_id=sid)
        for step in result.get("tool_trace", []):
            yield f"event: tool\ndata: {json.dumps(step)}\n\n"
        yield f"event: final\ndata: {json.dumps(result)}\n\n"
