"""Pydantic v2 schemas for conversational SAR + InSAR Copilot."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from sar_copilot.schemas.lake import FeatureCollectionResponse


class CopilotChatRequest(BaseModel):
    """Natural-language spatial query payload."""

    prompt: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=80)


class MapLayerPayload(BaseModel):
    """Map layer returned by Copilot for automatic MapLibre/deck.gl rendering."""

    name: str
    layer_type: Literal["geojson", "cog_tiles"]
    geojson: FeatureCollectionResponse | None = None
    tilejson_url: str | None = None
    tiles_url: str | None = None
    cog_url_param: str | None = None
    bounds: list[float] | None = None


class ToolTraceItem(BaseModel):
    """Audit record of a single geospatial tool invocation."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)


class CopilotChatResponse(BaseModel):
    """Structured Copilot reply with GeoJSON/TiTiler map layers and tool trace."""

    reply: str
    mode: str
    session_id: str | None = None
    plan: list[str] = Field(default_factory=list)
    reflection_retries: int = 0
    alerts: list[dict[str, Any]] = Field(default_factory=list)
    map_layers: list[MapLayerPayload] = Field(default_factory=list)
    tool_trace: list[ToolTraceItem] = Field(default_factory=list)
