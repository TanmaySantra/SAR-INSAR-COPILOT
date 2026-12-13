"""Thin HTTP route handler for conversational SAR + InSAR Copilot."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from sar_copilot.api.deps import get_copilot_service, require_api_key
from sar_copilot.schemas.copilot import CopilotChatRequest, CopilotChatResponse
from sar_copilot.services.copilot_service import CopilotService

router = APIRouter(prefix="/copilot", tags=["copilot"], dependencies=[Depends(require_api_key)])


@router.post("/chat", response_model=CopilotChatResponse)
def chat(
    payload: CopilotChatRequest,
    service: CopilotService = Depends(get_copilot_service),  # noqa: B008
) -> CopilotChatResponse:
    """Execute a natural-language spatial analytics query via LangGraph / MCP tools."""
    return service.chat(payload)


@router.post("/chat/stream")
def chat_stream(
    payload: CopilotChatRequest,
    service: CopilotService = Depends(get_copilot_service),  # noqa: B008
) -> StreamingResponse:
    """Stream Plan-and-React execution steps and final payload over Server-Sent Events."""
    return StreamingResponse(service.chat_stream(payload), media_type="text/event-stream")
