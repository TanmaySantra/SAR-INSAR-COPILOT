"""Service wrapping CopilotOrchestrator and sharing singleton domain services."""

from __future__ import annotations

from sar_copilot.copilot.agent import CopilotOrchestrator
from sar_copilot.copilot.tools import CopilotToolset
from sar_copilot.core.config import Settings
from sar_copilot.schemas.copilot import CopilotChatRequest, CopilotChatResponse
from sar_copilot.services.geoai_service import GeoAIService
from sar_copilot.services.insar_service import InSARService
from sar_copilot.services.lake_service import LakeService
from sar_copilot.services.stac_service import STACService


class CopilotService:
    """Invokes the LangGraph/deterministic spatial agent and formats map responses."""

    def __init__(
        self,
        settings: Settings,
        *,
        stac_service: STACService | None = None,
        lake_service: LakeService | None = None,
        geoai_service: GeoAIService | None = None,
        insar_service: InSARService | None = None,
        orchestrator: CopilotOrchestrator | None = None,
    ) -> None:
        self.settings = settings
        if orchestrator is not None:
            self.orchestrator = orchestrator
        else:
            toolset = CopilotToolset(
                settings,
                stac_service=stac_service,
                lake_service=lake_service,
                geoai_service=geoai_service,
                insar_service=insar_service,
            )
            self.orchestrator = CopilotOrchestrator(settings=settings, toolset=toolset)

    def chat(self, request: CopilotChatRequest) -> CopilotChatResponse:
        """Process a natural-language geospatial query."""
        raw = self.orchestrator.handle_prompt(request.prompt)
        return CopilotChatResponse(**raw)
