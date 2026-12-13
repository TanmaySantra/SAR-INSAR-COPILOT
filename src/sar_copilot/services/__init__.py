"""Business orchestration services (lazy-loaded to avoid circular imports)."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sar_copilot.services.copilot_service import CopilotService
    from sar_copilot.services.geoai_service import GeoAIService
    from sar_copilot.services.insar_service import InSARService
    from sar_copilot.services.lake_service import LakeService
    from sar_copilot.services.stac_service import STACService

__all__ = [
    "CopilotService",
    "GeoAIService",
    "InSARService",
    "LakeService",
    "STACService",
]


def __getattr__(name: str) -> Any:
    if name == "CopilotService":
        from sar_copilot.services.copilot_service import CopilotService

        return CopilotService
    if name == "GeoAIService":
        from sar_copilot.services.geoai_service import GeoAIService

        return GeoAIService
    if name == "InSARService":
        from sar_copilot.services.insar_service import InSARService

        return InSARService
    if name == "LakeService":
        from sar_copilot.services.lake_service import LakeService

        return LakeService
    if name == "STACService":
        from sar_copilot.services.stac_service import STACService

        return STACService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
