"""Thin HTTP route handlers for Executive Risk Briefings (PDF, Markdown, JSON)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, Field

from sar_copilot.api.deps import get_report_service, require_api_key
from sar_copilot.services.report_service import ReportService

router = APIRouter(prefix="/reports", tags=["reports"], dependencies=[Depends(require_api_key)])


class BriefingRequest(BaseModel):
    """Request parameters to generate an Executive Risk Briefing."""

    dataset: str = Field(default="demo_insar.parquet", min_length=1)
    assets_dataset: str = Field(default="demo_assets.parquet", min_length=1)
    asset_name: str | None = None
    max_velocity_mm_yr: float = -10.0
    min_coherence: float = Field(default=0.45, ge=0.0, le=1.0)
    copilot_notes: str | None = None
    format: Literal["pdf", "markdown", "json"] = "pdf"


@router.post("/briefing")
def export_executive_briefing(
    payload: BriefingRequest,
    service: ReportService = Depends(get_report_service),  # noqa: B008
) -> Any:
    """Export an Executive InSAR + GeoAI Early-Warning Briefing as PDF, Markdown, or JSON."""
    summary = service.generate_briefing_data(
        dataset=payload.dataset,
        assets_dataset=payload.assets_dataset,
        asset_name=payload.asset_name,
        max_velocity_mm_yr=payload.max_velocity_mm_yr,
        min_coherence=payload.min_coherence,
        copilot_notes=payload.copilot_notes,
    )
    if payload.format == "pdf":
        pdf_bytes = service.render_pdf(summary)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": 'attachment; filename="sar-insar-risk-briefing.pdf"'
            },
        )
    if payload.format == "markdown":
        return {"format": "markdown", "content": service.render_markdown(summary)}
    return summary
