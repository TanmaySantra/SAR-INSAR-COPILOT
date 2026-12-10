"""REST API for All-Weather SAR + InSAR Copilot."""

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from sar_copilot import __version__
from sar_copilot.config import get_settings
from sar_copilot.copilot.agent import CopilotOrchestrator
from sar_copilot.geoai.foundation_model import FoundationModelRunner, GeoAIInferenceRequest
from sar_copilot.ingestion.stac_client import STACIngestor, STACQuery
from sar_copilot.insar.processor import InSARJobConfig, InSARProcessor

app = FastAPI(title="All-Weather SAR + InSAR Copilot", version=__version__)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    prompt: str


class InSARJobRequest(BaseModel):
    aoi_name: str
    bbox: tuple[float, float, float, float]
    start_date: str
    end_date: str


class STACSearchRequest(BaseModel):
    bbox: tuple[float, float, float, float]
    date_range: str
    collection: str = "sentinel-1-rtc"
    max_items: int = 20


class GeoAIPredictRequest(BaseModel):
    task: Literal["flood_change", "construction_change", "sar_to_optical"]
    sar_before_path: str
    sar_after_path: str
    output_filename: str | None = None
    dem_path: str | None = None
    threshold: float = 0.5
    chip_size: int | None = None
    backend: Literal["auto", "terratorch", "sar_physics"] = "auto"


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    settings = get_settings()
    return {"status": "ok", "version": __version__, "env": settings.app_env}


@app.post("/copilot/chat")
def copilot_chat(payload: ChatRequest) -> dict[str, Any]:
    """Query the SAR + InSAR Copilot."""
    orchestrator = CopilotOrchestrator()
    return orchestrator.handle_prompt(payload.prompt)


@app.post("/jobs/insar")
def create_insar_job(payload: InSARJobRequest) -> dict[str, str]:
    """Schedule an SBAS InSAR processing run."""
    settings = get_settings()
    processor = InSARProcessor()
    return processor.run_sbas(
        InSARJobConfig(
            aoi_name=payload.aoi_name,
            bbox=payload.bbox,
            start_date=payload.start_date,
            end_date=payload.end_date,
            output_parquet=settings.geoparquet_dir / f"{payload.aoi_name}_insar.parquet",
        )
    )


@app.post("/stac/search")
def stac_search(payload: STACSearchRequest) -> dict[str, Any]:
    """Discover Sentinel-1, Sentinel-2, or DEM scenes via STAC."""
    settings = get_settings()
    ingestor = STACIngestor(settings.stac_api_url)
    items = ingestor.search(
        STACQuery(
            bbox=payload.bbox,
            date_range=payload.date_range,
            collection=payload.collection,
            max_items=payload.max_items,
        )
    )
    return {"count": len(items), "items": items}


@app.post("/geoai/predict")
def geoai_predict(payload: GeoAIPredictRequest) -> dict[str, Any]:
    """Run all-weather SAR change detection or translation and emit a COG."""
    settings = get_settings()
    filename = payload.output_filename or f"{payload.task}_output.tif"
    output_cog = settings.cog_dir / filename

    runner = FoundationModelRunner(
        model_id=settings.geoai_model_id,
        device=settings.geoai_device,
    )
    try:
        return runner.predict(
            GeoAIInferenceRequest(
                task=payload.task,
                sar_before_path=Path(payload.sar_before_path),
                sar_after_path=Path(payload.sar_after_path),
                dem_path=Path(payload.dem_path) if payload.dem_path else None,
                output_cog_path=output_cog,
                model_id=settings.geoai_model_id,
                chip_size=payload.chip_size or settings.geoai_chip_size,
                threshold=payload.threshold,
                device=settings.geoai_device,
                backend=payload.backend,
                titiler_url=settings.titiler_url,
                cog_dir=settings.cog_dir,
            )
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
