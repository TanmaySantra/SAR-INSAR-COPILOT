"""Service managing TerraMindRunner lifecycle, COG inference, and vector alerts."""

from __future__ import annotations

from pathlib import Path

from sar_copilot.core.config import Settings
from sar_copilot.core.exceptions import ExternalServiceError, ResourceNotFoundError
from sar_copilot.pipelines.geoai.postprocess import vectorize_change_mask
from sar_copilot.pipelines.geoai.terramind_runner import GeoAIInferenceRequest, TerraMindRunner
from sar_copilot.schemas.geoai import (
    ChangeDetectionRequest,
    CoherenceChangeRequest,
    GeoAIResultResponse,
    SARToOpticalRequest,
)
from sar_copilot.schemas.lake import FeatureCollectionResponse


class GeoAIService:
    """Orchestrates multimodal GeoAI inference and vector postprocessing."""

    def __init__(self, settings: Settings, runner: TerraMindRunner | None = None) -> None:
        self.settings = settings
        self.runner = runner or TerraMindRunner(
            model_id=settings.geoai_model_id,
            device=settings.geoai_device,
            weights_dir=settings.models_weights_dir,
        )

    @staticmethod
    def _ensure_exists(path: Path, label: str) -> Path:
        if not path.exists():
            raise ResourceNotFoundError(
                f"{label} raster not found: {path}",
                details={"path": str(path)},
            )
        return path

    @staticmethod
    def _safe_output_path(base_dir: Path, filename: str) -> Path:
        candidate = (base_dir / filename).resolve()
        root = base_dir.resolve()
        if root not in candidate.parents and candidate != root:
            raise ResourceNotFoundError(f"Output path escapes target directory: {filename}")
        return candidate

    def run_change_detection(self, request: ChangeDetectionRequest) -> GeoAIResultResponse:
        """Execute all-weather change detection, emit COG, and vectorize change polygons."""
        sar_before = self._ensure_exists(Path(request.sar_before_path), "SAR before")
        sar_after = self._ensure_exists(Path(request.sar_after_path), "SAR after")
        dem = Path(request.dem_path) if request.dem_path else None
        opt_before = Path(request.optical_before_path) if request.optical_before_path else None
        opt_after = Path(request.optical_after_path) if request.optical_after_path else None

        cog_name = request.output_filename or f"{request.task}_cog.tif"
        vec_name = request.vector_filename or f"{Path(cog_name).stem}_alerts.parquet"
        output_cog = self._safe_output_path(self.settings.cog_dir, cog_name)
        output_parquet = self._safe_output_path(self.settings.geoparquet_dir, vec_name)

        try:
            pred = self.runner.predict(
                GeoAIInferenceRequest(
                    task=request.task,
                    sar_before_path=sar_before,
                    sar_after_path=sar_after,
                    dem_path=dem,
                    optical_before_path=opt_before,
                    optical_after_path=opt_after,
                    output_cog_path=output_cog,
                    model_id=self.settings.geoai_model_id,
                    chip_size=request.chip_size or self.settings.geoai_chip_size,
                    overlap=request.overlap,
                    threshold=request.threshold,
                    device=self.settings.geoai_device,
                    backend=request.backend,
                    use_prior_attention_head=request.use_prior_attention_head,
                    ccd_window_size=request.ccd_window_size,
                    titiler_url=self.settings.titiler_url,
                    cog_dir=self.settings.cog_dir,
                )
            )
        except ImportError as exc:
            raise ExternalServiceError(
                f"GeoAI backend unavailable: {exc}",
                details={"backend": request.backend, "model_id": self.settings.geoai_model_id},
            ) from exc

        vectorized = vectorize_change_mask(
            output_cog,
            task=request.task,
            min_area_m2=request.min_area_m2,
            min_confidence=request.threshold,
            output_parquet_path=output_parquet,
            refine_with_sam=request.refine_with_sam,
            reference_image_path=sar_after,
        )

        return GeoAIResultResponse(
            **pred,
            feature_count=vectorized["feature_count"],
            vector_area_m2=vectorized["total_area_m2"],
            output_parquet=vectorized["output_parquet"],
            geojson=FeatureCollectionResponse(**vectorized["geojson"]),
        )

    def run_sar_to_optical(self, request: SARToOpticalRequest) -> GeoAIResultResponse:
        """Translate a SAR scene into a 3-band RGB visual COG served by TiTiler."""
        sar_after = self._ensure_exists(Path(request.sar_path), "SAR scene")
        sar_before = (
            self._ensure_exists(Path(request.sar_before_path), "SAR before")
            if request.sar_before_path
            else sar_after
        )

        cog_name = request.output_filename or f"{sar_after.stem}_sar_to_optical.tif"
        output_cog = self._safe_output_path(self.settings.cog_dir, cog_name)

        try:
            pred = self.runner.predict(
                GeoAIInferenceRequest(
                    task="sar_to_optical",
                    sar_before_path=sar_before,
                    sar_after_path=sar_after,
                    output_cog_path=output_cog,
                    model_id=self.settings.geoai_model_id,
                    chip_size=request.chip_size or self.settings.geoai_chip_size,
                    overlap=request.overlap,
                    device=self.settings.geoai_device,
                    backend=request.backend,
                    titiler_url=self.settings.titiler_url,
                    cog_dir=self.settings.cog_dir,
                )
            )
        except ImportError as exc:
            raise ExternalServiceError(
                f"GeoAI backend unavailable: {exc}",
                details={"backend": request.backend, "model_id": self.settings.geoai_model_id},
            ) from exc

        return GeoAIResultResponse(**pred)

    def run_coherence_change(self, request: CoherenceChangeRequest) -> GeoAIResultResponse:
        """Execute dedicated SAR Coherence Change Detection (CCD)."""
        return self.run_change_detection(
            ChangeDetectionRequest(
                task="coherence_change",
                sar_before_path=request.sar_before_path,
                sar_after_path=request.sar_after_path,
                threshold=request.threshold,
                min_area_m2=request.min_area_m2,
                output_filename=request.output_filename,
                vector_filename=request.vector_filename,
                backend=request.backend,
                ccd_window_size=request.window_size,
            )
        )
