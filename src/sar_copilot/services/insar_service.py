"""Service orchestrating SBAS InSAR background jobs and anomaly alert retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import geopandas as gpd

from sar_copilot.core.config import Settings
from sar_copilot.core.exceptions import ResourceNotFoundError, ValidationDomainError
from sar_copilot.pipelines.insar.anomaly import score_insar_dataframe
from sar_copilot.pipelines.insar.calibration import (
    GNSSAnchorPoint,
    calibrate_insar_with_gnss,
    summarize_calibrated_points,
)
from sar_copilot.pipelines.insar.decomposition import LOSGeometry, decompose_asc_desc_dataframes
from sar_copilot.pipelines.insar.forecasting import evaluate_hybrid_pew_aew
from sar_copilot.pipelines.insar.sbas_processor import InSARJobConfig
from sar_copilot.pipelines.insar.tdad import apply_tdad_to_insar_dataframe
from sar_copilot.pipelines.insar.thermal import separate_thermal_dataframe
from sar_copilot.pipelines.insar.visibility import plan_orbit_visibility_for_bbox
from sar_copilot.pipelines.lake.duckdb_store import SpatialLake
from sar_copilot.schemas.insar import (
    Decompose2DRequest,
    Decompose2DResponse,
    DecomposedPoint2D,
    GNSSCalibrateRequest,
    GNSSCalibrateResponse,
    InSARForecastRequest,
    InSARForecastResponse,
    InSARJobRequest,
    InSARJobResponse,
    InSARPointAlert,
    TDADCorrectRequest,
    TDADCorrectResponse,
    ThermalSeparateRequest,
    ThermalSeparateResponse,
    VisibilityPlanRequest,
    VisibilityPlanResponse,
)
from sar_copilot.workers.queue import JobQueueManager, JobRecord
from sar_copilot.workers.tasks import run_sbas_job_task


class InSARService:
    """Submits/tracks SBAS InSAR jobs and queries deformation anomaly alerts."""

    def __init__(
        self,
        settings: Settings,
        job_manager: JobQueueManager | None = None,
    ) -> None:
        self.settings = settings
        self.job_manager = job_manager or JobQueueManager(
            settings.data_dir / "jobs",
            backend=settings.job_backend,
            db_dsn=settings.postgres_dsn,
        )

    @staticmethod
    def _to_response(record: JobRecord) -> InSARJobResponse:
        return InSARJobResponse(
            job_id=record.job_id,
            aoi_name=str(record.payload.get("aoi_name", "unknown")),
            status=record.status,
            output_parquet=str(record.payload.get("output_parquet", "")),
            created_at=record.created_at,
            updated_at=record.updated_at,
            result=record.result,
            error=record.error,
        )

    def submit_sbas_job(self, request: InSARJobRequest) -> InSARJobResponse:
        """Schedule an SBAS InSAR job on the background worker queue."""
        coherence = (
            request.coherence_threshold
            if request.coherence_threshold is not None
            else self.settings.insar_coherence_threshold
        )
        output_parquet = self.settings.geoparquet_dir / f"{request.aoi_name}_insar.parquet"
        job_cfg = InSARJobConfig(
            aoi_name=request.aoi_name,
            bbox=request.bbox.as_tuple(),
            start_date=request.date_range.start_date.isoformat(),
            end_date=request.date_range.end_date.isoformat(),
            orbit_direction=request.orbit_direction,
            coherence_threshold=coherence,
            min_scenes=self.settings.insar_min_scenes,
            alert_velocity_mm_yr=self.settings.insar_subsidence_alert_mm_per_year,
            changepoint_penalty=self.settings.insar_changepoint_penalty,
            output_parquet=output_parquet,
            backend=request.backend,
            sensor=request.sensor,
            processing_mode=request.processing_mode,
            apply_tdad=request.apply_tdad,
            asf_username=self.settings.asf_username or None,
            asf_password=self.settings.asf_password or None,
        )
        work_dir = self.settings.raw_dir / request.aoi_name
        job_payload = {
            "aoi_name": job_cfg.aoi_name,
            "bbox": list(job_cfg.bbox),
            "start_date": job_cfg.start_date,
            "end_date": job_cfg.end_date,
            "orbit_direction": job_cfg.orbit_direction,
            "coherence_threshold": job_cfg.coherence_threshold,
            "min_scenes": job_cfg.min_scenes,
            "alert_velocity_mm_yr": job_cfg.alert_velocity_mm_yr,
            "changepoint_penalty": job_cfg.changepoint_penalty,
            "output_parquet": str(output_parquet),
            "backend": job_cfg.backend,
            "sensor": job_cfg.sensor,
            "processing_mode": job_cfg.processing_mode,
            "apply_tdad": job_cfg.apply_tdad,
            "work_dir": str(work_dir),
        }
        payload_meta = {
            k: job_payload[k] for k in ("aoi_name", "output_parquet", "bbox", "orbit_direction")
        }
        if self.job_manager.backend == "celery":
            record = self.job_manager.submit_celery(
                "insar_sbas",
                "sar_copilot.workers.tasks.execute_sbas_celery",
                task_kwargs={"job_payload": job_payload},
                payload=payload_meta,
            )
        else:
            record = self.job_manager.submit(
                "insar_sbas",
                run_sbas_job_task,
                job_cfg,
                work_dir=work_dir,
                payload=payload_meta,
            )
        return self._to_response(record)

    def get_job_status(self, job_id: str) -> InSARJobResponse:
        """Fetch current persistent job state by ID."""
        record = self.job_manager.get(job_id)
        if record is None:
            raise ResourceNotFoundError(
                f"InSAR job not found: {job_id}",
                details={"job_id": job_id},
            )
        return self._to_response(record)

    def get_job_alerts(
        self,
        job_id: str,
        *,
        severity: Literal["low", "medium", "critical"] | None = None,
        min_coherence: float | None = None,
    ) -> list[InSARPointAlert]:
        """Load anomaly-scored scatterer points produced by a completed InSAR job."""
        record = self.job_manager.get(job_id)
        if record is None:
            raise ResourceNotFoundError(
                f"InSAR job not found: {job_id}",
                details={"job_id": job_id},
            )
        if record.status != "completed":
            raise ValidationDomainError(
                f"InSAR job {job_id} is not completed yet (status={record.status}).",
                details={"job_id": job_id, "status": record.status},
            )

        parquet_path = Path(str(record.payload.get("output_parquet", "")))
        if not parquet_path.exists():
            raise ResourceNotFoundError(
                f"InSAR output GeoParquet not found: {parquet_path}",
                details={"job_id": job_id},
            )

        gdf = gpd.read_parquet(parquet_path)
        coh_floor = (
            min_coherence
            if min_coherence is not None
            else self.settings.insar_coherence_threshold
        )
        filtered = gdf[gdf["coherence"] >= coh_floor]
        if severity is not None:
            filtered = filtered[filtered["severity"] == severity]
        filtered = filtered.sort_values("velocity_mm_yr", ascending=True)

        alerts: list[InSARPointAlert] = []
        for _, row in filtered.iterrows():
            raw_cp = row.get("changepoints")
            raw_cp_dates = row.get("changepoint_dates")
            raw_dates = row.get("dates")
            raw_series = row.get("displacement_series_mm")
            alerts.append(
                InSARPointAlert(
                    point_id=str(row["point_id"]),
                    lat=float(row["lat"]),
                    lon=float(row["lon"]),
                    velocity_mm_yr=float(row["velocity_mm_yr"]),
                    coherence=float(row["coherence"]),
                    recent_velocity_mm_yr=float(row["recent_velocity_mm_yr"]),
                    velocity_delta_mm_yr=float(row["velocity_delta_mm_yr"]),
                    acceleration_mm_yr2=float(row["acceleration_mm_yr2"]),
                    changepoints=(
                        [int(i) for i in raw_cp]
                        if isinstance(raw_cp, (list, tuple)) or hasattr(raw_cp, "tolist")
                        else []
                    ),
                    changepoint_dates=(
                        [str(d) for d in raw_cp_dates]
                        if isinstance(raw_cp_dates, (list, tuple))
                        or hasattr(raw_cp_dates, "tolist")
                        else []
                    ),
                    severity=row["severity"],
                    aoi_name=str(row["aoi_name"]) if "aoi_name" in row else None,
                    dates=(
                        [str(d) for d in raw_dates]
                        if isinstance(raw_dates, (list, tuple)) or hasattr(raw_dates, "tolist")
                        else None
                    ),
                    displacement_series_mm=(
                        [float(v) for v in raw_series]
                        if isinstance(raw_series, (list, tuple)) or hasattr(raw_series, "tolist")
                        else None
                    ),
                )
            )
        return alerts

    def _load_aoi_points(self, aoi_name: str) -> gpd.GeoDataFrame:
        path = self.settings.geoparquet_dir / f"{aoi_name}_insar.parquet"
        if not path.exists():
            alt = self.settings.geoparquet_dir / f"{aoi_name}.parquet"
            if alt.exists():
                path = alt
            else:
                raise ResourceNotFoundError(
                    f"InSAR GeoParquet not found for AOI '{aoi_name}'.",
                    details={"expected_path": str(path)},
                )
        return gpd.read_parquet(path)

    def decompose_asc_desc(self, request: Decompose2DRequest) -> Decompose2DResponse:
        """Decompose ascending + descending LOS velocities into Vertical and East-West vectors."""
        asc_df = self._load_aoi_points(request.asc_aoi_name)
        desc_df = self._load_aoi_points(request.desc_aoi_name)
        paired = decompose_asc_desc_dataframes(
            asc_df,
            desc_df,
            max_distance_deg=request.max_distance_deg,
            asc_geometry=LOSGeometry(request.asc_incidence_deg, request.asc_heading_deg),
            desc_geometry=LOSGeometry(request.desc_incidence_deg, request.desc_heading_deg),
        )
        return Decompose2DResponse(
            paired_count=len(paired),
            points=[DecomposedPoint2D(**item) for item in paired],
        )

    def forecast_aoi(self, request: InSARForecastRequest) -> InSARForecastResponse:
        """Compute displacement forecasts, time-to-threshold, and Hybrid PEW+AEW warnings."""
        gdf = self._load_aoi_points(request.aoi_name)
        summary = evaluate_hybrid_pew_aew(
            gdf,
            horizon_days=request.horizon_days,
            critical_displacement_mm=request.critical_displacement_mm,
            rainfall_mm_recent=request.rainfall_mm_recent,
            reservoir_delta_m=request.reservoir_delta_m,
            top_k=request.top_k,
        )
        return InSARForecastResponse(
            aoi_name=request.aoi_name,
            pew_triggered_points=summary.pew_triggered_points,
            aew_cluster_count=summary.aew_cluster_count,
            aew_affected_area_m2=summary.aew_affected_area_m2,
            combined_alert_level=summary.combined_alert_level,
            point_forecasts=summary.point_forecasts,
        )

    def apply_tdad(self, request: TDADCorrectRequest) -> TDADCorrectResponse:
        """Apply Topography-Dependent Atmospheric Delay mitigation to an AOI InSAR table."""
        gdf = self._load_aoi_points(request.aoi_name)
        corrected_df, summary = apply_tdad_to_insar_dataframe(gdf)
        scored = score_insar_dataframe(
            corrected_df,
            alert_velocity_mm_yr=self.settings.insar_subsidence_alert_mm_per_year,
            min_coherence=self.settings.insar_coherence_threshold,
        )
        filename = (
            f"{request.aoi_name}_insar.parquet"
            if request.overwrite
            else f"{request.aoi_name}_tdad_insar.parquet"
        )
        out_path = SpatialLake(self.settings.geoparquet_dir).write_insar_points(
            scored, filename=filename
        )
        return TDADCorrectResponse(
            aoi_name=request.aoi_name,
            stddev_before_mm=summary.stddev_before_mm,
            stddev_after_mm=summary.stddev_after_mm,
            reduction_pct=summary.reduction_pct,
            point_count=len(scored),
            output_parquet=str(out_path),
        )

    def plan_visibility(self, request: VisibilityPlanRequest) -> VisibilityPlanResponse:
        """Analyze DEM radar layover/shadow/foreshortening and recommend best orbit."""
        out_cog = self.settings.cog_dir / f"{request.aoi_name}_visibility_cog.tif"
        res = plan_orbit_visibility_for_bbox(
            request.bbox.as_tuple(),
            output_cog_path=out_cog,
            incidence_deg=request.incidence_deg,
            titiler_url=self.settings.titiler_url,
            cog_dir=self.settings.cog_dir,
        )
        return VisibilityPlanResponse(**res)

    def separate_thermal(self, request: ThermalSeparateRequest) -> ThermalSeparateResponse:
        """Separate seasonal thermal dilation from linear structural settlement."""
        gdf = self._load_aoi_points(request.aoi_name)
        points = separate_thermal_dataframe(
            gdf,
            temperatures_c=request.temperatures_c,
            top_k=request.top_k,
        )
        return ThermalSeparateResponse(
            aoi_name=request.aoi_name,
            point_count=len(points),
            points=points,
        )

    def calibrate_gnss(self, request: GNSSCalibrateRequest) -> GNSSCalibrateResponse:
        """Calibrate InSAR velocities to surveyed GNSS / Corner Reflector datum anchors."""
        gdf = self._load_aoi_points(request.aoi_name)
        anchors = [
            GNSSAnchorPoint(
                station_id=a.station_id,
                lat=a.lat,
                lon=a.lon,
                known_velocity_mm_yr=a.known_velocity_mm_yr,
            )
            for a in request.anchors
        ]
        calibrated, summary = calibrate_insar_with_gnss(gdf, anchors)
        filename = (
            f"{request.aoi_name}_insar.parquet"
            if request.overwrite
            else f"{request.aoi_name}_calibrated_insar.parquet"
        )
        out_path = SpatialLake(self.settings.geoparquet_dir).write_insar_points(
            calibrated, filename=filename
        )
        return GNSSCalibrateResponse(
            aoi_name=request.aoi_name,
            rmse_before_mm_yr=summary.rmse_before_mm_yr,
            rmse_after_mm_yr=summary.rmse_after_mm_yr,
            offset_mm_yr=summary.offset_mm_yr,
            lat_slope_mm_yr_per_deg=summary.lat_slope_mm_yr_per_deg,
            lon_slope_mm_yr_per_deg=summary.lon_slope_mm_yr_per_deg,
            point_count=summary.point_count,
            output_parquet=str(out_path),
            top_calibrated_points=summarize_calibrated_points(calibrated, top_k=request.top_k),
        )

    def shutdown(self) -> None:
        """Cleanly shut down background job executor."""
        self.job_manager.shutdown(wait=True)
