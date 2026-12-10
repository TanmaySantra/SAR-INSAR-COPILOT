"""Service orchestrating SBAS InSAR background jobs and anomaly alert retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import geopandas as gpd

from sar_copilot.core.config import Settings
from sar_copilot.core.exceptions import ResourceNotFoundError, ValidationDomainError
from sar_copilot.pipelines.insar.sbas_processor import InSARJobConfig
from sar_copilot.schemas.insar import InSARJobRequest, InSARJobResponse, InSARPointAlert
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
            output_parquet=output_parquet,
            backend=request.backend,
            asf_username=self.settings.asf_username or None,
            asf_password=self.settings.asf_password or None,
        )
        payload_meta = {
            "aoi_name": request.aoi_name,
            "output_parquet": str(output_parquet),
            "bbox": list(request.bbox.as_tuple()),
            "orbit_direction": request.orbit_direction,
        }
        if self.job_manager.backend == "celery":
            record = self.job_manager.submit_celery(
                "insar_sbas",
                "sar_copilot.workers.tasks.execute_sbas_celery",
                task_kwargs={
                    "job_payload": {
                        "aoi_name": request.aoi_name,
                        "bbox": list(request.bbox.as_tuple()),
                        "start_date": request.date_range.start_date.isoformat(),
                        "end_date": request.date_range.end_date.isoformat(),
                        "orbit_direction": request.orbit_direction,
                        "coherence_threshold": coherence,
                        "min_scenes": self.settings.insar_min_scenes,
                        "alert_velocity_mm_yr": self.settings.insar_subsidence_alert_mm_per_year,
                        "output_parquet": str(output_parquet),
                        "backend": request.backend,
                        "work_dir": str(self.settings.raw_dir / request.aoi_name),
                    }
                },
                payload=payload_meta,
            )
        else:
            record = self.job_manager.submit(
                "insar_sbas",
                run_sbas_job_task,
                job_cfg,
                work_dir=self.settings.raw_dir / request.aoi_name,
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
                    changepoints=[int(i) for i in list(row["changepoints"])],
                    changepoint_dates=[str(d) for d in list(row["changepoint_dates"])],
                    severity=row["severity"],
                    aoi_name=str(row["aoi_name"]) if "aoi_name" in row else None,
                    dates=[str(d) for d in list(row["dates"])] if "dates" in row else None,
                    displacement_series_mm=(
                        [float(v) for v in list(row["displacement_series_mm"])]
                        if "displacement_series_mm" in row
                        else None
                    ),
                )
            )
        return alerts

    def shutdown(self) -> None:
        """Cleanly shut down background job executor."""
        self.job_manager.shutdown(wait=True)
