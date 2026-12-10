"""Service orchestrating DuckDB Spatial lake queries and GeoJSON exports."""

from __future__ import annotations

from pathlib import Path

from sar_copilot.core.config import Settings
from sar_copilot.core.exceptions import ResourceNotFoundError
from sar_copilot.pipelines.lake.duckdb_store import SpatialLake
from sar_copilot.schemas.lake import (
    FeatureCollectionResponse,
    SubsidenceAlertPoint,
    SubsidenceQueryRequest,
    SubsidenceQueryResponse,
)
from sar_copilot.utils.geo import rows_to_geojson_feature_collection, validate_bbox


class LakeService:
    """Executes analytical spatial queries over GeoParquet deformation tables."""

    def __init__(self, settings: Settings, lake: SpatialLake | None = None) -> None:
        self.settings = settings
        self.lake = lake or SpatialLake(settings.geoparquet_dir)

    def _resolve_dataset_path(self, filename: str) -> Path:
        candidate = (self.settings.geoparquet_dir / filename).resolve()
        base = self.settings.geoparquet_dir.resolve()
        if base not in candidate.parents and candidate != base:
            raise ResourceNotFoundError(f"Dataset path escapes geoparquet_dir: {filename}")
        return candidate

    def query_subsidence(self, request: SubsidenceQueryRequest) -> SubsidenceQueryResponse:
        """Query high-risk InSAR points, optionally intersected with asset polygons."""
        points_path = self._resolve_dataset_path(request.dataset)
        if not points_path.exists():
            raise ResourceNotFoundError(
                f"InSAR dataset not found: {request.dataset}",
                details={"path": str(points_path)},
            )

        if request.asset_name or request.asset_type:
            assets_path = self._resolve_dataset_path(request.assets_dataset)
            if not assets_path.exists():
                raise ResourceNotFoundError(
                    f"Assets dataset not found: {request.assets_dataset}",
                    details={"path": str(assets_path)},
                )
            rows = self.lake.query_points_intersecting_assets(
                points_parquet=points_path,
                assets_parquet=assets_path,
                asset_type=request.asset_type,
                asset_name=request.asset_name,
                max_velocity_mm_yr=request.max_velocity_mm_yr,
                min_coherence=request.min_coherence,
                buffer_meters=request.buffer_meters,
                limit=request.limit,
            )
        else:
            max_vel = (
                request.max_velocity_mm_yr
                if request.max_velocity_mm_yr is not None
                else 1_000_000.0
            )
            rows = self.lake.query_high_risk_points(
                parquet_file=points_path,
                max_velocity_mm_yr=max_vel,
                min_coherence=request.min_coherence,
                bbox=request.bbox.as_tuple() if request.bbox else None,
                limit=request.limit,
            )

        alerts = [SubsidenceAlertPoint(**row) for row in rows]
        fc = rows_to_geojson_feature_collection(rows, id_key="point_id")
        return SubsidenceQueryResponse(
            count=len(alerts),
            alerts=alerts,
            geojson=FeatureCollectionResponse(**fc),
        )

    def export_geojson(
        self,
        *,
        dataset: str = "demo_insar.parquet",
        max_velocity_mm_yr: float | None = None,
        min_coherence: float = 0.0,
        bbox: tuple[float, float, float, float] | None = None,
        limit: int = 5000,
    ) -> FeatureCollectionResponse:
        """Export filtered InSAR GeoParquet points as GeoJSON."""
        points_path = self._resolve_dataset_path(dataset)
        if not points_path.exists():
            raise ResourceNotFoundError(
                f"InSAR dataset not found: {dataset}",
                details={"path": str(points_path)},
            )
        valid_bbox = validate_bbox(bbox) if bbox is not None else None
        fc = self.lake.export_geojson(
            points_path,
            max_velocity_mm_yr=max_velocity_mm_yr,
            min_coherence=min_coherence,
            bbox=valid_bbox,
            limit=limit,
        )
        return FeatureCollectionResponse(**fc)
