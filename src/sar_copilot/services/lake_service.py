"""Service orchestrating DuckDB Spatial lake queries and GeoJSON exports."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from sar_copilot.core.config import Settings
from sar_copilot.core.exceptions import ResourceNotFoundError, ValidationDomainError
from sar_copilot.pipelines.lake.duckdb_store import SpatialLake
from sar_copilot.pipelines.lake.exports import (
    ExportFormat,
    export_vector_artifact,
    extract_transect_profile,
    list_lake_datasets,
)
from sar_copilot.schemas.lake import (
    AssetUploadResponse,
    DatasetCatalogResponse,
    FeatureCollectionResponse,
    SubsidenceAlertPoint,
    SubsidenceQueryRequest,
    SubsidenceQueryResponse,
    TransectProfileRequest,
    TransectProfileResponse,
)
from sar_copilot.utils.geo import (
    geodataframe_to_feature_collection,
    rows_to_geojson_feature_collection,
    validate_bbox,
)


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

    def ingest_assets_bytes(
        self,
        raw_bytes: bytes,
        *,
        filename: str,
        dataset_name: str = "demo_assets.parquet",
        default_asset_type: str = "infrastructure",
        append: bool = True,
    ) -> AssetUploadResponse:
        """Load GeoJSON, Shapefile (.zip), or KML bytes into SpatialLake assets GeoParquet."""
        suffix = Path(filename).suffix.lower() or ".geojson"
        if suffix not in {".geojson", ".json", ".zip", ".kml", ".gpkg"}:
            raise ValidationDomainError(
                f"Unsupported vector format '{suffix}'. "
                "Use GeoJSON, zipped Shapefile, KML, or GPKG."
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_file = Path(tmpdir) / f"upload{suffix}"
            tmp_file.write_bytes(raw_bytes)
            read_target: str = (
                f"zip://{tmp_file}" if suffix == ".zip" else str(tmp_file)
            )
            try:
                gdf = gpd.read_file(read_target)
            except Exception as exc:
                raise ValidationDomainError(f"Failed to parse vector asset file: {exc}") from exc

        return self.ingest_assets_gdf(
            gdf,
            dataset_name=dataset_name,
            default_asset_type=default_asset_type,
            append=append,
        )

    def ingest_assets_geojson_dict(
        self,
        geojson_obj: dict[str, Any],
        *,
        dataset_name: str = "demo_assets.parquet",
        default_asset_type: str = "infrastructure",
        append: bool = True,
    ) -> AssetUploadResponse:
        """Load a GeoJSON FeatureCollection dict into SpatialLake assets GeoParquet."""
        features = geojson_obj.get("features", [])
        if not features:
            raise ValidationDomainError("Uploaded GeoJSON contains no features.")
        gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
        return self.ingest_assets_gdf(
            gdf,
            dataset_name=dataset_name,
            default_asset_type=default_asset_type,
            append=append,
        )

    def ingest_assets_gdf(
        self,
        gdf: gpd.GeoDataFrame,
        *,
        dataset_name: str = "demo_assets.parquet",
        default_asset_type: str = "infrastructure",
        append: bool = True,
    ) -> AssetUploadResponse:
        """Normalize schema/CRS and persist asset footprints into GeoParquet."""
        if gdf.empty:
            raise ValidationDomainError("Uploaded asset vector dataset is empty.")

        norm = gdf.copy()
        norm = norm.set_crs("EPSG:4326") if norm.crs is None else norm.to_crs("EPSG:4326")

        if "asset_name" not in norm.columns:
            for candidate in ("name", "Name", "title", "id"):
                if candidate in norm.columns:
                    norm["asset_name"] = norm[candidate].astype(str)
                    break
            else:
                norm["asset_name"] = [f"Asset_{i + 1}" for i in range(len(norm))]

        if "asset_id" not in norm.columns:
            norm["asset_id"] = [f"asset_{i + 1:03d}" for i in range(len(norm))]
        if "asset_type" not in norm.columns:
            norm["asset_type"] = default_asset_type

        target_path = self._resolve_dataset_path(dataset_name)
        if append and target_path.exists():
            existing = gpd.read_parquet(target_path)
            if existing.crs is None:
                existing = existing.set_crs("EPSG:4326")
            combined = pd.concat([existing, norm], ignore_index=True)
            combined = gpd.GeoDataFrame(combined, geometry="geometry", crs="EPSG:4326")
            # Keep latest definition when duplicate asset_name uploaded.
            norm = combined.drop_duplicates(subset=["asset_name"], keep="last").reset_index(
                drop=True
            )

        records = norm.to_dict(orient="records")
        out_path = self.lake.write_infrastructure_assets(records, filename=target_path.name)
        bounds = [round(float(v), 6) for v in norm.total_bounds]
        asset_types = sorted({str(t) for t in norm["asset_type"].dropna().tolist()})
        fc = geodataframe_to_feature_collection(norm)

        return AssetUploadResponse(
            dataset=target_path.name,
            asset_count=int(len(norm)),
            asset_types=asset_types,
            bounds=bounds,
            output_parquet=str(out_path),
            geojson=FeatureCollectionResponse(**fc),
        )

    def list_datasets(self) -> DatasetCatalogResponse:
        """List available GeoParquet tables and COG layers."""
        data = list_lake_datasets(
            self.settings.geoparquet_dir,
            self.settings.cog_dir,
            titiler_url=self.settings.titiler_url,
        )
        return DatasetCatalogResponse(**data)

    def get_transect_profile(self, request: TransectProfileRequest) -> TransectProfileResponse:
        """Compute cross-section displacement & elevation profile along a line."""
        points_path = self._resolve_dataset_path(request.dataset)
        if not points_path.exists():
            raise ResourceNotFoundError(
                f"InSAR dataset not found: {request.dataset}",
                details={"path": str(points_path)},
            )
        profile = extract_transect_profile(
            points_path,
            start_lon=request.start_lon,
            start_lat=request.start_lat,
            end_lon=request.end_lon,
            end_lat=request.end_lat,
            buffer_m=request.buffer_m,
            min_coherence=request.min_coherence,
        )
        return TransectProfileResponse(**profile)

    def export_dataset_format(
        self,
        *,
        dataset: str,
        export_format: ExportFormat,
        max_velocity_mm_yr: float | None = None,
        min_coherence: float = 0.0,
    ) -> tuple[bytes, str, str]:
        """Export a lake GeoParquet dataset to DXF, GPKG, Zipped Shapefile, or GeoJSON."""
        target_path = self._resolve_dataset_path(dataset)
        if not target_path.exists():
            raise ResourceNotFoundError(
                f"Dataset not found: {dataset}",
                details={"path": str(target_path)},
            )
        return export_vector_artifact(
            target_path,
            export_format=export_format,
            max_velocity_mm_yr=max_velocity_mm_yr,
            min_coherence=min_coherence,
        )
