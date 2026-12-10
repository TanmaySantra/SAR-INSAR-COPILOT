"""Unit tests for Phase 2 GeoAI pipeline: TerraMindRunner, vectorization, and weight paths."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rio_cogeo.cogeo import cog_validate

from sar_copilot.pipelines.geoai.postprocess import vectorize_change_mask
from sar_copilot.pipelines.geoai.terramind_runner import GeoAIInferenceRequest, TerraMindRunner
from scripts.benchmark_terramind import run_benchmark
from scripts.download_weights import download_weights


def _write_tif(path: Path, arr: np.ndarray, crs: str, transform: rasterio.Affine) -> Path:
    data = np.asarray(arr, dtype=np.float32)
    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype="float32",
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(data)
    return path


def test_terramind_runner_and_vectorize_change_mask(tmp_path: Path) -> None:
    crs = "EPSG:32643"
    transform = from_origin(715000.0, 3167000.0, 10.0, 10.0)
    h, w = 96, 96

    sar_before = np.full((2, h, w), -8.0, dtype=np.float32)
    sar_before[1] = -14.0

    sar_after = sar_before.copy()
    # Large flood zone: 30x30 px = 900 px * 100 m2 = 90,000 m2
    sar_after[0, 20:50, 20:50] = -20.5
    sar_after[1, 20:50, 20:50] = -26.0
    # Tiny single-pixel noise (100 m2) -> should be filtered when min_area_m2=500
    sar_after[0, 5, 5] = -22.0
    sar_after[1, 5, 5] = -28.0

    b_path = _write_tif(tmp_path / "b.tif", sar_before, crs, transform)
    a_path = _write_tif(tmp_path / "a.tif", sar_after, crs, transform)
    out_cog = tmp_path / "cogs" / "flood.tif"
    out_pq = tmp_path / "geoparquet" / "flood_alerts.parquet"

    runner = TerraMindRunner(weights_dir=tmp_path / "models_weights")
    pred = runner.predict(
        GeoAIInferenceRequest(
            task="flood_change",
            sar_before_path=b_path,
            sar_after_path=a_path,
            output_cog_path=out_cog,
            chip_size=48,
            overlap=12,
            cog_dir=tmp_path / "cogs",
        )
    )
    assert pred["valid_cog"] is True
    ok, errs = cog_validate(str(out_cog), quiet=True)[:2]
    assert ok, errs

    vec = vectorize_change_mask(
        out_cog,
        task="flood_change",
        min_area_m2=500.0,
        min_confidence=0.5,
        output_parquet_path=out_pq,
    )
    assert vec["feature_count"] == 1
    assert vec["total_area_m2"] > 50_000.0
    assert out_pq.exists()

    gdf = gpd.read_parquet(out_pq)
    assert gdf.crs is not None
    assert gdf.crs.to_epsg() == 4326
    assert gdf.iloc[0]["task"] == "flood_change"


def test_local_weights_discovery_and_download_dry_run(tmp_path: Path) -> None:
    model_id = "ibm-esa-geospatial/TerraMind-1.0-base"
    target = download_weights(model_id, weights_dir=tmp_path, dry_run=True)
    assert target == tmp_path / "ibm-esa-geospatial--TerraMind-1.0-base"

    target.mkdir(parents=True, exist_ok=True)
    ckpt = target / "model.safetensors"
    ckpt.write_bytes(b"stub")

    runner = TerraMindRunner(model_id=model_id, weights_dir=tmp_path)
    assert runner._discover_local_checkpoint(model_id) == ckpt


def test_benchmark_terramind_runner_executes_and_reports_metrics() -> None:
    report = run_benchmark(sizes=[64], tasks=["flood_change"], repeats=1, chip_size=32)
    assert len(report["benchmarks"]) == 1
    row = report["benchmarks"][0]
    assert row["size_px"] == "64x64"
    assert row["valid_cog"] is True
    assert row["mean_ms"] > 0.0
