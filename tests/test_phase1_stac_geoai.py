"""Unit and integration tests for Phase 1: STAC ingestion, alignment, and GeoAI COG output."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from rio_cogeo.cogeo import cog_validate

from sar_copilot.api.main import app
from sar_copilot.geoai.cog import build_titiler_urls
from sar_copilot.geoai.foundation_model import FoundationModelRunner, GeoAIInferenceRequest
from sar_copilot.ingestion.stac_client import (
    AlignedChipRequest,
    STACIngestor,
    STACQuery,
    estimate_utm_crs,
)


def _write_test_geotiff(
    path: Path,
    array: np.ndarray,
    crs: str,
    transform: rasterio.Affine,
    nodata: float | None = None,
) -> Path:
    """Write a 2D or 3D float32 GeoTIFF for testing."""
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[1],
        width=arr.shape[2],
        count=arr.shape[0],
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(arr)
    return path


def _make_mock_item(
    item_id: str,
    collection_id: str,
    dt: datetime | None,
    bbox: list[float],
    asset_paths: dict[str, Path],
) -> SimpleNamespace:
    """Create a minimal PySTAC-compatible Item stub pointing to local GeoTIFFs."""
    return SimpleNamespace(
        id=item_id,
        collection_id=collection_id,
        datetime=dt,
        bbox=bbox,
        assets={key: SimpleNamespace(href=str(val)) for key, val in asset_paths.items()},
    )


def test_estimate_utm_crs_hemispheres() -> None:
    # New Delhi (Northern Hemisphere, ~77.2E, 28.6N -> UTM Zone 43N)
    assert estimate_utm_crs((77.1, 28.5, 77.3, 28.7)) == "EPSG:32643"
    # Sydney (Southern Hemisphere, ~151.2E, -33.8S -> UTM Zone 56S)
    assert estimate_utm_crs((151.0, -34.0, 151.3, -33.7)) == "EPSG:32756"


def test_stac_ingestor_search_normalizes_items() -> None:
    item = _make_mock_item(
        item_id="S1A_RTC_TEST_001",
        collection_id="sentinel-1-rtc",
        dt=datetime(2026, 5, 10, 6, 0, tzinfo=UTC),
        bbox=[77.19, 28.60, 77.22, 28.63],
        asset_paths={"vv": Path("vv.tif"), "vh": Path("vh.tif")},
    )
    fake_client = SimpleNamespace(
        search=lambda **kwargs: SimpleNamespace(items=lambda: [item])
    )
    ingestor = STACIngestor("https://example.org/stac/v1", catalog_client=fake_client)
    results = ingestor.search(
        STACQuery(bbox=(77.19, 28.60, 77.22, 28.63), date_range="2026-05-01/2026-05-15")
    )

    assert len(results) == 1
    assert results[0]["id"] == "S1A_RTC_TEST_001"
    assert results[0]["collection"] == "sentinel-1-rtc"
    assert results[0]["assets"] == ["vv", "vh"]
    assert results[0]["asset_hrefs"]["vv"] == "vv.tif"


def test_stac_ingestor_aligns_multimodal_chips_across_crs(tmp_path: Path) -> None:
    # Bbox inside UTM 43N (~77.20E, 28.61N) -> approx x=[715000..716280], y=[3166000..3167280]
    utm_crs = "EPSG:32643"
    sar_transform = from_origin(715000.0, 3167280.0, 10.0, 10.0)
    vv_before_path = _write_test_geotiff(
        tmp_path / "vv_t1.tif",
        np.full((64, 64), 0.12, dtype=np.float32),
        utm_crs,
        sar_transform,
    )
    vh_before_path = _write_test_geotiff(
        tmp_path / "vh_t1.tif",
        np.full((64, 64), 0.03, dtype=np.float32),
        utm_crs,
        sar_transform,
    )
    vv_after_path = _write_test_geotiff(
        tmp_path / "vv_t2.tif",
        np.full((64, 64), 0.01, dtype=np.float32),
        utm_crs,
        sar_transform,
    )
    vh_after_path = _write_test_geotiff(
        tmp_path / "vh_t2.tif",
        np.full((64, 64), 0.004, dtype=np.float32),
        utm_crs,
        sar_transform,
    )

    # Sentinel-2 optical and DEM in EPSG:4326 at coarser grid (still covering the same area).
    geo_transform = from_origin(77.18, 28.64, 0.0003, 0.0003)
    opt_red_path = _write_test_geotiff(
        tmp_path / "b04.tif",
        np.full((120, 120), 1200.0, dtype=np.float32),
        "EPSG:4326",
        geo_transform,
    )
    dem_path = _write_test_geotiff(
        tmp_path / "dem.tif",
        np.full((120, 120), 215.0, dtype=np.float32),
        "EPSG:4326",
        geo_transform,
    )

    bbox = (77.199, 28.613, 77.206, 28.619)
    sar_items = [
        _make_mock_item(
            "s1_t1",
            "sentinel-1-rtc",
            datetime(2026, 5, 1, tzinfo=UTC),
            list(bbox),
            {"vv": vv_before_path, "vh": vh_before_path},
        ),
        _make_mock_item(
            "s1_t2",
            "sentinel-1-rtc",
            datetime(2026, 5, 13, tzinfo=UTC),
            list(bbox),
            {"vv": vv_after_path, "vh": vh_after_path},
        ),
    ]
    opt_items = [
        _make_mock_item(
            "s2_t1",
            "sentinel-2-l2a",
            datetime(2026, 5, 3, tzinfo=UTC),
            list(bbox),
            {"B04": opt_red_path},
        )
    ]
    dem_items = [
        _make_mock_item(
            "dem_1",
            "cop-dem-glo-30",
            None,
            list(bbox),
            {"data": dem_path},
        )
    ]

    ingestor = STACIngestor("https://example.org/stac/v1")
    ds = ingestor.load_aligned_chips(
        AlignedChipRequest(
            bbox=bbox,
            sar_date_range="2026-05-01/2026-05-20",
            optical_bands=("B04",),
            resolution=10.0,
            crs=utm_crs,
        ),
        sar_items=sar_items,
        optical_items=opt_items,
        dem_items=dem_items,
        use_odc=False,
    )

    assert {"sar_vv", "sar_vh", "sar_vv_db", "sar_vh_db", "optical_B04", "dem"}.issubset(
        set(ds.data_vars)
    )
    assert ds.sizes["time"] == 2
    assert ds["sar_vv"].shape[1:] == ds["dem"].shape
    assert ds["sar_vv"].shape[1:] == ds["optical_B04"].shape[1:]
    assert str(ds.rio.crs) == utm_crs

    exported = ingestor.export_geotiff(
        ds, ["sar_vv", "sar_vh"], tmp_path / "sar_t1.tif", time_index=0
    )
    assert exported.exists()
    with rasterio.open(exported) as src:
        assert src.count == 2
        assert str(src.crs) == utm_crs


def test_foundation_model_flood_change_emits_valid_cog_and_dem_filters_slopes(
    tmp_path: Path,
) -> None:
    crs = "EPSG:32643"
    transform = from_origin(715000.0, 3167000.0, 10.0, 10.0)
    h, w = 128, 128

    # Baseline SAR dB: -8 dB VV, -14 dB VH
    sar_before = np.zeros((2, h, w), dtype=np.float32)
    sar_before[0] = -8.0
    sar_before[1] = -14.0

    # After SAR dB:
    # - Top-left flood zone (rows 16:48, cols 16:48): flat terrain, drop to -20 dB VV, -26 dB VH
    # - Bottom-right steep shadow zone (rows 80:112, cols 80:112): sharp drop, but steep DEM slope
    sar_after = sar_before.copy()
    sar_after[0, 16:48, 16:48] = -20.0
    sar_after[1, 16:48, 16:48] = -26.0
    sar_after[0, 80:112, 80:112] = -20.0
    sar_after[1, 80:112, 80:112] = -26.0

    # DEM: flat everywhere (200m) except steep hill (> 30 deg slope) in rows 80:112, cols 80:112
    dem = np.full((h, w), 200.0, dtype=np.float32)
    y_idx = np.arange(h, dtype=np.float32)[:, None]
    dem[80:112, 80:112] = 200.0 + (y_idx[80:112] - 80.0) * 15.0

    before_path = _write_test_geotiff(tmp_path / "sar_before.tif", sar_before, crs, transform)
    after_path = _write_test_geotiff(tmp_path / "sar_after.tif", sar_after, crs, transform)
    dem_path = _write_test_geotiff(tmp_path / "dem.tif", dem, crs, transform)
    out_cog = tmp_path / "cogs" / "flood_change.tif"

    runner = FoundationModelRunner()
    result = runner.predict(
        GeoAIInferenceRequest(
            task="flood_change",
            sar_before_path=before_path,
            sar_after_path=after_path,
            dem_path=dem_path,
            output_cog_path=out_cog,
            chip_size=64,
            overlap=16,
            threshold=0.5,
            cog_dir=tmp_path / "cogs",
            titiler_url="http://localhost:8080",
        )
    )

    assert result["status"] == "completed"
    assert result["backend"] == "sar_physics"
    assert result["valid_cog"] is True
    assert result["changed_pixels"] > 0
    assert result["cog_url_param"] == "/data/cogs/flood_change.tif"
    assert "%2Fdata%2Fcogs%2Fflood_change.tif" in result["tilejson_url"]

    is_valid, errors, _ = cog_validate(str(out_cog), quiet=True)
    assert is_valid, f"COG validation failed: {errors}"

    with rasterio.open(out_cog) as src:
        assert src.count == 2
        prob = src.read(1)
        mask = src.read(2)
        assert float(prob[24:40, 24:40].mean()) > 0.75
        assert float(mask[24:40, 24:40].mean()) == 1.0
        # Steep terrain slope should suppress flood probability below threshold.
        assert float(prob[88:104, 88:104].mean()) < 0.35
        assert float(mask[5:12, 5:12].mean()) == 0.0


def test_foundation_model_construction_and_sar_to_optical(tmp_path: Path) -> None:
    crs = "EPSG:32643"
    transform = from_origin(715000.0, 3167000.0, 10.0, 10.0)
    h, w = 80, 80

    # Linear RTC inputs (positive values)
    sar_before = np.full((2, h, w), 0.05, dtype=np.float32)
    sar_after = sar_before.copy()
    # Strong double-bounce construction gain in center patch
    sar_after[0, 20:50, 20:50] = 0.85
    sar_after[1, 20:50, 20:50] = 0.30

    before_path = _write_test_geotiff(tmp_path / "s1_b.tif", sar_before, crs, transform)
    after_path = _write_test_geotiff(tmp_path / "s1_a.tif", sar_after, crs, transform)

    runner = FoundationModelRunner()

    const_cog = tmp_path / "construction.tif"
    const_res = runner.predict(
        GeoAIInferenceRequest(
            task="construction_change",
            sar_before_path=before_path,
            sar_after_path=after_path,
            output_cog_path=const_cog,
            chip_size=48,
            overlap=12,
        )
    )
    assert const_res["valid_cog"] is True
    assert const_res["changed_pixels"] >= 600

    rgb_cog = tmp_path / "sar_rgb.tif"
    rgb_res = runner.predict(
        GeoAIInferenceRequest(
            task="sar_to_optical",
            sar_before_path=before_path,
            sar_after_path=after_path,
            output_cog_path=rgb_cog,
            chip_size=48,
            overlap=12,
        )
    )
    assert rgb_res["valid_cog"] is True
    assert rgb_res["bands"] == 3
    with rasterio.open(rgb_cog) as src:
        assert src.count == 3
        assert src.dtypes[0] == "uint8"


def test_terratorch_explicit_backend_raises_when_unavailable(tmp_path: Path) -> None:
    crs = "EPSG:32643"
    transform = from_origin(715000.0, 3167000.0, 10.0, 10.0)
    before_path = _write_test_geotiff(
        tmp_path / "b.tif", np.full((2, 32, 32), -10.0, dtype=np.float32), crs, transform
    )
    after_path = _write_test_geotiff(
        tmp_path / "a.tif", np.full((2, 32, 32), -10.0, dtype=np.float32), crs, transform
    )

    runner = FoundationModelRunner()
    with pytest.raises(ImportError, match="TerraTorch"):
        runner.predict(
            GeoAIInferenceRequest(
                task="flood_change",
                sar_before_path=before_path,
                sar_after_path=after_path,
                output_cog_path=tmp_path / "out.tif",
                backend="terratorch",
            )
        )


def test_titiler_url_builder_and_api_geoai_predict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cog_dir = tmp_path / "cogs"
    cog_dir.mkdir(parents=True, exist_ok=True)
    urls = build_titiler_urls(
        cog_dir / "flood_demo.tif", titiler_url="http://localhost:8080/", cog_dir=cog_dir
    )
    assert urls["cog_url_param"] == "/data/cogs/flood_demo.tif"
    assert urls["tiles_url"].startswith("http://localhost:8080/cog/tiles/WebMercatorQuad/")

    crs = "EPSG:32643"
    transform = from_origin(715000.0, 3167000.0, 10.0, 10.0)
    b_path = _write_test_geotiff(
        tmp_path / "api_b.tif", np.full((2, 64, 64), -8.0, dtype=np.float32), crs, transform
    )
    a_arr = np.full((2, 64, 64), -8.0, dtype=np.float32)
    a_arr[:, 16:40, 16:40] = -21.0
    a_path = _write_test_geotiff(tmp_path / "api_a.tif", a_arr, crs, transform)

    monkeypatch.setenv("COG_DIR", str(cog_dir))
    from sar_copilot.config import get_settings

    get_settings.cache_clear()
    try:
        client = TestClient(app)
        resp = client.post(
            "/geoai/predict",
            json={
                "task": "flood_change",
                "sar_before_path": str(b_path),
                "sar_after_path": str(a_path),
                "output_filename": "api_flood.tif",
                "chip_size": 32,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed"
        assert body["valid_cog"] is True
        assert (cog_dir / "api_flood.tif").exists()
    finally:
        get_settings.cache_clear()
