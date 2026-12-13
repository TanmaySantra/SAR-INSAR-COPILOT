"""Unit and API tests for Phase B SAR GeoAI upgrades (CCD, prior-attention, confidence)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

from sar_copilot.pipelines.geoai.coherence import (
    apply_prior_attention_change_head,
    compute_coherence_change_map,
    compute_sar_to_optical_confidence,
)


def _write_dummy_sar_tif(path: Path, arr: np.ndarray) -> None:
    transform = from_origin(78.47, 30.39, 0.0002, 0.0002)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[1],
        width=arr.shape[2],
        count=arr.shape[0],
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(arr.astype(np.float32))


def test_ccd_detects_complex_and_intensity_disturbance() -> None:
    rng = np.random.default_rng(11)
    b_complex = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(32, 32)))
    a_complex = b_complex.copy()
    # Decorrelate center 10x10 patch
    a_complex[10:20, 10:20] = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(10, 10)))

    prob, unc, metrics = compute_coherence_change_map(b_complex, a_complex, window_size=5)
    assert prob.shape == (32, 32)
    assert unc.shape == (32, 32)
    assert float(prob[15, 15]) > float(prob[2, 2])
    assert metrics.disturbed_pixels > 0


def test_prior_attention_head_and_sar_to_optical_confidence() -> None:
    rng = np.random.default_rng(5)
    sar_b = rng.normal(-10.0, 1.5, size=(2, 32, 32)).astype(np.float32)
    sar_a = sar_b.copy()
    sar_a[:, 8:20, 8:20] -= 8.0
    base_prob = np.where(np.abs(sar_a[0] - sar_b[0]) > 4.0, 0.8, 0.1).astype(np.float32)

    refined, unc = apply_prior_attention_change_head(base_prob, sar_b, sar_a, task="flood_change")
    assert float(refined[14, 14]) > float(refined[2, 2])
    assert unc.shape == base_prob.shape

    lum = np.clip((sar_a[0] + 25.0) / 25.0 * 255.0, 0, 255).astype(np.uint8)
    rgb = np.stack([lum, lum, lum], axis=0)
    conf = compute_sar_to_optical_confidence(sar_a, rgb)
    assert 0.0 <= conf.structural_confidence_score <= 1.0
    assert conf.hallucination_risk in ("low", "medium", "high")


def test_geoai_ccd_and_confidence_api_endpoints(api_client: TestClient, tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    before = rng.normal(-9.0, 1.0, size=(2, 48, 48)).astype(np.float32)
    after = before.copy()
    # Scrub urban texture in center patch -> strong local coherence drop
    after[:, 14:34, 14:34] = rng.normal(-20.0, 2.5, size=(2, 20, 20)).astype(np.float32)

    before_path = tmp_path / "ccd_before.tif"
    after_path = tmp_path / "ccd_after.tif"
    _write_dummy_sar_tif(before_path, before)
    _write_dummy_sar_tif(after_path, after)

    ccd_resp = api_client.post(
        "/api/v1/geoai/coherence-change",
        json={
            "sar_before_path": str(before_path),
            "sar_after_path": str(after_path),
            "window_size": 5,
            "threshold": 0.45,
            "min_area_m2": 10.0,
        },
    )
    assert ccd_resp.status_code == 200
    body = ccd_resp.json()
    assert body["task"] == "coherence_change"
    assert body["mean_coherence"] is not None
    assert body["mean_uncertainty"] is not None

    prior_resp = api_client.post(
        "/api/v1/geoai/change-detection",
        json={
            "task": "flood_change",
            "sar_before_path": str(before_path),
            "sar_after_path": str(after_path),
            "backend": "sar_physics",
            "use_prior_attention_head": True,
            "min_area_m2": 10.0,
        },
    )
    assert prior_resp.status_code == 200
    assert prior_resp.json()["mean_uncertainty"] is not None

    s2o_resp = api_client.post(
        "/api/v1/geoai/sar-to-optical",
        json={"sar_path": str(after_path), "backend": "sar_physics"},
    )
    assert s2o_resp.status_code == 200
    s2o_body = s2o_resp.json()
    assert s2o_body["structural_confidence_score"] is not None
    assert s2o_body["hallucination_risk"] in ("low", "medium", "high")
