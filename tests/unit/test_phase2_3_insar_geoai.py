"""Unit & API tests for InSAR runtime readiness, SVD network inversion, and GeoAI IoU benchmark."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from sar_copilot.pipelines.geoai.siamese_head import (
    build_siamese_sar_head,
    compute_segmentation_metrics,
)
from sar_copilot.pipelines.insar.sbas_processor import SBASProcessor
from scripts.eval_geoai_head import evaluate_geoai_benchmark


def test_sbas_network_builder_and_svd_inversion_exact_recovery() -> None:
    dates = ["2026-01-01", "2026-01-13", "2026-01-25", "2026-02-06", "2026-02-18"]
    pairs = SBASProcessor.build_sbas_interferogram_network(
        dates, max_temporal_days=30, max_neighbors_per_scene=2
    )
    assert len(pairs) >= 4

    # True epoch displacements (T=5, N=2 points)
    true_disp = np.array(
        [
            [0.0, 0.0],
            [-2.0, 0.5],
            [-5.0, 1.0],
            [-9.0, 1.5],
            [-14.0, 2.0],
        ],
        dtype=float,
    )
    pair_disp = np.vstack(
        [true_disp[p["sec_idx"]] - true_disp[p["ref_idx"]] for p in pairs]
    )
    recovered = SBASProcessor.invert_interferogram_stack_svd(dates, pairs, pair_disp)
    assert np.allclose(recovered, true_disp, atol=1e-4)


def test_insar_readiness_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/api/v1/insar/readiness")
    assert resp.status_code == 200
    body = resp.json()
    assert "dependencies" in body
    assert "pygmtsar" in body["dependencies"]
    assert "mintpy" in body["dependencies"]
    assert "snaphu_bin" in body["dependencies"]


def test_geoai_iou_benchmark_and_siamese_head() -> None:
    gt = np.array([[True, True], [False, False]])
    pred = np.array([[True, False], [False, False]])
    m = compute_segmentation_metrics(pred, gt)
    assert m.precision == 1.0
    assert m.recall == 0.5
    assert m.iou == 0.5

    # Build optional PyTorch head cleanly (returns None if torch missing, model if installed)
    _ = build_siamese_sar_head()

    report = evaluate_geoai_benchmark(backend="sar_physics", device="cpu", chip_size=128)
    assert report["tasks"]["flood_change"]["iou"] >= 0.75
    assert report["tasks"]["construction_change"]["iou"] >= 0.75
