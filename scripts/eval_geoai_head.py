"""Quantitative SAR flood/construction GeoAI benchmark (Precision, Recall, F1, IoU)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from sar_copilot.pipelines.geoai.siamese_head import compute_segmentation_metrics
from sar_copilot.pipelines.geoai.terramind_runner import GeoAIInferenceRequest, TerraMindRunner


def evaluate_geoai_benchmark(
    *,
    backend: str = "sar_physics",
    device: str = "auto",
    chip_size: int = 128,
) -> dict[str, object]:
    """Run synthetic flood & construction ground-truth evaluation across accuracy metrics."""
    rng = np.random.default_rng(42)
    transform = from_origin(78.47, 30.39, 0.0001, 0.0001)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        before = rng.normal(-9.5, 0.9, size=(2, chip_size, chip_size)).astype(np.float32)
        flood_after = before.copy()
        gt_flood = np.zeros((chip_size, chip_size), dtype=bool)
        gt_flood[32:96, 32:96] = True
        flood_after[0, gt_flood] -= 9.5
        flood_after[1, gt_flood] -= 7.5

        constr_after = before.copy()
        gt_constr = np.zeros((chip_size, chip_size), dtype=bool)
        gt_constr[24:72, 24:72] = True
        constr_after[0, gt_constr] += 8.0
        constr_after[1, gt_constr] += 6.5

        def _write(path: Path, arr: np.ndarray) -> None:
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                height=chip_size,
                width=chip_size,
                count=2,
                dtype="float32",
                crs="EPSG:4326",
                transform=transform,
            ) as dst:
                dst.write(arr)

        b_path = tmp / "before.tif"
        f_path = tmp / "flood_after.tif"
        c_path = tmp / "constr_after.tif"
        _write(b_path, before)
        _write(f_path, flood_after)
        _write(c_path, constr_after)

        runner = TerraMindRunner(device=device)
        reports = {}
        for task, after_p, gt in [
            ("flood_change", f_path, gt_flood),
            ("construction_change", c_path, gt_constr),
        ]:
            out_cog = tmp / f"{task}.tif"
            runner.predict(
                GeoAIInferenceRequest(
                    task=task,  # type: ignore[arg-type]
                    sar_before_path=b_path,
                    sar_after_path=after_p,
                    output_cog_path=out_cog,
                    chip_size=chip_size,
                    overlap=16,
                    threshold=0.5,
                    backend=backend,  # type: ignore[arg-type]
                    use_prior_attention_head=True,
                    device=device,
                    cog_dir=tmp,
                )
            )
            with rasterio.open(out_cog) as src:
                pred_mask = src.read(2) == 1.0
            metrics = compute_segmentation_metrics(pred_mask, gt)
            reports[task] = metrics.__dict__

    return {"backend": backend, "device": device, "tasks": reports}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GeoAI SAR segmentation IoU/F1 metrics.")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    print(json.dumps(evaluate_geoai_benchmark(backend=args.backend, device=args.device), indent=2))


if __name__ == "__main__":
    main()
