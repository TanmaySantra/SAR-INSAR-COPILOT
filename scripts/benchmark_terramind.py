"""Benchmark TerraMind / SAR GeoAI tiled inference latency, VRAM, and COG throughput."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import rasterio
from rasterio.transform import from_origin

from sar_copilot.core.config import get_settings
from sar_copilot.pipelines.geoai.terramind_runner import GeoAIInferenceRequest, TerraMindRunner


def _write_synthetic_sar(path: Path, size: int, offset_db: float) -> Path:
    rng = np.random.default_rng(42)
    arr = np.empty((2, size, size), dtype=np.float32)
    arr[0] = -9.0 + rng.normal(0.0, 1.2, size=(size, size))
    arr[1] = -15.0 + rng.normal(0.0, 1.2, size=(size, size))
    s = size // 4
    arr[:, s : 3 * s, s : 3 * s] += offset_db

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=2,
        dtype="float32",
        crs="EPSG:32643",
        transform=from_origin(715000.0, 3167000.0, 10.0, 10.0),
    ) as dst:
        dst.write(arr)
    return path


def _gpu_diagnostics(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {"torch_installed": False, "cuda_available": False, "gpu_name": None}
    try:
        import torch

        info["torch_installed"] = True
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available() and device != "cpu":
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def run_benchmark(
    *,
    sizes: list[int],
    tasks: list[Literal["flood_change", "construction_change", "sar_to_optical"]],
    backend: Literal["auto", "terratorch", "sar_physics"] = "auto",
    device: str = "auto",
    repeats: int = 3,
    chip_size: int = 224,
) -> dict[str, Any]:
    """Execute tiled GeoAI COG benchmarks across raster sizes and tasks."""
    settings = get_settings()
    runner = TerraMindRunner(
        model_id=settings.geoai_model_id,
        device=device,
        weights_dir=settings.models_weights_dir,
    )
    resolved_device = runner._resolve_device(device)
    hw = _gpu_diagnostics(resolved_device)

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for size in sizes:
            b_path = _write_synthetic_sar(tmp_dir / f"sar_b_{size}.tif", size, 0.0)
            a_path = _write_synthetic_sar(tmp_dir / f"sar_a_{size}.tif", size, -11.0)
            for task in tasks:
                out_cog = tmp_dir / f"cog_{task}_{size}.tif"
                req = GeoAIInferenceRequest(
                    task=task,
                    sar_before_path=b_path,
                    sar_after_path=a_path,
                    output_cog_path=out_cog,
                    chip_size=chip_size,
                    overlap=32,
                    device=resolved_device,
                    backend=backend,
                )

                # Warmup pass
                warmup_res = runner.predict(req)

                timings_ms: list[float] = []
                peak_vram_mb = 0.0
                if hw["cuda_available"] and resolved_device == "cuda":
                    import torch

                    torch.cuda.reset_peak_memory_stats()

                last_res: dict[str, Any] = warmup_res
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    last_res = runner.predict(req)
                    if hw["cuda_available"] and resolved_device == "cuda":
                        import torch

                        torch.cuda.synchronize()
                    timings_ms.append((time.perf_counter() - t0) * 1000.0)

                if hw["cuda_available"] and resolved_device == "cuda":
                    import torch

                    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

                mean_ms = sum(timings_ms) / len(timings_ms)
                mpix = (size * size) / 1_000_000.0
                results.append(
                    {
                        "size_px": f"{size}x{size}",
                        "task": task,
                        "backend_used": last_res["backend"],
                        "device": last_res["device"],
                        "mean_ms": round(mean_ms, 2),
                        "min_ms": round(min(timings_ms), 2),
                        "max_ms": round(max(timings_ms), 2),
                        "throughput_mpix_s": round(mpix / max(mean_ms / 1000.0, 1e-6), 3),
                        "peak_vram_mb": peak_vram_mb,
                        "valid_cog": last_res["valid_cog"],
                        "cog_kb": round(out_cog.stat().st_size / 1024.0, 2),
                    }
                )

    return {"hardware": hw, "resolved_device": resolved_device, "benchmarks": results}


def main() -> None:
    """CLI entrypoint for GeoAI GPU/CPU benchmarking."""
    parser = argparse.ArgumentParser(description="Benchmark TerraMind / SAR COG inference.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[224, 512])
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["flood_change", "construction_change", "sar_to_optical"],
    )
    parser.add_argument("--backend", choices=["auto", "terratorch", "sar_physics"], default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--chip-size", type=int, default=224)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report = run_benchmark(
        sizes=args.sizes,
        tasks=args.tasks,
        backend=args.backend,
        device=args.device,
        repeats=args.repeats,
        chip_size=args.chip_size,
    )

    print(
        f"Device: {report['resolved_device']} | CUDA: {report['hardware']['cuda_available']} "
        f"| GPU: {report['hardware']['gpu_name']}"
    )
    header = (
        f"{'Size':<10} {'Task':<20} {'Backend':<12} "
        f"{'Mean(ms)':<10} {'MPix/s':<9} {'VRAM(MB)':<9} {'COG'}"
    )
    print(header)
    for row in report["benchmarks"]:
        print(
            f"{row['size_px']:<10} {row['task']:<20} {row['backend_used']:<12} "
            f"{row['mean_ms']:<10} {row['throughput_mpix_s']:<9} {row['peak_vram_mb']:<9} "
            f"{row['valid_cog']}"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved benchmark JSON to {args.json_out}")


if __name__ == "__main__":
    main()
