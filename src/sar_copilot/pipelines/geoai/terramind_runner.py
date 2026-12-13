"""Multimodal SAR + Optical Foundation Model runner (TerraMind / TerraTorch + SAR physics)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from sar_copilot.pipelines.geoai.coherence import (
    apply_prior_attention_change_head,
    compute_coherence_change_map,
    compute_sar_to_optical_confidence,
)
from sar_copilot.utils.cog import build_titiler_urls, write_cog

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GeoAIInferenceRequest:
    """Request parameters for multimodal SAR change detection or SAR-to-Optical translation."""

    task: Literal["flood_change", "construction_change", "coherence_change", "sar_to_optical"]
    sar_before_path: Path
    sar_after_path: Path
    output_cog_path: Path
    model_id: str = "ibm-esa-geospatial/TerraMind-1.0-base"
    optical_before_path: Path | None = None
    optical_after_path: Path | None = None
    dem_path: Path | None = None
    chip_size: int = 224
    overlap: int = 32
    threshold: float = 0.5
    device: str = "auto"
    backend: Literal["auto", "terratorch", "sar_physics"] = "auto"
    use_prior_attention_head: bool = False
    ccd_window_size: int = 5
    titiler_url: str = "http://localhost:8080"
    cog_dir: Path | None = None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid transform."""
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _to_decibels(sar_arr: np.ndarray) -> np.ndarray:
    """Convert linear RTC backscatter to dB, preserving arrays already in dB scale."""
    finite = sar_arr[np.isfinite(sar_arr)]
    if finite.size == 0:
        return np.zeros_like(sar_arr, dtype=np.float32)
    if float(np.nanpercentile(finite, 5)) < -0.5:
        return sar_arr.astype(np.float32)
    return (10.0 * np.log10(np.clip(sar_arr, 1e-6, None))).astype(np.float32)


def _ensure_two_pol_sar(arr: np.ndarray) -> np.ndarray:
    """Normalize SAR array to shape (2, H, W) representing (VV, VH)."""
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (C, H, W) SAR array, got shape {arr.shape}")
    if arr.shape[0] == 1:
        return np.repeat(arr, 2, axis=0)
    return arr[:2]


def _hann_weight_window(height: int, width: int) -> np.ndarray:
    """Create a 2D raised-cosine blending window with non-zero borders."""
    wy = np.hanning(height + 2)[1:-1] if height > 1 else np.ones(1, dtype=np.float32)
    wx = np.hanning(width + 2)[1:-1] if width > 1 else np.ones(1, dtype=np.float32)
    win = np.outer(wy, wx).astype(np.float32)
    return np.clip(win, 0.05, 1.0)


def _compute_slope_degrees(dem: np.ndarray, pixel_size_x: float, pixel_size_y: float) -> np.ndarray:
    """Estimate terrain slope in degrees from a DEM array."""
    dx = max(abs(pixel_size_x), 1e-3)
    dy = max(abs(pixel_size_y), 1e-3)
    grad_y, grad_x = np.gradient(np.nan_to_num(dem, nan=0.0), dy, dx)
    return np.degrees(np.arctan(np.hypot(grad_x, grad_y))).astype(np.float32)


class TerraMindRunner:
    """Multimodal TerraMind / TerraTorch runner with physics-calibrated SAR fallback."""

    def __init__(
        self,
        model_id: str = "ibm-esa-geospatial/TerraMind-1.0-base",
        device: str = "auto",
        weights_dir: Path | None = None,
        checkpoint_path: Path | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.weights_dir = weights_dir
        self.checkpoint_path = checkpoint_path
        self._terratorch_models: dict[str, Any] = {}

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _discover_local_checkpoint(self, model_id: str) -> Path | None:
        """Look for pre-cached model weights in models_weights/ for air-gapped runs."""
        if self.checkpoint_path is not None and self.checkpoint_path.exists():
            return self.checkpoint_path
        if self.weights_dir is None or not self.weights_dir.exists():
            return None
        safe_name = model_id.replace("/", "--")
        for candidate in (
            self.weights_dir / safe_name / "model.safetensors",
            self.weights_dir / safe_name / "pytorch_model.bin",
            self.weights_dir / f"{model_id.split('/')[-1]}.pt",
        ):
            if candidate.exists():
                return candidate
        return None

    def _load_terratorch_model(
        self, model_id: str, device: str, task: str = "flood_change"
    ) -> Any | None:
        """Attempt to load TerraMind / TerraTorch model for multimodal inference."""
        mode_key = "generate" if task == "sar_to_optical" else "backbone"
        if mode_key in self._terratorch_models:
            return self._terratorch_models[mode_key]

        try:
            import torch
            from terratorch.registry import BACKBONE_REGISTRY, FULL_MODEL_REGISTRY
        except ImportError:
            return None

        try:
            from terratorch.utils import InvalidModelError
        except ImportError:
            InvalidModelError = KeyError  # type: ignore[misc,assignment]

        resolved_device = self._resolve_device(device)
        local_ckpt = self._discover_local_checkpoint(model_id)
        if task == "sar_to_optical":
            registries = (FULL_MODEL_REGISTRY, BACKBONE_REGISTRY)
            candidates = [
                "terratorch_terramind_v1_base_generate",
                "terramind_v1_base_generate",
                model_id,
                "terratorch_terramind_v1_base",
                "terramind_v1_base",
            ]
        else:
            registries = (BACKBONE_REGISTRY, FULL_MODEL_REGISTRY)
            candidates = [
                "terratorch_terramind_v1_base",
                "terramind_v1_base",
                model_id,
                model_id.split("/")[-1],
                "terratorch_terramind_v1_large",
                "terramind_v1_large",
            ]
        for registry in registries:
            for name in candidates:
                try:
                    build_kwargs: dict[str, Any] = {
                        "pretrained": local_ckpt is None,
                        "modalities": ["S1GRD"],
                    }
                    if name.endswith("_generate"):
                        build_kwargs["output_modalities"] = ["S2L2A"]
                        build_kwargs["standardize"] = True
                        build_kwargs["timesteps"] = 10
                    model = registry.build(name, **build_kwargs)
                    if local_ckpt is not None and local_ckpt.suffix in {".pt", ".pth", ".bin"}:
                        state = torch.load(local_ckpt, map_location=resolved_device)
                        model.load_state_dict(state, strict=False)
                    model = model.to(resolved_device)
                    model.eval()
                    self._terratorch_models[mode_key] = model
                    return model
                except (
                    KeyError,
                    ValueError,
                    RuntimeError,
                    OSError,
                    TypeError,
                    InvalidModelError,
                ) as exc:
                    logger.debug("TerraTorch candidate '%s' skipped: %s", name, exc)
        return None

    @staticmethod
    def _read_and_align(
        path: Path,
        ref_shape: tuple[int, int],
        ref_crs: Any,
        ref_transform: Any,
    ) -> np.ndarray:
        """Read a GeoTIFF and reproject it onto the reference raster grid."""
        with rasterio.open(path) as src:
            data = src.read().astype(np.float32)
            if src.nodata is not None:
                data = np.where(data == src.nodata, np.nan, data)

            if (
                src.height == ref_shape[0]
                and src.width == ref_shape[1]
                and src.crs == ref_crs
                and src.transform == ref_transform
            ):
                return data

            dst = np.full((src.count, ref_shape[0], ref_shape[1]), np.nan, dtype=np.float32)
            for band_idx in range(src.count):
                reproject(
                    source=data[band_idx],
                    destination=dst[band_idx],
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=np.nan,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
            return dst

    def _load_aligned_inputs(self, request: GeoAIInferenceRequest) -> dict[str, Any]:
        """Load before/after SAR and optional Optical/DEM layers aligned to SAR before."""
        if not request.sar_before_path.exists():
            raise FileNotFoundError(f"SAR before raster not found: {request.sar_before_path}")
        if not request.sar_after_path.exists():
            raise FileNotFoundError(f"SAR after raster not found: {request.sar_after_path}")

        with rasterio.open(request.sar_before_path) as ref:
            sar_before = ref.read().astype(np.float32)
            if ref.nodata is not None:
                sar_before = np.where(sar_before == ref.nodata, np.nan, sar_before)
            ref_crs = ref.crs
            ref_transform = ref.transform
            ref_shape = (ref.height, ref.width)
            bounds = ref.bounds

        sar_after = self._read_and_align(
            request.sar_after_path, ref_shape, ref_crs, ref_transform
        )

        dem: np.ndarray | None = None
        if request.dem_path is not None and request.dem_path.exists():
            dem_stack = self._read_and_align(request.dem_path, ref_shape, ref_crs, ref_transform)
            dem = dem_stack[0]

        opt_before: np.ndarray | None = None
        if request.optical_before_path is not None and request.optical_before_path.exists():
            opt_before = self._read_and_align(
                request.optical_before_path, ref_shape, ref_crs, ref_transform
            )

        opt_after: np.ndarray | None = None
        if request.optical_after_path is not None and request.optical_after_path.exists():
            opt_after = self._read_and_align(
                request.optical_after_path, ref_shape, ref_crs, ref_transform
            )

        return {
            "sar_before": _ensure_two_pol_sar(sar_before),
            "sar_after": _ensure_two_pol_sar(sar_after),
            "dem": dem,
            "optical_before": opt_before,
            "optical_after": opt_after,
            "crs": ref_crs,
            "transform": ref_transform,
            "shape": ref_shape,
            "bounds": bounds,
        }

    def _predict_tile_terratorch(
        self,
        model: Any,
        task: str,
        sar_before_db: np.ndarray,
        sar_after_db: np.ndarray,
        device: str,
    ) -> np.ndarray:
        """Run TerraMind / TerraTorch token-similarity change or translation on one tile."""
        import torch
        import torch.nn.functional as F

        def _norm_s1(arr: np.ndarray) -> torch.Tensor:
            clean = np.nan_to_num(arr, nan=-15.0)
            norm = np.clip((clean + 15.0) / 10.0, -3.0, 3.0)
            return torch.from_numpy(norm).unsqueeze(0).float().to(device)

        h, w = sar_before_db.shape[1], sar_before_db.shape[2]
        with torch.inference_mode():
            t_before = _norm_s1(sar_before_db)
            t_after = _norm_s1(sar_after_db)

            feat_b = model({"S1GRD": t_before})
            feat_a = model({"S1GRD": t_after})
            emb_b = feat_b[-1] if isinstance(feat_b, (list, tuple)) else feat_b
            emb_a = feat_a[-1] if isinstance(feat_a, (list, tuple)) else feat_a

            if task == "sar_to_optical":
                if isinstance(feat_a, dict) and "S2L2A" in feat_a:
                    s2 = feat_a["S2L2A"]
                    rgb = s2[:, [3, 2, 1], :, :] if s2.shape[1] >= 4 else s2[:, :3, :, :]
                    rgb_up = F.interpolate(rgb, size=(h, w), mode="bilinear", align_corners=False)
                else:
                    if emb_a.ndim == 3:
                        tokens = emb_a.shape[1]
                        side = int(np.sqrt(tokens))
                        emb_a = (
                            emb_a[:, : side * side, :]
                            .transpose(1, 2)
                            .reshape(1, -1, side, side)
                        )
                    rgb = emb_a[:, :3, :, :]
                    rgb_up = F.interpolate(rgb, size=(h, w), mode="bilinear", align_corners=False)
                out = rgb_up.squeeze(0).cpu().numpy()
                lo, hi = np.percentile(out, 2), np.percentile(out, 98)
                scaled = np.clip((out - lo) / max(hi - lo, 1e-5), 0.0, 1.0) * 255.0
                return scaled.astype(np.float32)

            if emb_b.ndim == 3:
                cos_sim = F.cosine_similarity(emb_b, emb_a, dim=-1)
                dist = (1.0 - cos_sim) * 0.5
                side = int(np.sqrt(dist.shape[1]))
                dist_map = dist[:, : side * side].reshape(1, 1, side, side)
            else:
                cos_sim = F.cosine_similarity(emb_b, emb_a, dim=1, keepdim=True)
                dist_map = (1.0 - cos_sim) * 0.5

            prob = F.interpolate(dist_map, size=(h, w), mode="bilinear", align_corners=False)
            return np.clip(prob.squeeze(0).cpu().numpy(), 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _predict_tile_sar_physics(
        task: str,
        sar_before_db: np.ndarray,
        sar_after_db: np.ndarray,
        dem: np.ndarray | None,
        pixel_size_x: float,
        pixel_size_y: float,
    ) -> np.ndarray:
        """Physics-calibrated SAR change & false-color translation baseline."""
        vv_b, vh_b = sar_before_db[0], sar_before_db[1]
        vv_a, vh_a = sar_after_db[0], sar_after_db[1]
        delta_vv = vv_a - vv_b
        delta_vh = vh_a - vh_b

        if task == "flood_change":
            drop_score = -(delta_vv + 0.7 * delta_vh)
            low_backscatter = (-12.5 - vv_a) * 0.35
            raw_logit = (drop_score - 2.5) * 0.8 + low_backscatter
            prob = _sigmoid(raw_logit)

            if dem is not None:
                slope_deg = _compute_slope_degrees(dem, pixel_size_x, pixel_size_y)
                terrain_weight = np.where(slope_deg > 12.0, 0.15, 1.0).astype(np.float32)
                prob = prob * terrain_weight

            return np.clip(prob[np.newaxis, :, :], 0.0, 1.0).astype(np.float32)

        if task == "construction_change":
            gain_score = 0.7 * delta_vv + 0.5 * delta_vh
            bright_target = (vv_a + 11.0) * 0.25
            raw_logit = (gain_score - 2.4) * 0.85 + bright_target
            prob = _sigmoid(raw_logit)
            return np.clip(prob[np.newaxis, :, :], 0.0, 1.0).astype(np.float32)

        if task == "coherence_change":
            ccd_prob, _, _ = compute_coherence_change_map(
                sar_before_db, sar_after_db, window_size=5
            )
            return np.clip(ccd_prob[np.newaxis, :, :], 0.0, 1.0).astype(np.float32)

        if task == "sar_to_optical":
            r = np.clip((vv_a + 25.0) / 25.0, 0.0, 1.0)
            g = np.clip((vh_a + 30.0) / 25.0, 0.0, 1.0)
            b = np.clip(((vv_a - vh_a) - 2.0) / 12.0, 0.0, 1.0)
            rgb = np.stack([r, g, b], axis=0) * 255.0
            return np.nan_to_num(rgb, nan=0.0).astype(np.float32)

        raise ValueError(f"Unsupported GeoAI task: {task}")

    def _run_tiled_inference(
        self,
        request: GeoAIInferenceRequest,
        sar_before_db: np.ndarray,
        sar_after_db: np.ndarray,
        dem: np.ndarray | None,
        pixel_size_x: float,
        pixel_size_y: float,
        terratorch_model: Any | None,
        resolved_device: str,
    ) -> np.ndarray:
        """Run overlapping sliding-window inference with Hann-window blending."""
        _, height, width = sar_before_db.shape
        out_channels = 3 if request.task == "sar_to_optical" else 1

        chip = max(16, min(request.chip_size, height, width))
        overlap = min(request.overlap, chip // 2)
        step = max(1, chip - overlap)

        accum = np.zeros((out_channels, height, width), dtype=np.float32)
        weights = np.zeros((1, height, width), dtype=np.float32)
        window_weight = _hann_weight_window(chip, chip)[np.newaxis, :, :]

        y_starts = list(range(0, max(1, height - chip + 1), step))
        if y_starts[-1] + chip < height:
            y_starts.append(height - chip)

        x_starts = list(range(0, max(1, width - chip + 1), step))
        if x_starts[-1] + chip < width:
            x_starts.append(width - chip)

        for y0 in y_starts:
            y1 = y0 + chip
            for x0 in x_starts:
                x1 = x0 + chip
                sb_tile = sar_before_db[:, y0:y1, x0:x1]
                sa_tile = sar_after_db[:, y0:y1, x0:x1]
                dem_tile = dem[y0:y1, x0:x1] if dem is not None else None

                if terratorch_model is not None:
                    pred = self._predict_tile_terratorch(
                        model=terratorch_model,
                        task=request.task,
                        sar_before_db=sb_tile,
                        sar_after_db=sa_tile,
                        device=resolved_device,
                    )
                else:
                    pred = self._predict_tile_sar_physics(
                        task=request.task,
                        sar_before_db=sb_tile,
                        sar_after_db=sa_tile,
                        dem=dem_tile,
                        pixel_size_x=pixel_size_x,
                        pixel_size_y=pixel_size_y,
                    )

                accum[:, y0:y1, x0:x1] += pred * window_weight
                weights[:, y0:y1, x0:x1] += window_weight

        return accum / np.maximum(weights, 1e-6)

    def predict(self, request: GeoAIInferenceRequest) -> dict[str, Any]:
        """Run multimodal inference and emit a validated Cloud-Optimized GeoTIFF."""
        inputs = self._load_aligned_inputs(request)
        sar_before_db = _to_decibels(inputs["sar_before"])
        sar_after_db = _to_decibels(inputs["sar_after"])
        dem = inputs["dem"]
        transform = inputs["transform"]
        crs = inputs["crs"]
        bounds = inputs["bounds"]

        resolved_device = self._resolve_device(request.device or self.device)
        terratorch_model: Any | None = None
        if request.backend in ("auto", "terratorch"):
            terratorch_model = self._load_terratorch_model(
                model_id=request.model_id or self.model_id,
                device=resolved_device,
                task=request.task,
            )
            if request.backend == "terratorch" and terratorch_model is None:
                raise ImportError(
                    "TerraTorch / TerraMind could not be loaded for backend='terratorch'. "
                    "Install optional `geoai` dependencies or use backend='auto'."
                )

        backend_used = "terratorch" if terratorch_model is not None else "sar_physics"

        px_x = abs(transform.a) * (111_320.0 if crs and crs.is_geographic else 1.0)
        px_y = abs(transform.e) * (110_540.0 if crs and crs.is_geographic else 1.0)

        prediction = self._run_tiled_inference(
            request=request,
            sar_before_db=sar_before_db,
            sar_after_db=sar_after_db,
            dem=dem,
            pixel_size_x=px_x,
            pixel_size_y=px_y,
            terratorch_model=terratorch_model,
            resolved_device=resolved_device,
        )

        if request.task == "coherence_change":
            ccd_prob, ccd_unc, ccd_meta = compute_coherence_change_map(
                sar_before_db,
                sar_after_db,
                window_size=request.ccd_window_size,
            )
            # Blend tiled backbone output with fine-grained spatial CCD when TerraTorch ran.
            if backend_used == "terratorch":
                prediction = np.clip(0.45 * prediction + 0.55 * ccd_prob[np.newaxis], 0.0, 1.0)
            else:
                prediction = ccd_prob[np.newaxis, :, :]
            extra_ccd_stats: dict[str, Any] = {
                "mean_coherence": ccd_meta.mean_coherence,
                "mean_coherence_loss": ccd_meta.mean_coherence_loss,
                "mean_uncertainty": round(float(np.mean(ccd_unc)), 4),
            }
        else:
            extra_ccd_stats = {}

        valid_mask = np.isfinite(sar_before_db[0]) & np.isfinite(sar_after_db[0])

        if request.task == "sar_to_optical":
            rgb_uint8 = np.clip(np.rint(prediction), 0, 255).astype(np.uint8)
            rgb_uint8 = np.where(valid_mask[np.newaxis, :, :], rgb_uint8, 0)
            cog_path, is_valid_cog = write_cog(
                rgb_uint8,
                crs=crs,
                transform=transform,
                output_path=request.output_cog_path,
                nodata=0,
                descriptions=("red_proxy", "green_proxy", "blue_proxy"),
                overview_resampling="bilinear",
            )
            conf = compute_sar_to_optical_confidence(sar_after_db, rgb_uint8)
            summary_stats: dict[str, Any] = {
                "bands": 3,
                "dtype": "uint8",
                "valid_pixels": int(np.sum(valid_mask)),
                "structural_confidence_score": conf.structural_confidence_score,
                "hallucination_risk": conf.hallucination_risk,
            }
        else:
            prob_map = np.clip(prediction[0], 0.0, 1.0).astype(np.float32)
            uncertainty_map = (4.0 * prob_map * (1.0 - prob_map)).astype(np.float32)
            if request.use_prior_attention_head:
                prob_map, uncertainty_map = apply_prior_attention_change_head(
                    prob_map,
                    sar_before_db,
                    sar_after_db,
                    task=request.task,
                )
            binary_mask = (prob_map >= request.threshold).astype(np.float32)
            prob_out = np.where(valid_mask, prob_map, -9999.0).astype(np.float32)
            mask_out = np.where(valid_mask, binary_mask, -9999.0).astype(np.float32)
            stacked = np.stack([prob_out, mask_out], axis=0)

            cog_path, is_valid_cog = write_cog(
                stacked,
                crs=crs,
                transform=transform,
                output_path=request.output_cog_path,
                nodata=-9999.0,
                descriptions=("change_probability", "change_mask"),
                overview_resampling="nearest",
            )

            valid_count = max(1, int(np.sum(valid_mask)))
            changed_pixels = int(np.sum((binary_mask == 1.0) & valid_mask))
            changed_area_m2 = round(changed_pixels * px_x * px_y, 2)
            summary_stats = {
                "bands": 2,
                "dtype": "float32",
                "threshold": request.threshold,
                "changed_pixels": changed_pixels,
                "changed_area_pct": round((changed_pixels / valid_count) * 100.0, 2),
                "changed_area_m2": changed_area_m2,
                "mean_probability": round(float(np.mean(prob_map[valid_mask])), 4)
                if np.any(valid_mask)
                else 0.0,
                "mean_uncertainty": round(float(np.mean(uncertainty_map[valid_mask])), 4)
                if np.any(valid_mask)
                else 0.0,
                **extra_ccd_stats,
            }

        titiler_urls = build_titiler_urls(
            cog_path,
            titiler_url=request.titiler_url,
            cog_dir=request.cog_dir,
        )

        return {
            "status": "completed",
            "task": request.task,
            "model_id": request.model_id,
            "backend": backend_used,
            "device": resolved_device,
            "output_cog": str(cog_path),
            "valid_cog": is_valid_cog,
            "crs": str(crs) if crs else None,
            "bounds": [bounds.left, bounds.bottom, bounds.right, bounds.top],
            **summary_stats,
            **titiler_urls,
        }


FoundationModelRunner = TerraMindRunner
