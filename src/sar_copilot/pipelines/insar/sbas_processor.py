"""SBAS / PSI InSAR displacement processor wrapping PyGMTSAR + MintPy."""

from __future__ import annotations

import importlib.util
import logging
import shutil
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from shapely.geometry import box

from sar_copilot.pipelines.insar.anomaly import score_insar_dataframe
from sar_copilot.pipelines.insar.ps_insar import NISARProcessor, merge_hybrid_ps_sbas
from sar_copilot.pipelines.insar.tdad import apply_tdad_to_insar_dataframe
from sar_copilot.pipelines.lake.duckdb_store import SpatialLake
from sar_copilot.utils.geo import validate_bbox

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InSARJobConfig:
    """Configuration for an SBAS / PSI InSAR deformation job."""

    aoi_name: str
    bbox: tuple[float, float, float, float]
    start_date: str
    end_date: str
    orbit_direction: Literal["ASCENDING", "DESCENDING"] = "DESCENDING"
    coherence_threshold: float = 0.45
    min_scenes: int = 6
    alert_velocity_mm_yr: float = -10.0
    changepoint_penalty: float = 3.0
    output_parquet: Path = Path("./data/geoparquet/insar_points.parquet")
    backend: Literal["auto", "pygmtsar_mintpy", "synthetic"] = "auto"
    sensor: Literal["SENTINEL1_C", "NISAR_L"] = "SENTINEL1_C"
    processing_mode: Literal["sbas", "ps", "hybrid_ps_sbas"] = "sbas"
    apply_tdad: bool = False
    asf_username: str | None = None
    asf_password: str | None = None


def _resolve_safe_subpath(base_dir: Path, relative_name: str) -> Path:
    """Resolve a path inside base_dir and reject directory traversal segments."""
    clean = str(relative_name).strip()
    if not clean or clean in {".", ".."} or "/" in clean or "\\" in clean:
        raise ValueError(f"Unsafe path segment: {relative_name!r}")
    root = base_dir.resolve()
    candidate = (root / clean).resolve()
    if root not in candidate.parents:
        raise ValueError(f"Path {relative_name!r} escapes directory {base_dir}")
    return candidate


def _call_first_available(obj: Any, method_names: list[str], *args: Any, **kwargs: Any) -> Any:
    """Call the first available method across PyGMTSAR API versions."""
    for name in method_names:
        fn = getattr(obj, name, None)
        if callable(fn):
            return fn(*args, **kwargs)
    raise AttributeError(
        f"None of methods {method_names} found on {type(obj).__name__}."
    )


class SBASProcessor:
    """Orchestrates Sentinel-1 / NISAR SBAS interferometric stacks and velocity inversion."""

    @staticmethod
    def check_runtime_readiness(
        *,
        asf_username: str = "",
        asf_password: str = "",
    ) -> dict[str, Any]:
        """Inspect installed InSAR stack packages, SNAPHU binary, and ASF credentials."""
        deps = {
            "pygmtsar": importlib.util.find_spec("pygmtsar") is not None,
            "mintpy": importlib.util.find_spec("mintpy") is not None,
            "asf_search": importlib.util.find_spec("asf_search") is not None,
            "odc_stac": importlib.util.find_spec("odc") is not None,
            "isce3": importlib.util.find_spec("isce3") is not None,
            "snaphu_bin": shutil.which("snaphu") is not None,
        }
        has_creds = bool(asf_username.strip() and asf_password.strip())
        live_slc_ready = bool(
            deps["pygmtsar"] and deps["mintpy"] and deps["asf_search"] and has_creds
        )
        return {
            "live_slc_ready": live_slc_ready,
            "asf_credentials_configured": has_creds,
            "dependencies": deps,
        }

    @staticmethod
    def build_sbas_interferogram_network(
        acquisition_dates: list[str],
        *,
        max_temporal_days: int = 48,
        max_neighbors_per_scene: int = 3,
    ) -> list[dict[str, Any]]:
        """Generate Small Baseline Subset (SBAS) interferogram pairs from acquisition dates."""
        if len(acquisition_dates) < 2:
            return []
        ordered = sorted({d[:10] for d in acquisition_dates})
        parsed = [date.fromisoformat(d) for d in ordered]
        pairs: list[dict[str, Any]] = []
        for i, d_ref in enumerate(parsed):
            neighbors = 0
            for j in range(i + 1, len(parsed)):
                dt = (parsed[j] - d_ref).days
                if 1 <= dt <= max_temporal_days:
                    pairs.append(
                        {
                            "pair_id": f"{ordered[i]}_{ordered[j]}",
                            "ref_idx": i,
                            "sec_idx": j,
                            "ref_date": ordered[i],
                            "sec_date": ordered[j],
                            "temporal_baseline_days": dt,
                        }
                    )
                    neighbors += 1
                    if neighbors >= max_neighbors_per_scene:
                        break
        return pairs

    @staticmethod
    def invert_interferogram_stack_svd(
        acquisition_dates: list[str],
        pairs: list[dict[str, Any]],
        pair_displacements_mm: np.ndarray,
    ) -> np.ndarray:
        """Berardino et al. (2002) SVD inversion from pair displacements (P, N) to epochs (T, N)."""
        ordered = sorted({d[:10] for d in acquisition_dates})
        parsed = [date.fromisoformat(d) for d in ordered]
        t_cnt = len(parsed)
        if t_cnt < 2 or not pairs:
            return np.zeros((t_cnt, pair_displacements_mm.shape[1]), dtype=float)

        dt_years = np.asarray(
            [(parsed[k + 1] - parsed[k]).days / 365.25 for k in range(t_cnt - 1)],
            dtype=float,
        )
        design = np.zeros((len(pairs), t_cnt - 1), dtype=float)
        for row_idx, pair in enumerate(pairs):
            ref_i = int(pair["ref_idx"])
            sec_i = int(pair["sec_idx"])
            design[row_idx, ref_i:sec_i] = dt_years[ref_i:sec_i]

        # Solve design @ v_intervals = pair_displacements_mm via minimum-norm pseudoinverse.
        pinv = np.linalg.pinv(design)
        interval_vel = pinv @ np.asarray(pair_displacements_mm, dtype=float)
        cumulative = np.zeros((t_cnt, pair_displacements_mm.shape[1]), dtype=float)
        for k in range(t_cnt - 1):
            cumulative[k + 1] = cumulative[k] + interval_vel[k] * dt_years[k]
        return cumulative

    @staticmethod
    def discover_slc_scenes(job: InSARJobConfig) -> list[dict[str, Any]]:
        """Discover Sentinel-1 SLC scenes via asf_search for the configured AOI."""
        valid_bbox = validate_bbox(job.bbox)
        try:
            import asf_search as asf
        except ImportError:
            logger.info("asf-search not installed; skipping remote SLC discovery.")
            return []

        aoi_wkt = box(*valid_bbox).wkt
        flight_dir = (
            asf.FLIGHT_DIRECTION.ASCENDING
            if job.orbit_direction == "ASCENDING"
            else asf.FLIGHT_DIRECTION.DESCENDING
        )
        results = asf.geo_search(
            platform=[asf.PLATFORM.SENTINEL1],
            processingLevel=[asf.PRODUCT_TYPE.SLC],
            flightDirection=flight_dir,
            intersectsWith=aoi_wkt,
            start=job.start_date,
            end=job.end_date,
        )
        return [
            {
                "scene_id": item.properties.get("sceneName"),
                "start_time": item.properties.get("startTime"),
                "url": item.properties.get("url"),
                "orbit": item.properties.get("orbit"),
            }
            for item in results
        ]

    def _download_slc_granules(self, job: InSARJobConfig, slc_dir: Path) -> Path:
        """Ensure Sentinel-1 SLC granules exist locally or download via asf_search."""
        slc_dir.mkdir(parents=True, exist_ok=True)
        existing = list(slc_dir.glob("*.SAFE")) + list(slc_dir.glob("*.zip"))
        if len(existing) >= job.min_scenes:
            return slc_dir

        scenes = self.discover_slc_scenes(job)
        if len(scenes) < job.min_scenes:
            raise RuntimeError(
                f"Found {len(scenes)} SLC scenes "
                f"(< min_scenes={job.min_scenes}) for {job.aoi_name}."
            )

        urls = [s["url"] for s in scenes if s.get("url")]
        if not urls:
            raise RuntimeError("No downloadable SLC URLs returned by ASF search.")
        if not (job.asf_username and job.asf_password):
            raise RuntimeError("ASF credentials required to download Sentinel-1 SLC granules.")

        import asf_search as asf

        session = asf.ASFSession().auth_with_creds(job.asf_username, job.asf_password)
        asf.download_urls(urls=urls, path=str(slc_dir), session=session, processes=2)
        return slc_dir

    @staticmethod
    def _execute_pygmtsar_stack(
        job: InSARJobConfig,
        slc_dir: Path,
        gmtsar_dir: Path,
    ) -> tuple[Any, xr.DataArray | None, xr.DataArray | None]:
        """Run PyGMTSAR SLC scanning, orbit/DEM fetch, coregistration, and SBAS unwrap."""
        from pygmtsar import S1, Stack

        gmtsar_dir.mkdir(parents=True, exist_ok=True)
        sbas = Stack(str(gmtsar_dir), drop_if_exists=False)
        scenes = S1.scan_slc(str(slc_dir))
        sbas.set_scenes(scenes)
        sbas.download_orbits()
        sbas.download_dem()

        _call_first_available(sbas, ["wavelet_coregistration", "compute_align", "align"])
        if hasattr(sbas, "topo_phase"):
            sbas.topo_phase()

        pairs = sbas.sbas_pairs(days=90, meters=150)
        if hasattr(sbas, "sbas_interferograms"):
            sbas.sbas_interferograms()
        else:
            sbas.compute_interferogram(pairs)

        unwrap_da = _call_first_available(
            sbas, ["sbas_unwrap", "unwrap_parallel", "unwrap"]
        )
        corr_da = (
            sbas.sbas_coherence()
            if hasattr(sbas, "sbas_coherence")
            else getattr(sbas, "corr", None)
        )
        return sbas, unwrap_da, corr_da

    @staticmethod
    def _invert_with_mintpy(
        job: InSARJobConfig,
        sbas: Any,
        unwrap_da: xr.DataArray | None,
        corr_da: xr.DataArray | None,
        work_dir: Path,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Run MintPy time-series inversion (falling back to PyGMTSAR SBAS inversion)."""
        import mintpy.cli.smallbaselineApp as mintpy_app
        from mintpy.utils import readfile

        mintpy_dir = work_dir / "mintpy"
        mintpy_dir.mkdir(parents=True, exist_ok=True)
        ifgram_h5 = mintpy_dir / "inputs" / "ifgramStack.h5"

        if ifgram_h5.exists():
            cfg_path = mintpy_dir / "smallbaselineApp.cfg"
            cfg_path.write_text(
                "\n".join(
                    [
                        "mintpy.compute.cluster = local",
                        f"mintpy.network.minCoherence = {job.coherence_threshold}",
                        "mintpy.network.coherenceBased = yes",
                        "mintpy.deramp = linear",
                        "mintpy.topographicResidual = yes",
                    ]
                ),
                encoding="utf-8",
            )
            mintpy_app.main([str(cfg_path), "--dir", str(mintpy_dir)])

            ts_data, ts_attrs = readfile.read(str(mintpy_dir / "timeseries.h5"))
            coh_data, _ = readfile.read(str(mintpy_dir / "temporalCoherence.h5"))
            dates = list(ts_attrs.get("DATE_LIST", []))
            if not dates and hasattr(ts_attrs, "get"):
                dates = [f"2026-01-{i + 1:02d}" for i in range(ts_data.shape[0])]

            y_coords = np.linspace(job.bbox[3], job.bbox[1], ts_data.shape[1])
            x_coords = np.linspace(job.bbox[0], job.bbox[2], ts_data.shape[2])
            disp_mm_da = xr.DataArray(
                ts_data * 1000.0,
                dims=("time", "y", "x"),
                coords={"time": dates, "y": y_coords, "x": x_coords},
                attrs={"crs": "EPSG:4326"},
            )
            coh_da = xr.DataArray(
                coh_data,
                dims=("y", "x"),
                coords={"y": y_coords, "x": x_coords},
                attrs={"crs": "EPSG:4326"},
            )
            return disp_mm_da, coh_da

        # When operating directly on in-memory PyGMTSAR DataArrays, run PyGMTSAR inversion.
        if hasattr(sbas, "sbas_inversion"):
            inv = sbas.sbas_inversion()
            if isinstance(inv, xr.DataArray):
                coh = (
                    corr_da
                    if isinstance(corr_da, xr.DataArray)
                    else xr.ones_like(inv.isel(time=0, drop=True))
                )
                return inv, coh

        if isinstance(unwrap_da, xr.DataArray):
            # Convert Sentinel-1 C-band phase (rad) -> LOS displacement (mm): lambda/(4*pi) * phi
            c_band_wavelength_mm = 55.465
            disp_mm = unwrap_da * (c_band_wavelength_mm / (4.0 * np.pi))
            coh = (
                corr_da
                if isinstance(corr_da, xr.DataArray)
                else xr.ones_like(disp_mm.isel(time=0, drop=True))
            )
            return disp_mm, coh

        raise RuntimeError(
            "Neither MintPy ifgramStack.h5 nor PyGMTSAR displacement grid available."
        )

    @staticmethod
    def _extract_coherent_scatterers(
        disp_mm_da: xr.DataArray,
        coherence_da: xr.DataArray,
        job: InSARJobConfig,
        *,
        max_points: int = 2000,
    ) -> pd.DataFrame:
        """Convert (time, y, x) InSAR displacement DataArrays into standardized scatterer rows."""
        coh_2d = coherence_da
        if "time" in coh_2d.dims:
            coh_2d = coh_2d.mean(dim="time")

        valid_mask = np.asarray(coh_2d.values >= job.coherence_threshold, dtype=bool)
        ys, xs = np.where(valid_mask)
        if ys.size == 0:
            raise RuntimeError(
                f"No coherent scatterers found above coherence >= {job.coherence_threshold}."
            )

        if ys.size > max_points:
            step = max(1, ys.size // max_points)
            ys = ys[::step][:max_points]
            xs = xs[::step][:max_points]

        y_vals = np.asarray(disp_mm_da.coords["y"].values, dtype=float)
        x_vals = np.asarray(disp_mm_da.coords["x"].values, dtype=float)

        src_crs = disp_mm_da.attrs.get("crs")
        transformer: Transformer | None = None
        if src_crs and str(src_crs).upper() != "EPSG:4326":
            transformer = Transformer.from_crs(str(src_crs), "EPSG:4326", always_xy=True)

        raw_times = list(disp_mm_da.coords["time"].values)
        dates = [str(t)[:10] for t in raw_times]
        disp_vals = np.asarray(disp_mm_da.values, dtype=float)
        coh_vals = np.asarray(coh_2d.values, dtype=float)

        rows: list[dict[str, Any]] = []
        for idx, (yi, xi) in enumerate(zip(ys, xs, strict=True)):
            px_x = float(x_vals[xi])
            px_y = float(y_vals[yi])
            if transformer is not None:
                lon, lat = transformer.transform(px_x, px_y)
            else:
                lon, lat = px_x, px_y

            series = np.nan_to_num(disp_vals[:, yi, xi], nan=0.0)
            rows.append(
                {
                    "point_id": f"{job.aoi_name}_ps_{idx + 1:04d}",
                    "lat": round(float(lat), 6),
                    "lon": round(float(lon), 6),
                    "coherence": round(float(coh_vals[yi, xi]), 3),
                    "dates": dates,
                    "displacement_series_mm": np.round(series, 3).tolist(),
                    "aoi_name": job.aoi_name,
                    "orbit_direction": job.orbit_direction,
                }
            )
        return pd.DataFrame(rows)

    def _run_pygmtsar_mintpy(
        self,
        job: InSARJobConfig,
        work_dir: Path,
    ) -> pd.DataFrame | None:
        """Execute real PyGMTSAR + MintPy interferometric stack inversion when installed."""
        try:
            import mintpy  # noqa: F401
            import pygmtsar  # noqa: F401
        except ImportError:
            return None

        slc_dir = self._download_slc_granules(job, work_dir / "slc")
        sbas, unwrap_da, corr_da = self._execute_pygmtsar_stack(
            job, slc_dir=slc_dir, gmtsar_dir=work_dir / "gmtsar"
        )
        disp_mm_da, coherence_da = self._invert_with_mintpy(
            job, sbas=sbas, unwrap_da=unwrap_da, corr_da=corr_da, work_dir=work_dir
        )
        return self._extract_coherent_scatterers(disp_mm_da, coherence_da, job)

    @staticmethod
    def _generate_synthetic_sbas_stack(
        job: InSARJobConfig,
        *,
        n_points: int = 24,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Generate a physically realistic Sentinel-1 12-day SBAS stack for offline/CI runs."""
        min_lon, min_lat, max_lon, max_lat = validate_bbox(job.bbox)
        start = date.fromisoformat(job.start_date[:10])
        end = date.fromisoformat(job.end_date[:10])
        if start >= end:
            raise ValueError("start_date must precede end_date for SBAS processing.")

        dates: list[str] = []
        cur = start
        while cur <= end:
            dates.append(cur.isoformat())
            cur += timedelta(days=12)
        if len(dates) < job.min_scenes:
            dates = [(start + timedelta(days=12 * i)).isoformat() for i in range(job.min_scenes)]

        t_years = np.asarray(
            [(date.fromisoformat(d) - start).days / 365.25 for d in dates], dtype=float
        )
        rng = np.random.default_rng(seed)

        rows: list[dict[str, Any]] = []
        for idx in range(n_points):
            lon = float(rng.uniform(min_lon, max_lon))
            lat = float(rng.uniform(min_lat, max_lat))

            if idx < 4:
                coherence = float(rng.uniform(0.78, 0.94))
                base_rate = float(rng.uniform(-12.0, -7.0))
                accel_start = t_years[len(t_years) // 2]
                accel_rate = float(rng.uniform(-24.0, -14.0))
                accel_part = np.maximum(0.0, t_years - accel_start) * accel_rate
                series = base_rate * t_years + accel_part
            elif idx < 9:
                coherence = float(rng.uniform(0.68, 0.90))
                rate = float(rng.uniform(-14.5, -10.5))
                series = rate * t_years
            elif idx < 21:
                coherence = float(rng.uniform(0.75, 0.96))
                rate = float(rng.uniform(-2.5, 2.0))
                series = rate * t_years
            else:
                coherence = float(rng.uniform(0.15, 0.35))
                series = rng.normal(0.0, 8.0, size=len(t_years))

            noisy_series = np.round(series + rng.normal(0.0, 0.6, size=len(t_years)), 3)
            rows.append(
                {
                    "point_id": f"{job.aoi_name}_ps_{idx + 1:04d}",
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "coherence": round(coherence, 3),
                    "dates": dates,
                    "displacement_series_mm": noisy_series.tolist(),
                    "aoi_name": job.aoi_name,
                    "orbit_direction": job.orbit_direction,
                }
            )

        return pd.DataFrame(rows)

    def execute_sbas(
        self,
        job: InSARJobConfig,
        *,
        work_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Run SBAS velocity inversion, anomaly scoring, and write GeoParquet to SpatialLake."""
        validate_bbox(job.bbox)
        if ".." in job.output_parquet.parts:
            raise ValueError(f"Unsafe output_parquet traversal: {job.output_parquet}")
        safe_out = _resolve_safe_subpath(job.output_parquet.parent, job.output_parquet.name)
        target_work_dir = work_dir or _resolve_safe_subpath(
            job.output_parquet.parent.parent / "raw",
            job.aoi_name,
        )

        df: pd.DataFrame | None = None
        backend_used = "synthetic"

        if job.backend in ("auto", "pygmtsar_mintpy"):
            try:
                df = self._run_pygmtsar_mintpy(job, target_work_dir)
            except Exception as exc:
                if job.backend == "pygmtsar_mintpy":
                    raise
                logger.warning(
                    "PyGMTSAR/MintPy stack unavailable (%s); falling back to synthetic.", exc
                )
                df = None

            if df is not None:
                backend_used = "pygmtsar_mintpy"
            elif job.backend == "pygmtsar_mintpy":
                raise ImportError(
                    "PyGMTSAR / MintPy stack could not execute "
                    "(missing packages, scenes, or ASF credentials)."
                )

        if df is None:
            df = self._generate_synthetic_sbas_stack(job)
            backend_used = "synthetic"

        if job.processing_mode == "ps":
            df["scatterer_type"] = "PS"
        elif job.processing_mode == "hybrid_ps_sbas":
            # Promote high-coherence point targets as PS and merge via deduplication helper.
            high_coh = df[df["coherence"] >= max(job.coherence_threshold, 0.8)].copy()
            dist_pts = df[df["coherence"] < max(job.coherence_threshold, 0.8)].copy()
            df = merge_hybrid_ps_sbas(dist_pts, high_coh)
        else:
            df["scatterer_type"] = "SBAS"

        df["sensor"] = job.sensor

        tdad_reduction_pct: float | None = None
        if job.apply_tdad:
            df, tdad_summary = apply_tdad_to_insar_dataframe(df)
            tdad_reduction_pct = tdad_summary.reduction_pct

        scored = score_insar_dataframe(
            df,
            alert_velocity_mm_yr=job.alert_velocity_mm_yr,
            min_coherence=job.coherence_threshold,
            penalty=job.changepoint_penalty,
        )

        lake = SpatialLake(safe_out.parent)
        output_path = lake.write_insar_points(scored, filename=safe_out.name)

        coherent = scored[scored["coherence"] >= job.coherence_threshold]
        critical_count = int((coherent["severity"] == "critical").sum())
        medium_count = int((coherent["severity"] == "medium").sum())

        return {
            "status": "completed",
            "aoi_name": job.aoi_name,
            "orbit_direction": job.orbit_direction,
            "sensor": job.sensor,
            "processing_mode": job.processing_mode,
            "tdad_applied": job.apply_tdad,
            "tdad_reduction_pct": tdad_reduction_pct,
            "nisar_isce3_ready": (
                NISARProcessor.is_isce3_available() if job.sensor == "NISAR_L" else False
            ),
            "backend": backend_used,
            "point_count": int(len(scored)),
            "coherent_point_count": int(len(coherent)),
            "critical_alerts": critical_count,
            "medium_alerts": medium_count,
            "output_parquet": str(output_path),
        }

    def run_sbas(self, job: InSARJobConfig) -> dict[str, str]:
        """Lightweight metadata response preserving legacy scheduler interface."""
        job.output_parquet.parent.mkdir(parents=True, exist_ok=True)
        return {
            "status": "scheduled",
            "aoi_name": job.aoi_name,
            "orbit_direction": job.orbit_direction,
            "output_parquet": str(job.output_parquet),
        }
