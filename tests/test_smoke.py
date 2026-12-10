"""Smoke tests for config, anomaly detection, and core interfaces."""

from pathlib import Path

from sar_copilot.config import load_yaml_config
from sar_copilot.insar.anomaly import detect_velocity_changepoints
from sar_copilot.insar.processor import InSARJobConfig, InSARProcessor


def test_default_yaml_loads() -> None:
    cfg = load_yaml_config(Path("configs/default.yaml"))
    assert cfg["stac"]["collections"]["sar_rtc"] == "sentinel-1-rtc"


def test_changepoint_detection_flags_shift() -> None:
    series = [0.1, -0.2, 0.0, -0.1, 0.2, -5.0, -10.5, -16.0, -21.2, -26.8]
    points = detect_velocity_changepoints(series, penalty=2.0)
    assert len(points) >= 1


def test_insar_job_scheduler_returns_metadata(tmp_path: Path) -> None:
    processor = InSARProcessor()
    result = processor.run_sbas(
        InSARJobConfig(
            aoi_name="test_dam",
            bbox=(77.1, 28.5, 77.3, 28.7),
            start_date="2026-01-01",
            end_date="2026-06-01",
            output_parquet=tmp_path / "test_dam.parquet",
        )
    )
    assert result["status"] == "scheduled"
    assert result["aoi_name"] == "test_dam"
