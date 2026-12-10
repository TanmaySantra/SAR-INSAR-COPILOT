"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sar_copilot.core.config import Settings, get_settings
from sar_copilot.main import create_app


@pytest.fixture()
def app_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    """Provide isolated temporary data/weights directories for tests."""
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAW_DIR", str(data_dir / "raw"))
    monkeypatch.setenv("GEOPARQUET_DIR", str(data_dir / "geoparquet"))
    monkeypatch.setenv("COG_DIR", str(data_dir / "cogs"))
    monkeypatch.setenv("MODELS_WEIGHTS_DIR", str(tmp_path / "models_weights"))
    monkeypatch.setenv("API_KEY", "")

    get_settings.cache_clear()
    settings = get_settings()
    yield settings
    get_settings.cache_clear()


@pytest.fixture()
def api_client(app_settings: Settings) -> Iterator[TestClient]:
    """Provide a FastAPI TestClient wired with lifespan and isolated settings."""
    application = create_app()
    with TestClient(application) as client:
        yield client
