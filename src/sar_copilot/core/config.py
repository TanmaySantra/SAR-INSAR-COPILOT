"""Runtime configuration loaded from environment variables and YAML defaults."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def load_yaml_config(path: Path = Path("configs/default.yaml")) -> dict[str, Any]:
    """Load default YAML configuration."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


class Settings(BaseSettings):
    """Application settings for All-Weather SAR + InSAR Copilot."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "All-Weather SAR + InSAR Copilot"
    app_env: str = "development"
    log_level: str = "INFO"
    log_json: bool = False
    api_prefix: str = "/api/v1"
    api_key: str = ""
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    enforce_rbac: bool = False
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    config_path: Path = Path("configs/default.yaml")
    data_dir: Path = Path("./data")
    raw_dir: Path = Path("./data/raw")
    geoparquet_dir: Path = Path("./data/geoparquet")
    cog_dir: Path = Path("./data/cogs")
    models_weights_dir: Path = Path("./models_weights")
    storage_backend: Literal["local", "s3"] = "local"
    s3_bucket: str = ""
    s3_endpoint_url: str = ""
    s3_region: str = "us-east-1"
    postgres_dsn: str = ""
    state_backend: Literal["auto", "json", "sql"] = "auto"
    basemap_mode: Literal["auto", "offline", "online"] = "auto"
    basemap_style_url: str = ""

    stac_api_url: str = "https://planetarycomputer.microsoft.com/api/stac/v1"
    stac_sar_collection: str = "sentinel-1-rtc"
    stac_optical_collection: str = "sentinel-2-l2a"
    stac_dem_collection: str = "cop-dem-glo-30"
    titiler_url: str = "http://localhost:8080"

    insar_coherence_threshold: float = 0.45
    insar_subsidence_alert_mm_per_year: float = -10.0
    insar_min_scenes: int = 6
    insar_changepoint_penalty: float = 3.0
    asf_username: str = ""
    asf_password: str = ""

    job_backend: Literal["local", "celery"] = "local"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    geoai_model_id: str = "ibm-esa-geospatial/TerraMind-1.0-base"
    geoai_chip_size: int = 224
    geoai_device: str = "auto"

    llm_provider: str = "ollama"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5:14b"
    llm_api_key: str = ""

    def ensure_dirs(self) -> None:
        """Create local runtime storage directories if missing."""
        for directory in (
            self.data_dir,
            self.raw_dir,
            self.geoparquet_dir,
            self.cog_dir,
            self.models_weights_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def _apply_yaml_defaults(settings: Settings) -> Settings:
    """Backfill unset defaults from configs/default.yaml without overriding env vars."""
    cfg = load_yaml_config(settings.config_path)
    if not cfg:
        return settings

    app_cfg = cfg.get("app", {})
    stac_cfg = cfg.get("stac", {})
    collections = stac_cfg.get("collections", {})
    insar_cfg = cfg.get("insar", {})
    geoai_cfg = cfg.get("geoai", {})

    fields_set = settings.model_fields_set
    updates: dict[str, Any] = {}

    if "app_name" not in fields_set and "name" in app_cfg:
        updates["app_name"] = app_cfg["name"]
    if "stac_api_url" not in fields_set and "url" in stac_cfg:
        updates["stac_api_url"] = stac_cfg["url"]
    if "stac_sar_collection" not in fields_set and "sar_rtc" in collections:
        updates["stac_sar_collection"] = collections["sar_rtc"]
    if "stac_optical_collection" not in fields_set and "optical" in collections:
        updates["stac_optical_collection"] = collections["optical"]
    if "stac_dem_collection" not in fields_set and "dem" in collections:
        updates["stac_dem_collection"] = collections["dem"]
    if "insar_coherence_threshold" not in fields_set and "coherence_threshold" in insar_cfg:
        updates["insar_coherence_threshold"] = float(insar_cfg["coherence_threshold"])
    if (
        "insar_subsidence_alert_mm_per_year" not in fields_set
        and "subsidence_alert_mm_per_year" in insar_cfg
    ):
        updates["insar_subsidence_alert_mm_per_year"] = float(
            insar_cfg["subsidence_alert_mm_per_year"]
        )
    if "insar_min_scenes" not in fields_set and "min_scenes" in insar_cfg:
        updates["insar_min_scenes"] = int(insar_cfg["min_scenes"])
    if "insar_changepoint_penalty" not in fields_set and "changepoint_penalty" in insar_cfg:
        updates["insar_changepoint_penalty"] = float(insar_cfg["changepoint_penalty"])
    if "geoai_model_id" not in fields_set and "foundation_model" in geoai_cfg:
        updates["geoai_model_id"] = geoai_cfg["foundation_model"]
    if "geoai_chip_size" not in fields_set and "chip_size" in geoai_cfg:
        updates["geoai_chip_size"] = int(geoai_cfg["chip_size"])
    if "geoai_device" not in fields_set and "device" in geoai_cfg:
        updates["geoai_device"] = str(geoai_cfg["device"])

    if settings.app_env.lower() == "production" and "cors_origins" not in fields_set:
        updates["cors_origins"] = ["https://localhost", "http://localhost:8000"]

    return settings.model_copy(update=updates) if updates else settings


@lru_cache
def get_settings() -> Settings:
    """Return cached runtime settings merged with YAML defaults."""
    settings = _apply_yaml_defaults(Settings())
    settings.ensure_dirs()
    return settings
