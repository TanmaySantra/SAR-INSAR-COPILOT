# All-Weather SAR + InSAR Copilot (`sar-insar-copilot`) — Technical & Product Documentation

> **Document Purpose:** Comprehensive architectural, scientific, operational, and strategic documentation for the **All-Weather SAR + InSAR Copilot** (`sar-insar-copilot`), covering why it exists, how it works end-to-end, its modular components, technology stack, supporting research literature, enterprise/defense applications, and future development roadmap.

---

## 1. Introduction

**All-Weather SAR + InSAR Copilot (`sar-insar-copilot`, v0.1.0)** is a standalone, cloud-native and air-gapped on-premise deployable Geospatial Artificial Intelligence (GeoAI) platform. It combines three complementary capabilities into a unified system:

1. **All-Weather Multimodal SAR + Optical GeoAI:** Cloud-penetrating change detection (floods, unauthorized construction, infrastructure activity) and SAR-to-Optical visual translation powered by geospatial foundation models (`TerraMind-1.0-base` via `TerraTorch`, plus optional `SAM-Geo` boundary refinement).
2. **InSAR Ground & Structural Deformation Physics:** Sub-centimeter (`mm/year`) surface and infrastructure displacement tracking via Small Baseline Subset (SBAS) interferometry (`PyGMTSAR` + `MintPy`), coupled with automated changepoint and velocity-acceleration anomaly scoring (`ruptures` PELT).
3. **Sovereign Agentic Spatial Copilot:** Natural-language spatial querying, data discovery, and pipeline orchestration powered by a `FastMCP` Model Context Protocol (MCP) server, a `LangGraph` ReAct-style tool-calling agent, and a sub-second `DuckDB Spatial` + `GeoParquet` analytical data lake.

Unlike legacy desktop GIS stacks, `sar-insar-copilot` is greenfield Python 3.11+ software built strictly on open cloud-native geospatial standards: **STAC**, **Cloud-Optimized GeoTIFF (COG)**, **GeoParquet**, **DuckDB Spatial**, **TiTiler**, and **MCP**.

---

## 2. Why This Project Was Made & Why It Is Important

### 2.1 Limitations of Traditional Optical & Desktop GIS Pipelines
Conventional satellite and drone Earth Observation (EO) workflows rely heavily on passive optical (RGB/multispectral) imagery and manual GIS analyst intervention. In operational enterprise and defense environments, this creates three critical bottlenecks:

1. **Weather, Smoke, and Darkness Blindness:** Passive optical sensors cannot penetrate monsoon cloud cover, tropical storms, fog, wildfire smoke, or nighttime darkness—precisely when flood monitoring, landslide tracking, and tactical intelligence are needed most. Active Synthetic Aperture Radar (SAR) operates day and night in all weather conditions.
2. **Inability to Measure Millimeter-Scale Structural Movement:** Standard computer vision on optical imagery detects visible surface changes after damage has occurred, but cannot detect millimeter-to-centimeter pre-failure creep on concrete dams, metro tunnels, mine slopes, or highways. Interferometric SAR (InSAR) phase history inversion resolves displacement rates in `mm/year`.
3. **High Operational Barrier & Data Silos:** Running interferometric stacks, aligning multi-sensor raster cubes, querying million-point time-series, and interpreting radar backscatter requires specialized PhD/GIS expertise. Non-GIS decision-makers need plain-English conversational access grounded in real spatial SQL and physics outputs rather than raw radar products.

### 2.2 Strategic Importance
- **Preventative Infrastructure Safety:** Detecting sudden velocity acceleration (`mm/yr²`) on dams, bridges, railways, and open-pit mines enables early intervention before catastrophic structural failure.
- **Sovereign & Air-Gapped Readiness:** Defense, disaster-management, and critical-infrastructure agencies frequently operate in disconnected or sovereign networks. By supporting local `Ollama` / `vLLM` endpoints (`LLM_BASE_URL`), pre-cached HuggingFace weights (`models_weights/`), and local GeoParquet/COG storage (`data/`), the platform runs without mandatory external cloud LLM dependencies.
- **Cloud-Native Performance:** Streaming STAC metadata/COGs lazily with `pystac-client` / `rioxarray` / `xarray` and querying GeoParquet via DuckDB Spatial avoids multi-gigabyte manual downloads and slow relational database ingestion.

---

## 3. How the Project Works (End-to-End Architecture)

`sar-insar-copilot` enforces a strict layered architecture (`API v1 Routes -> Services -> Pipelines / Copilot / Workers`) so HTTP controllers remain thin and scientific compute stays decoupled from FastAPI.

```mermaid
flowchart LR
    User["Operator / MapLibre + deck.gl UI"] -->|"HTTP REST / Chat"| API["FastAPI v1 (/api/v1)"]
    MCPClient["External MCP Client (stdio)"] -->|"MCP Tools"| MCP["FastMCP Server (mcp_server.py)"]

    API --> Services["Service Layer (STAC, GeoAI, InSAR, Lake, Copilot)"]
    MCP --> CopilotTools["CopilotToolset (tools.py)"]
    CopilotTools --> Services

    Services --> Ingestion["STACIngestor (pystac-client / xarray / rioxarray)"]
    Services --> GeoAI["TerraMindRunner + Postprocess (TerraTorch / SAM-Geo)"]
    Services --> Workers["JobQueueManager (Local ThreadPool / Celery + Redis)"]
    Workers --> InSAR["SBASProcessor + Anomaly (PyGMTSAR / MintPy / ruptures)"]
    Services --> Agent["CopilotOrchestrator (LangGraph + Ollama/vLLM/Cloud LLM)"]
    Agent --> CopilotTools

    GeoAI -->|"Write COGs"| COGs["Cloud-Optimized GeoTIFFs (data/cogs)"]
    GeoAI -->|"Vector Alerts"| Lake["SpatialLake (GeoParquet + DuckDB Spatial)"]
    InSAR -->|"PS Time-Series & Alerts"| Lake
    Services -->|"Spatial SQL & GeoJSON"| Lake

    COGs -->|"Dynamic XYZ Tiles"| TiTiler["TiTiler Tile Server"]
    TiTiler --> User
```

### 3.1 Core Operational Workflows

1. **STAC Discovery & Co-Registered Cube Ingestion:**
   - `STACIngestor` queries open STAC catalogs (default `https://planetarycomputer.microsoft.com/api/stac/v1` via `configs/default.yaml`) for `sentinel-1-rtc`, `sentinel-2-l2a`, and `cop-dem-glo-30`.
   - `load_aligned_cube()` streams bounding-box subsets, normalizes them into the local UTM coordinate reference system (`estimate_utm_crs()`), aligns Sentinel-1 backscatter (both linear and dB layers), Sentinel-2 bands, and DEM elevation onto a common spatial grid (`xarray.Dataset`), and optionally exports GeoTIFFs.

2. **All-Weather Multimodal GeoAI Inference:**
   - Two co-registered SAR dates (or a single SAR image for `sar_to_optical`) are sent to `POST /api/v1/geoai/change-detection` or `POST /api/v1/geoai/sar-to-optical`.
   - `TerraMindRunner` executes tiled inference with raised-cosine Hann window blending across `chip_size: 224` tiles using `TerraMind-1.0-base` (`terratorch_terramind_v1_base` / `terratorch_terramind_v1_base_generate`) when `TerraTorch` weights are available, or a deterministic DEM-slope-aware `sar_physics` engine when running in lightweight/CPU-only environments.
   - Outputs are written as validated COGs (`write_cog()`, `validate_cog()`) under `data/cogs/`, served via `TiTiler` tile URLs (`build_titiler_urls()`), and vectorized (`vectorize_change_mask()`) into WGS84 GeoJSON and GeoParquet vector alerts.

3. **Asynchronous InSAR SBAS & Velocity Anomaly Detection:**
   - Submitting `POST /api/v1/insar/jobs` immediately returns `202 Accepted` with a `job_id` managed by `JobQueueManager` (either local `ThreadPoolExecutor` or distributed `Celery + Redis` depending on `JOB_BACKEND`), persisted in `PersistentJobStore`.
   - `SBASProcessor` searches Sentinel-1 SLC granules via `asf_search`, downloads products, runs interferometric processing (`pygmtsar.Stack`/`S1`), performs Small Baseline time-series phase inversion (`mintpy.cli.smallbaselineApp` / `sbas_inversion` / C-band phase-to-mm fallback), and extracts coherent scatterers above `coherence_threshold` (`0.45`). Offline/CI modes automatically fall back to deterministic synthetic SBAS stacks.
   - `anomaly.py` runs `ruptures` PELT changepoint detection and computes linear vs. recent-window velocity deltas plus quadratic acceleration (`mm/yr²`), classifying points into `low`, `medium`, and `critical` risk tiers and storing them in `SpatialLake`.

4. **Conversational Spatial Copilot (MCP + LangGraph):**
   - Operators chat via `POST /api/v1/copilot/chat` or connect external MCP-compatible IDEs/agents to `python -m sar_copilot.copilot.mcp_server`.
   - `CopilotOrchestrator` runs a `LangGraph` `StateGraph` + `ToolNode` loop bound to `CopilotToolset` (`search_sar_scenes`, `query_subsidence_alerts`, `intersect_alerts_with_assets`, `run_sar_change_detection`, `schedule_insar_stack`, `get_insar_job_status`).
   - Guided by `COPILOT_SYSTEM_PROMPT` (enforcing WGS84/UTM CRS reporting, coherence thresholds, and `mm/yr` units without fabricating coordinates), the agent queries DuckDB Spatial or triggers pipelines and returns structured `reply`, `map_layers` (GeoJSON/TiTiler URLs), and `tool_trace` to the UI.

---

## 4. Main Components & Detailed Module Explanation

### 4.1 Core Infrastructure (`src/sar_copilot/core/`)
- **`config.py` (`Settings`, `load_yaml_config()`, `get_settings()`):** Combines `pydantic-settings` environment variable loading (`.env`) with structured defaults from `configs/default.yaml` (STAC endpoints, InSAR thresholds, GeoAI model IDs, storage paths, Celery/Redis URLs, LLM endpoints).
- **`lifespan.py` (`lifespan()`):** Initializes required runtime directories (`data/raw`, `data/geoparquet`, `data/cogs`, `models_weights`), configures structured logging (`logging.py`), and attaches singleton `GeoAIService`, `InSARService`, and `CopilotService` instances to `app.state`.
- **`security.py` (`verify_api_key`):** Optional API authentication accepting either `X-API-Key` or `Authorization: Bearer` headers.
- **`exceptions.py` (`register_exception_handlers()`):** Maps domain errors (`SarCopilotError`, `ResourceNotFoundError`, `ValidationDomainError`, `ExternalServiceError`, `UnauthorizedError`) to clean JSON HTTP responses.

### 4.2 REST API Layer (`src/sar_copilot/api/v1/` & `src/sar_copilot/schemas/`)
All endpoints are mounted under `/api/v1` via `router.py` with strict Pydantic v2 request/response contracts:
- **`GET /api/v1/health` & `GET /api/v1/ready`** (`routes/health.py`): Liveness and readiness probes.
- **`POST /api/v1/stac/search`** (`routes/stac.py`): Searches STAC collections by bounding box, date range, and cloud-cover filters.
- **`POST /api/v1/lake/query-subsidence` & `GET /api/v1/lake/export-geojson`** (`routes/lake.py`): Executes sub-second DuckDB Spatial filtering on `velocity_mm_yr`, `coherence`, `severity`, bounding boxes, and asset intersections, exporting RFC 7946 GeoJSON.
- **`POST /api/v1/geoai/change-detection` & `POST /api/v1/geoai/sar-to-optical`** (`routes/geoai.py`): Runs multimodal GeoAI inference and returns COG file paths, TiTiler XYZ/TileJSON URLs, and vectorized GeoJSON features.
- **`POST /api/v1/insar/jobs`, `GET /api/v1/insar/jobs/{job_id}`, `GET /api/v1/insar/jobs/{job_id}/alerts`** (`routes/insar.py`): Schedules asynchronous SBAS jobs (`202 Accepted`), tracks job status, and retrieves detected deformation alerts.
- **`POST /api/v1/copilot/chat`** (`routes/copilot.py`): Executes natural-language agentic workflows and returns structured map overlays alongside answers.

### 4.3 Service & Pipeline Layers (`src/sar_copilot/services/` & `src/sar_copilot/pipelines/`)
- **Service Layer (`stac_service.py`, `geoai_service.py`, `insar_service.py`, `lake_service.py`, `copilot_service.py`):** Coordinates business logic, lifecycle management, and dependency injection cleanly separated from HTTP routes (`services/__init__.py` uses lazy `__getattr__` exports to keep standalone MCP execution free of circular imports).
- **`pipelines/ingestion/stac_client.py` (`STACIngestor`):** Uses `pystac-client` with `odc-stac` and `rioxarray` fallbacks to build aligned multi-sensor `xarray` datacubes without full archive downloads.
- **`pipelines/geoai/terramind_runner.py` & `postprocess.py` (`TerraMindRunner`, `vectorize_change_mask()`):** Runs `TerraMind-1.0-base` or `sar_physics` change detection and SAR-to-Optical synthesis, vectorizes masks with `rasterio.features.shapes`, computes projected areas (`area_m2`) and confidence filters, and supports optional `SAM-Geo` refinement.
- **`pipelines/insar/sbas_processor.py` & `anomaly.py` (`SBASProcessor`, `detect_velocity_changepoints()`, `analyze_deformation_series()`, `score_insar_dataframe()`):** Wraps `asf_search`, `PyGMTSAR`, `MintPy`, and `ruptures` PELT changepoint analysis.
- **`pipelines/lake/duckdb_store.py` (`SpatialLake`):** Writes and queries InSAR scatterer time-series and infrastructure asset polygons (dams, bridges, roads, parcels) in GeoParquet using DuckDB Spatial `ST_Intersects` / `ST_DWithin` SQL queries (with Shapely fallback).

### 4.4 Agentic Copilot, Workers, Utilities & Frontend
- **Copilot (`src/sar_copilot/copilot/`):** `mcp_server.py` (`build_mcp_server()`), `tools.py` (`CopilotToolset.as_langchain_tools()`), `prompts.py` (`COPILOT_SYSTEM_PROMPT`), and `agent.py` (`CopilotOrchestrator` supporting cloud OpenAI-compatible APIs, local `Ollama`/`vLLM`, and a deterministic tool-routing fallback when no LLM server is configured).
- **Workers (`src/sar_copilot/workers/`):** `celery_app.py` (`create_celery_app()`), `queue.py` (`PersistentJobStore`, `JobQueueManager`), `tasks.py` (`run_sbas_job_task`, `execute_sbas_celery`, `execute_geoai_celery`), and `runner.py`.
- **Utilities (`src/sar_copilot/utils/`):** `cog.py` (`write_cog()`, `validate_cog()`, `build_titiler_urls()`) and `geo.py` (`validate_bbox()`, `estimate_utm_crs()`, `normalize_crs()`, `rows_to_geojson_feature_collection()`, `geodataframe_to_feature_collection()`).
- **Frontend (`frontend/index.html`, `frontend/app.js`):** Interactive `MapLibre GL JS` (`4.7.1`) + `deck.gl` (`9.0.32`) web console served directly at `GET /` with InSAR velocity `ScatterplotLayer` / `GeoJsonLayer` rendering, dynamic TiTiler COG overlays, interactive AOI bounding-box selection, and a live Copilot chat drawer.
- **Operational Scripts (`scripts/`):** `seed_demo_lake.py` (seeds realistic GeoParquet InSAR scatterers + infrastructure polygons), `download_weights.py` (pre-caches model weights for offline environments), and `benchmark_terramind.py` (profiles `TerraMindRunner` throughput across chip sizes and backends).

---

## 5. Technologies Used as of Now

| Layer | Technologies & Libraries (Verified in `pyproject.toml`, `configs/`, `docker-compose.yml`, & `frontend/`) |
|---|---|
| **Language & API** | Python 3.11+, `FastAPI`, `Uvicorn`, `Pydantic v2`, `pydantic-settings`, `PyYAML` |
| **STAC & Raster/Vector Compute** | `pystac-client`, `odc-stac` (optional), `rioxarray`, `xarray`, `rasterio`, `rio-cogeo`, `geopandas`, `shapely`, `numpy`, `pandas` |
| **GeoAI Foundation Models** | `PyTorch`, `TerraTorch` (`ibm-esa-geospatial/TerraMind-1.0-base`), `diffusers`, `segment-geospatial` (`SAM-Geo`) |
| **InSAR Physics & Time-Series** | `PyGMTSAR`, `MintPy`, `asf-search`, `ruptures` (PELT changepoint detection) |
| **Cloud-Native Spatial Lake & Tiling** | `DuckDB` (`spatial` extension), `GeoParquet`, `TiTiler` (COG dynamic tile server) |
| **Agentic AI & Protocol** | `mcp` (`FastMCP`), `LangGraph`, `langchain-core`, `langchain-openai`, `Ollama` / `vLLM` (air-gapped OpenAI-compatible runtime) |
| **Distributed Task Queue** | `Celery`, `Redis` (with local `ThreadPoolExecutor` fallback) |
| **Frontend Visualization** | `MapLibre GL JS` (`4.7.1`), `deck.gl` (`9.0.32`) |
| **Containers, Testing & Lint** | `Docker`, `Dockerfile`, `Dockerfile.gpu` (CUDA 12.4 runtime base), `docker-compose`, `pytest`, `httpx`, `ruff` |

### 5.1 Observed Verification & Performance Baselines
- **Automated Test & Lint Suite:** Verified at `46 passed, 1 warning in 22.45s` via `pytest -v` and `All checks passed!` via `ruff check src tests scripts`, alongside clean standalone MCP server execution (`python -m sar_copilot.copilot.mcp_server`, exit `0`).
- **`benchmark_terramind.py` Local CPU Baseline (`sar_physics` backend):**
  - `224×224`: `flood_change` `83.6 ms`, `construction_change` `98.06 ms`, `sar_to_optical` `46.34 ms`
  - `512×512`: `flood_change` `344.0 ms`, `construction_change` `442.0 ms`, `sar_to_optical` `136.18 ms`
  - `1024×1024`: `flood_change` `1349.18 ms`, `construction_change` `1813.57 ms`, `sar_to_optical` `419.39 ms`
- **`benchmark_terramind.py` Docker CPU Baseline (`terratorch` + `TerraMind-1.0-base` inside `sar-insar-copilot-gpu-benchmark:latest`, `COG=True`):**
  - `224×224`: `flood_change` `303.89 ms` (`0.165 MPix/s`), `construction_change` `286.27 ms` (`0.175 MPix/s`), `sar_to_optical` `13593.71 ms` (`0.004 MPix/s`)
  - `512×512`: `flood_change` `2290.53 ms` (`0.114 MPix/s`), `construction_change` `2288.99 ms` (`0.115 MPix/s`)

---

## 6. Research Papers & Scientific Literature Referenced

The algorithms, foundation models, and statistical methods implemented across `sar-insar-copilot` are grounded in the following peer-reviewed papers and technical publications:

1. **Multimodal Earth Observation Foundation Model (`pipelines/geoai/terramind_runner.py`):**
   - **Jakubik, J., Yang, F., Blumenstiel, B., Scheurer, E., Sedona, R., Maurogiovanni, S., Bosmans, J., Dionelis, N., Marsocci, V., Kopp, N., Ramachandran, R., Fraccaro, P., Brunschwiler, T., Cavallaro, G., Bernabe-Moreno, J., & Longépé, N. (2025).** *TerraMind: Large-Scale Generative Multimodality for Earth Observation.* arXiv:2504.11171 (IBM Research – Europe, ESA Φ-lab, Forschungszentrum Jülich, ETH Zurich, NASA IMPACT).
   - *Role in Project:* Provides dual-scale tokenized multimodal any-to-any Earth Observation pretraining enabling cross-modal SAR-to-Optical generation (`S1GRD -> S2L2A`) and multimodal SAR + DEM feature extraction for all-weather change analysis.

2. **Small Baseline Subset (SBAS) Differential InSAR (`pipelines/insar/sbas_processor.py`):**
   - **Berardino, P., Fornaro, G., Lanari, R., & Sansosti, E. (2002).** *A new algorithm for surface deformation monitoring based on small baseline differential SAR interferograms.* IEEE Transactions on Geoscience and Remote Sensing, 40(11), 2375–2383.
   - *Role in Project:* Forms the mathematical core of multi-look small-baseline interferogram selection and Singular Value Decomposition (SVD) / linear time-series phase inversion to recover surface displacement velocities (`mm/year`) while minimizing geometric and temporal decorrelation.

3. **InSAR Time-Series Inversion & Error Correction (`pipelines/insar/sbas_processor.py`):**
   - **Yunjun, Z., Fattahi, H., & Amelung, F. (2019).** *Small baseline InSAR time series analysis: Unwrapping error correction and noise reduction.* Computers & Geosciences, 133, 104331.
   - *Role in Project:* Basis of `MintPy` (`smallbaselineApp` / `sbas_inversion`) phase closure unwrapping checks, coherence masking, and deformation time-series estimation.

4. **Open-Source SAR Interferometry Processing (`pipelines/insar/sbas_processor.py`):**
   - **Sandwell, D., Mellors, R., Tong, X., Wei, M., & Wessel, P. (2011).** *GMTSAR: An Open Source Software System for Mapping Surface Deformation Using Synthetic Aperture Radar (SAR) Data.* Scripps Institution of Oceanography / AGU.
   - *Role in Project:* `PyGMTSAR` modernizes the GMTSAR processing chain into pure Python backed by `xarray`/`dask`/`joblib` for Sentinel-1 SLC orbit alignment, interferogram generation, and Goldstein/Snaphu unwrapping.

5. **Linear-Cost Changepoint Detection (`pipelines/insar/anomaly.py`):**
   - **Killick, R., Fearnhead, P., & Eckley, I. A. (2012).** *Optimal detection of changepoints with a linear computational cost.* Journal of the American Statistical Association (JASA), 107(500), 1590–1598.
   - *Role in Project:* Introduces the Pruned Exact Linear Time (PELT) algorithm implemented in `ruptures`, used by `detect_velocity_changepoints()` to pinpoint the exact acquisition index where a scatterer shifts from steady background creep to hazardous acceleration.

6. **Geospatial Foundation Segmentation & Mask Refinement (`pipelines/geoai/postprocess.py`):**
   - **Wu, Q., & Osco, L. P. (2023).** *samgeo: A Python package for segmenting geospatial data with the Segment Anything Model (SAM).* Journal of Open Source Software, 8(89), 5663.
   - *Role in Project:* Powers optional boundary refinement in `segment-geospatial` (`SAM-Geo`) when converting coarse radar change masks into crisp infrastructure/flood vector polygons.

7. **Tool-Calling Agentic Reasoning Loop (`copilot/agent.py`):**
   - **Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023).** *ReAct: Synergizing Reasoning and Acting in Language Models.* International Conference on Learning Representations (ICLR 2023).
   - *Role in Project:* Underpins the `LangGraph` `StateGraph` + `ToolNode` cycle where the LLM alternates between spatial reasoning and structured DuckDB/STAC/InSAR tool execution before synthesizing grounded answers.

---

## 7. Usefulness, Use Cases & Real-World Applications

By unifying SAR physics, multimodal AI, and conversational Spatial SQL in one deployable system, `sar-insar-copilot` directly serves high-value commercial, government, and defense workflows:

### 7.1 Critical Civil Infrastructure & Dam Monitoring
- **Application:** Continuous `mm/year` monitoring of embankment dams, hydroelectric spillways, bridges, highways, and metro rail corridors.
- **How It Works Here:** `SpatialLake` performs sub-second DuckDB Spatial `ST_Intersects` / `ST_DWithin` joins between SBAS scatterers and asset footprint polygons, while `anomaly.py` detects acceleration changepoints weeks before visible cracks appear.

### 7.2 Monsoon Flood Extent & Rapid Disaster Response
- **Application:** Near-real-time flood mapping beneath dense tropical monsoon clouds and at night for NDRF/SDMA emergency response and agricultural/property insurers.
- **How It Works Here:** `TerraMindRunner` (`flood_change`) compares pre- and post-event Sentinel-1 backscatter with Copernicus 30m DEM slope constraints to reject radar shadow false positives, exporting TiTiler-streamed COG overlays and GeoParquet inundation polygons.

### 7.3 Open-Pit Mining, Tailings Ponds & Landslide Early Warning
- **Application:** Slope stability monitoring on active quarry benches, tailings dams, and Himalayan highway corridors.
- **How It Works Here:** Asynchronous `SBASProcessor` jobs process multi-month Sentinel-1 stacks and flag `critical` acceleration scatterers along unstable slopes.

### 7.4 Unauthorized Construction & Urban Land-Use Enforcement
- **Application:** Detecting new concrete structures, encroachments, or quarry expansion inside protected/eco-sensitive zones even during winter smog or cloud cover.
- **How It Works Here:** `TerraMindRunner` (`construction_change`) detects elevated SAR backscatter/coherence changes and vectorizes footprints with area filtering in `postprocess.py`.

### 7.5 Air-Gapped Defense & Tactical Situational Awareness
- **Application:** Sovereign border monitoring, airfield/port activity surveillance, and SAR-to-Optical translation (`sar_to_optical`) so tactical operators without radar training can visually interpret SAR imagery.
- **How It Works Here:** Runs inside Docker with pre-cached HuggingFace weights (`scripts/download_weights.py`) and local `Ollama`/`vLLM` models via `LLM_BASE_URL`, ensuring zero external telemetry leaves the perimeter.

### 7.6 Executive & Non-GIS Self-Service Analytics
- **Application:** Enabling civil engineers, risk officers, and command staff to ask *"Show critical subsidence alerts intersecting Dam A"* without writing SQL or operating desktop GIS tools.

---

## 8. Future Development Roadmap

While the current platform (`v0.1.0`) is architecturally complete and verified across 46 automated unit/integration tests and Dockerized `TerraMind` CPU benchmarks, advancing to full multi-tenant enterprise/defense **Production v1.0** involves the following roadmap:

### 8.1 Near-Term Production Hardening (v0.2 – v0.5)
1. **Live Sentinel-1 SLC End-to-End Validation:** Build a dedicated InSAR worker Docker image pre-installing `[insar]` (`PyGMTSAR`, `MintPy`, `asf-search`) and validate full Sentinel-1 SLC download, interferogram unwrapping, and `MintPy` velocity inversion against real ASF Earthdata scenes.
2. **Host CUDA & GPU Acceleration:** Resolve host WSL2 NVIDIA Container Toolkit driver hook integration so `Dockerfile.gpu` runs `TerraMind-1.0-base` `sar_to_optical` generative diffusion and tiled inference on NVIDIA GPUs rather than CPU fallback.
3. **Fine-Tuned GeoAI Heads & Quantitative Evaluation:** Replace zero-shot encoder token-distance scoring with fine-tuned `TerraTorch` semantic segmentation heads trained on Sen1Floods11 and urban SAR building-change datasets, accompanied by automated Precision/Recall/IoU benchmark suites.
4. **Cloud Object Storage & Transactional Job State:** Migrate local `data/cogs` and `data/geoparquet` storage adapters to **S3 / MinIO** and replace file-based `PersistentJobStore` with **PostgreSQL + Redis** to support multi-replica API and worker autoscaling.

### 8.2 Enterprise Security, Air-Gapped Polish & DevOps (v0.6 – v1.0)
5. **100% Air-Gapped Frontend & Image Pinning:** Vendor `maplibre-gl` and `deck.gl` JS/CSS assets locally into `frontend/`, serve offline PMTiles/MBTiles basemaps, and pin the `titiler` container tag in `docker-compose.yml` (replacing `:latest`).
6. **Multi-Tenant Security & Observability:** Add JWT/OAuth2 + Role-Based Access Control (RBAC), per-tenant AOI rate limiting, restricted CORS origins, OpenTelemetry tracing, and Prometheus `/metrics` dashboards.
7. **CI/CD Pipelines:** Add automated GitHub Actions workflows running `ruff`, `pytest`, multi-container `docker compose` smoke tests, and container vulnerability scanning on every pull request.

### 8.3 Next-Generation Scientific Capabilities (v1.x+)
- **NASA-ISRO NISAR (L-Band + S-Band) Support via `ISCE3`:** Add L-band vegetation-penetrating InSAR workflows ideal for densely forested landslide zones and tropical agriculture.
- **Persistent Scatterer (PS-InSAR) Full-Resolution Mode:** Complement distributed SBAS inversion with single-pixel PS tracking for steel bridges, high-rise buildings, and railway tracks.
- **Automated Multi-Hazard Risk Briefings:** Scheduled Celery cron jobs that ingest newly acquired Sentinel-1 passes, update `SpatialLake`, and push automated PDF/GeoJSON early-warning briefings via webhook or MCP notifications.
