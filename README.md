# All-Weather SAR + InSAR Copilot (`sar-insar-copilot`)

Standalone, cloud-native, and 100% air-gapped deployable **GeoAI & Deformation Physics Command Center** built on open geospatial standards (**STAC, Cloud-Optimized GeoTIFF, GeoParquet, DuckDB Spatial, TiTiler, MapLibre GL JS + deck.gl, MCP, and LangGraph**).

---

## Key Capabilities

1. **All-Weather Multimodal SAR + Optical GeoAI (`TerraMindRunner` + `SiameseSARChangeHead`)**
   - Cloud-penetrating **flood change**, **construction change**, **Coherent Change Detection (CCD)**, and **SAR-to-Optical RGB translation** powered by `TerraTorch` / `ibm-esa-geospatial/TerraMind-1.0-base`, with raised-cosine tiled blending and DEM-slope-aware SAR physics baseline.
   - Emits validated **Cloud-Optimized GeoTIFFs (COGs)** streamed via **TiTiler** alongside vectorized GeoParquet & GeoJSON alerts.
2. **Millimeter-Scale InSAR Physics & Structural Engineering Suite**
   - Sentinel-1 & NISAR SBAS / PS-InSAR / Hybrid inversion (`PyGMTSAR` + `MintPy` hooks + Berardino 2002 SVD stack solver + synthetic physics mode), `ruptures` **PELT changepoint detection** (configurable `INSAR_CHANGEPOINT_PENALTY`), **TDAD** topographic delay correction, **Thermal vs. Structural** displacement separation, **GNSS orbital ramp** calibration, **Ascending/Descending 2D LOS** decomposition, **Layover/Shadow visibility planning**, and **Hybrid PEW + AEW** inverse-velocity failure window forecasting.
3. **Multi-Replica Cloud-Native Spatial Data Lake (`DuckDB Spatial` + `PostgreSQL` + `GeoParquet`)**
   - Parameterized DuckDB Spatial queries (`ST_Intersects`, `ST_DWithin`), cross-section transect profiling, custom asset boundary ingestion (GeoJSON, Shapefile ZIP, GeoPackage, KML), and multi-format CAD/GIS exports (**GeoJSON, AutoCAD DXF, GeoPackage `.gpkg`, Zipped Shapefile, CSV**).
   - Shared transactional persistence (`SQLStateStore` backing jobs, watchlists, usage metering, audit logs, and Copilot sessions) over PostgreSQL / SQLite + Redis/Celery async workers.
4. **Sovereign Agentic Spatial Copilot (`MCP` + `LangGraph`)**
   - Exposes **8 structured MCP tools** (`FastMCP`) to an OpenAI-compatible `LangGraph` ReAct agent (cloud API or air-gapped local `Ollama` / `vLLM`), with Server-Sent Events (SSE) streaming, session memory, and a deterministic spatial fallback.
   - Executive **PDF & Markdown Risk Briefing** generator and recurring **AOI Watchlists**.
5. **Stitch-Designed Vue 3 Command Center (2D + Full 3D DEM Relief & Velocity Columns)**
   - Built with **Vue 3 + MapLibre GL JS + deck.gl** (`frontend/`): dark obsidian-slate Command Center UI with **Air-Gapped** raster/graticule basemap + pure-Python Terrarium DEM tiles (`/terrain/{z}/{x}/{y}.png`) or **CARTO Dark** online mode.
   - Toggleable **`3D Relief`** mode combining MapLibre 3D DEM terrain + hillshade with deck.gl **3D Velocity Columns (`ColumnLayer`)** and extruded 3D infrastructure assets, plus epoch timelapse playback, point time-series/forecast charts, spatial transect profiles, and an expandable **Analyst Workstation** drawer.

---

## Architecture

```text
+---------------------------------------------------------------------------------+
|    Vue 3 Stitch Command Center (MapLibre GL JS 3D DEM + deck.gl ColumnLayer)    |
+----------------------------------------+----------------------------------------+
                                         | HTTPS (Nginx TLS / SSE) + XYZ Tiles
          +------------------------------+------------------------------+
          v                                                             v
+----------------------------------+                          +-------------------+
|  FastAPI (/api/v1)               |                          |  TiTiler (2.4.0)  |
|  Auth / RBAC / Prometheus Metrics|                          |  COG Tile Server  |
+----------------+-----------------+                          +---------+---------+
                 |                                                      ^
   +-------------+-------------+---------------------+                  |
   v             v             v                     v                  |
+----------+ +------------+ +------------+ +-------------------+        |
|STAC Client| |TerraMind   | |SBAS/PS/TDAD| |Copilot (MCP +     |        |
|odc-stac  | |Siamese Head| |PyGMTSAR +  | |LangGraph + Ollama)|        |
+----------+ +-----+------+ |MintPy/SVD  | +-------------------+        |
                   |        +------+-----+                              |
                   v               v                                    |
         +----------------------------------------+                     |
         | SpatialLake (DuckDB Spatial +          |---------------------+
         | GeoParquet + S3/MinIO/Local COGs)      |
         +----------------------------------------+
                   ^
         +---------+------------------------------+
         | Celery Workers + Redis + PostgreSQL 16 |
         +----------------------------------------+
```

---

## Project Structure

```text
sar-insar-copilot/
├── configs/default.yaml                  # STAC URLs, InSAR thresholds, GeoAI model settings
├── deploy/nginx.conf                     # Nginx TLS reverse proxy (unbuffered SSE + TiTiler proxy)
├── docs/PROJECT_DOCUMENTATION.md         # Scientific methodology & enterprise architecture guide
├── scripts/
│   ├── seed_demo_lake.py                 # Seeds demo_insar.parquet & demo_assets.parquet
│   ├── download_weights.py               # Pre-caches HuggingFace GFM weights for offline use
│   ├── eval_geoai_head.py                # Quantitative IoU / Precision / Recall / F1 evaluator
│   ├── benchmark_terramind.py            # CPU/CUDA TerraMind latency & VRAM benchmark
│   └── gen_dev_certs.py                  # Generates dev self-signed TLS certs in deploy/certs/
├── src/sar_copilot/
│   ├── main.py                           # FastAPI entrypoint, SPA serving, /favicon.ico, metrics
│   ├── core/                             # config, lifespan, state_db, security/JWT, cache, metrics
│   ├── api/                              # deps.py + /api/v1/routes/{health,basemap,stac,lake,
│   │                                     # geoai,insar,copilot,watchlists,reports,admin,metrics}
│   ├── schemas/                          # Strict Pydantic v2 contracts
│   ├── services/                         # Singleton orchestration layer
│   ├── pipelines/
│   │   ├── ingestion/stac_client.py      # pystac-client + odc-stac / rioxarray aligned loader
│   │   ├── geoai/                        # terramind_runner.py, siamese_head.py, coherence.py, postprocess.py
│   │   ├── insar/                        # sbas_processor.py, anomaly.py, tdad.py, thermal.py,
│   │   │                                 # calibration.py, decomposition.py, visibility.py, forecasting.py
│   │   └── lake/                         # duckdb_store.py (static parameterized SQL) + exports.py
│   ├── copilot/                          # mcp_server.py (8 tools), tools.py, prompts.py, agent.py
│   ├── workers/                          # queue.py, celery_app.py, tasks.py, runner.py, watchlists.py
│   └── utils/                            # cog.py + geo.py
├── frontend/                             # Vue 3 + Vite Stitch Command Center (Air-Gapped + 3D UI)
├── tests/                                # 88 unit & integration tests (all passing)
├── Dockerfile                            # Multi-stage Node 22 + Python 3.11 API & Celery image
├── Dockerfile.gpu                        # CUDA 12.4 PyTorch + TerraTorch GPU image
├── Dockerfile.insar                      # Dedicated PyGMTSAR / MintPy / SNAPHU worker image
└── docker-compose.yml                    # postgres, redis, titiler, api, worker, nginx, insar, gpu, ollama, minio
```

---

## Quickstart (Local Development)

### 1. Python Backend Environment
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

pip install -e ".[dev,agent,worker]"
cp .env.example .env
```

Optional dependency groups in `pyproject.toml`:
* `.[insar]` — `pygmtsar`, `mintpy`, `asf-search`, `odc-stac`
* `.[geoai]` — `torch`, `terratorch`, `segment-geospatial`
* `.[agent]` — `langgraph`, `langchain-core`, `langchain-openai`
* `.[worker]` — `celery`, `redis`
* `.[dev]` — `pytest`, `httpx`, `ruff`

### 2. Frontend Build (Vue 3 Bundle)
```bash
cd frontend
npm install
npm run build
cd ..
```

### 3. Seed Demo Data & Launch
```bash
python scripts/seed_demo_lake.py
uvicorn sar_copilot.main:app --reload --port 8000
```
* **Command Center UI:** `http://localhost:8000/`
* **Interactive OpenAPI Docs:** `http://localhost:8000/docs`

---

## Configuration

Settings load from `.env` (`pydantic-settings`) and backfill from `configs/default.yaml`:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `APP_ENV` | `development` | `development` or `production` (tightens default `CORS_ORIGINS`) |
| `API_KEY` / `JWT_SECRET` | `""` | Optional `X-API-Key` or HMAC-SHA256 JWT bearer auth |
| `ENFORCE_RBAC` | `false` | Require `viewer` / `analyst` / `admin` RBAC roles |
| `POSTGRES_DSN` | `""` | Shared SQL state DSN (`postgresql+psycopg://...` or `sqlite:///...`) |
| `STATE_BACKEND` | `auto` | `auto`, `sql`, or `json` |
| `JOB_BACKEND` | `local` | `local` (`ThreadPoolExecutor`) or `celery` (`Redis`) |
| `CELERY_BROKER_URL` | `redis://localhost:6379/0` | Celery Redis broker URL |
| `BASEMAP_MODE` | `auto` | `auto`, `offline`, or `online` |
| `TITILER_URL` | `http://localhost:8080` | TiTiler base URL for COG tiles |
| `INSAR_CHANGEPOINT_PENALTY` | `3.0` | `ruptures` PELT sensitivity penalty |
| `STORAGE_BACKEND` | `local` | `local` or `s3` (AWS S3 / MinIO) |
| `LLM_PROVIDER` | `ollama` | `ollama`, `openai`, or `deterministic` |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible URL (`Ollama`, `vLLM`, or cloud) |
| `LLM_MODEL` | `qwen2.5:14b` | Tool-calling chat model ID |

---

## API v1 Reference (`/api/v1`)

| Group | Method & Path | Description |
| :--- | :--- | :--- |
| **Health & Telemetry** | `GET /health`, `GET /ready` | Liveness & directory/lifespan readiness |
| | `GET /metrics`, `GET /metrics/json` | Prometheus exposition & JSON operational metrics |
| **Air-Gapped Basemap & 3D DEM** | `GET /basemap/style.json` | Offline MapLibre GL v8 style (raster, graticule, Terrarium DEM + hillshade) |
| | `GET /basemap/tiles/{z}/{x}/{y}.png` | Pure-Python dark gridded PNG tiles |
| | `GET /basemap/terrain/{z}/{x}/{y}.png` | Pure-Python Terrarium elevation PNG tiles for 3D terrain |
| **STAC Discovery** | `POST /stac/search` | Search Sentinel-1, Sentinel-2, or Copernicus 30m DEM catalogs |
| **Spatial Lake & Exports** | `POST /lake/query-subsidence` | Filter GeoParquet deformation points & asset intersections |
| | `GET /lake/export-geojson`, `GET /lake/export-format` | Export as `geojson`, `dxf`, `gpkg`, `shapefile_zip`, or `csv` |
| | `GET /lake/datasets`, `GET /lake/titiler-status` | Catalog GeoParquet/COG inventory & probe TiTiler reachability |
| | `POST /lake/upload-assets`, `POST /lake/upload-assets-geojson` | Upload asset polygons (GeoJSON, Shapefile ZIP, GPKG, KML) |
| | `POST /lake/transect-profile` | Distance-vs-velocity & elevation cross-section profile |
| **Multimodal GeoAI** | `POST /geoai/change-detection` | All-weather flood/construction change mask COG + polygons |
| | `POST /geoai/coherence-change`, `POST /geoai/sar-to-optical` | Interferometric CCD map & SAR-to-Optical RGB COG translation |
| **InSAR & Structural Engineering** | `GET /insar/readiness` | Check `pygmtsar`/`mintpy`/`snaphu`/`isce3` & ASF credentials |
| | `POST /insar/jobs`, `GET /insar/jobs/{job_id}`, `/alerts` | Submit/poll SBAS or PS-InSAR jobs (`202 Accepted`) |
| | `POST /insar/forecast`, `POST /insar/decompose-2d` | Hybrid PEW/AEW forecast & Ascending/Descending 2D decomposition |
| | `POST /insar/tdad-correct`, `POST /insar/visibility-plan` | Atmospheric delay removal & layover/shadow pass planner |
| | `POST /insar/thermal-separate`, `POST /insar/calibrate-gnss` | Thermal-vs-structural separation & GNSS orbital ramp removal |
| **Copilot, Reports, Watchlists & Admin** | `POST /copilot/chat`, `POST /copilot/chat/stream` | Standard & SSE streaming GeoAI spatial queries |
| | `POST /reports/briefing` | Executive PDF / Markdown risk briefing export |
| | `GET`/`POST`/`DELETE /watchlists`, `POST /watchlists/{id}/run` | Automated AOI revisit monitoring schedules |
| | `POST /admin/token`, `GET /admin/whoami`, `/usage`, `/audit-logs` | Multi-tenant JWT issuance, metering & compliance logs |

---

## MCP Server Integration

Expose the geospatial toolset over stdio to MCP clients (Claude Desktop, Cursor, custom agents):

```bash
python -m sar_copilot.copilot.mcp_server
```

Registered tools (8): `search_sar_scenes`, `query_subsidence_alerts`, `intersect_alerts_with_assets`, `run_sar_change_detection`, `schedule_insar_stack`, `get_insar_job_status`, `forecast_insar_risk`, `decompose_2d_los`.

---

## Docker Compose & Production Profiles

```bash
# 1. Core Multi-Replica Stack (postgres:16 + redis + titiler:2.4.0 + api + worker)
docker compose up --build

# 2. Full HTTPS Reverse Proxy Stack (generate dev certs once first)
python scripts/gen_dev_certs.py
docker compose --profile proxy up --build
# -> UI & API at https://localhost/

# 3. Dedicated Scientific InSAR Worker (PyGMTSAR + MintPy + SNAPHU)
docker compose --profile insar up --build worker-insar

# 4. GPU GeoAI Inference & Benchmark (CUDA 12.4 + TerraTorch)
docker compose --profile gpu run --rm gpu-benchmark

# 5. Sovereign Air-Gapped LLM (+ Ollama) or S3 Object Storage (+ MinIO)
docker compose --profile airgapped --profile storage up --build
```

Verified **NVIDIA GeForce RTX 3060 Ti** CUDA `TerraMind-1.0-base` performance (`data/benchmark_cuda_gpu.json`):
* **`224x224`:** `flood_change` `55.28 ms` (`358.5 MB` VRAM) | `construction_change` `48.48 ms` | `sar_to_optical` `1194.76 ms` (`2434.8 MB`)
* **`512x512`:** `flood_change` `330.68 ms` (`2275.6 MB` VRAM) | `construction_change` `288.92 ms` | `sar_to_optical` `9596.66 ms` (`2434.8 MB`)

---

## Testing & Quality

```bash
# Lint codebase & tests
ruff check src tests scripts

# Run full unit & integration test suite (88 tests)
pytest -v

# Run GeoAI quantitative segmentation benchmark (Precision, Recall, F1, IoU)
python scripts/eval_geoai_head.py --backend sar_physics --device cpu
```

For deeper scientific methodology, research references, and product roadmap details, see [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md).
