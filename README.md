# All-Weather SAR + InSAR Copilot (`sar-insar-copilot`)

Standalone, cloud-native and air-gapped deployable **GeoAI & Deformation Physics Copilot** built on open geospatial standards (**STAC, Cloud-Optimized GeoTIFF, GeoParquet, DuckDB Spatial, TiTiler, MCP, and LangGraph**).

---

## Why SAR + InSAR?

Traditional optical satellite and drone pipelines fail under monsoon cloud cover, fog, smoke, and nighttime operations, and standard RGB computer vision cannot detect millimeter-scale structural movement. **All-Weather SAR + InSAR Copilot** unifies:

1. **All-Weather Multimodal SAR + Optical GeoAI (`TerraMindRunner`)**
   - Cloud-penetrating flood & construction change detection and SAR-to-Optical translation via `TerraTorch` / `ibm-esa-geospatial/TerraMind-1.0-base` (with CPU/GPU auto-detection, raised-cosine tiled blending, and a DEM-slope-aware SAR physics baseline).
   - Emits validated **Cloud-Optimized GeoTIFFs (COGs)** served by **TiTiler** plus vectorized WGS84 GeoJSON & GeoParquet alerts (with optional `SAM-Geo` boundary refinement).
2. **Millimeter-Scale InSAR Deformation Physics (`SBASProcessor` + `ruptures`)**
   - Sentinel-1 SBAS displacement processing (`PyGMTSAR` + `MintPy` hooks + synthetic 12-day SBAS physics mode for offline/CI runs), PELT velocity changepoint detection, quadratic acceleration scoring (`mm/yr²`), and `low` / `medium` / `critical` risk classification.
3. **Cloud-Native Spatial Data Lake (`DuckDB Spatial` + `GeoParquet`)**
   - Sub-second velocity/coherence filtering and spatial polygon-intersection joins (`ST_Intersects`, `ST_DWithin`) against infrastructure assets (dams, metro tunnels, mine slopes).
4. **Sovereign Agentic Copilot (`MCP` + `LangGraph`)**
   - `MCPServer` / `FastMCP` server and `LangGraph` tool-calling agent supporting cloud OpenAI-compatible APIs or 100% air-gapped `Ollama` / `vLLM` (with deterministic spatial tool fallback).
5. **Interactive MapLibre GL JS + deck.gl Viewer**
   - Velocity-colored scatterers (`green → amber → red`), TiTiler COG raster overlays with opacity control, interactive AOI bounding-box drawing, and conversational Copilot drawer served at `http://localhost:8000/`.

---

## Architecture

```text
+-----------------------------------------------------------------------+
|   MapLibre GL JS + deck.gl Viewer  (frontend/index.html + app.js)     |
+-----------------------------------+-----------------------------------+
                                    | REST (/api/v1) + XYZ Tiles
          +-------------------------+-------------------------+
          v                                                   v
+-----------------------+                           +-----------------------+
|  FastAPI (/api/v1)    |                           |  TiTiler (:8080)      |
|  thin HTTP routes     |                           |  COG Tile Server      |
+-----------+-----------+                           +-----------+-----------+
            |                                                   ^
            v                                                   |
+---------------------------------------------------------------+-------+
|  Services Layer  (STACService, LakeService, GeoAIService,             |
|                   InSARService, CopilotService)                       |
+-----+--------------------+--------------------+-----------------------+
      |                    |                    |
      v                    v                    v
+----------------+ +--------------------+ +-----------------------------+
| STACIngestor   | | TerraMindRunner    | | SBASProcessor + JobQueue    |
| pystac+odc-stac| | TerraTorch + COG   | | PyGMTSAR/MintPy + ruptures  |
+----------------+ +--------------------+ +--------------+--------------+
                                                         |
                                                         v
+---------------------------------------+ +-----------------------------+
| Copilot Layer (MCPServer + LangGraph) | | SpatialLake (DuckDB Spatial |
| Cloud LLM or Air-Gapped Ollama / vLLM | | + GeoParquet data/geoparquet|
+---------------------------------------+ +-----------------------------+
```

---

## Project Structure

```text
sar-insar-copilot/
├── configs/default.yaml              # STAC URLs, InSAR thresholds, GeoAI model settings
├── scripts/
│   ├── seed_demo_lake.py             # Generates demo InSAR points & asset polygons
│   └── download_weights.py           # Pre-fetches HuggingFace GFM weights for offline use
├── src/sar_copilot/
│   ├── main.py                       # Lean FastAPI entrypoint + static viewer routes
│   ├── core/                         # config, lifespan, logging, security, exceptions
│   ├── api/                          # deps.py + /api/v1/routes/{health,stac,geoai,insar,lake,copilot}
│   ├── schemas/                      # Strict Pydantic v2 I/O contracts
│   ├── services/                     # Business orchestration & singleton lifecycles
│   ├── pipelines/
│   │   ├── ingestion/stac_client.py  # pystac-client + odc-stac / rioxarray aligned loader
│   │   ├── geoai/                    # terramind_runner.py + postprocess.py (vectorize/SAM-Geo)
│   │   ├── insar/                    # sbas_processor.py + anomaly.py (ruptures PELT)
│   │   └── lake/duckdb_store.py      # GeoParquet + DuckDB Spatial SQL engine
│   ├── copilot/                      # mcp_server.py, tools.py, prompts.py, agent.py (LangGraph)
│   ├── workers/                      # queue.py (persistent job store), tasks.py, runner.py
│   └── utils/                        # cog.py (COG write/validate/TiTiler) + geo.py
├── frontend/                         # MapLibre GL JS + deck.gl viewer & Copilot drawer
├── tests/                            # Unit & integration tests (39 tests)
├── Dockerfile
└── docker-compose.yml
```

---

## Quickstart (Local Development)

### 1. Create Environment & Install
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

pip install -e ".[dev,agent]"
cp .env.example .env
```

Optional dependency groups in `pyproject.toml`:
* `.[insar]` — `pygmtsar`, `mintpy`, `asf-search`, `odc-stac`
* `.[geoai]` — `torch`, `terratorch`, `segment-geospatial`
* `.[agent]` — `langgraph`, `langchain-core`, `langchain-openai`
* `.[worker]` — `celery`, `redis`
* `.[dev]` — `pytest`, `httpx`, `ruff`

### 2. Seed Demo Lake & Start API + Viewer
```bash
# Populate data/geoparquet/demo_insar.parquet and demo_assets.parquet
python scripts/seed_demo_lake.py

# Launch FastAPI + Interactive MapLibre/deck.gl UI at http://localhost:8000/
uvicorn sar_copilot.main:app --reload --port 8000
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

---

## Configuration

Settings load from `.env` (via `pydantic-settings`) and fall back to `configs/default.yaml`:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `APP_ENV` | `development` | `development` or `production` (enables JSON logging) |
| `API_KEY` | `""` (disabled) | Optional `X-API-Key` / `Authorization: Bearer` guard |
| `STAC_API_URL` | Planetary Computer STAC v1 | STAC discovery endpoint |
| `TITILER_URL` | `http://localhost:8080` | TiTiler base URL for dynamic COG tile URLs |
| `LLM_PROVIDER` | `ollama` | `ollama`, `openai`, or `deterministic` |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible base URL (`Ollama` / `vLLM` / Cloud) |
| `LLM_MODEL` | `qwen2.5:14b` | Chat/tool-calling model identifier |
| `LLM_API_KEY` | `""` | API key (leave empty or dummy token for local `Ollama`/`vLLM`) |

---

## API v1 Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service liveness check |
| `GET` | `/api/v1/ready` | Readiness check (lifespan + runtime storage directories) |
| `POST` | `/api/v1/stac/search` | Search Sentinel-1, Sentinel-2, or Copernicus DEM STAC catalogs |
| `POST` | `/api/v1/lake/query-subsidence` | Query GeoParquet deformation points & asset polygon intersections |
| `GET` | `/api/v1/lake/export-geojson` | Export filtered InSAR points as GeoJSON `FeatureCollection` |
| `POST` | `/api/v1/geoai/change-detection` | Run SAR change detection, emit COG + vectorized GeoJSON alerts |
| `POST` | `/api/v1/geoai/sar-to-optical` | Translate SAR scene to visual RGB COG |
| `POST` | `/api/v1/insar/jobs` | Schedule asynchronous SBAS InSAR background job (`202 Accepted`) |
| `GET` | `/api/v1/insar/jobs/{job_id}` | Poll persistent InSAR job status & summary |
| `GET` | `/api/v1/insar/jobs/{job_id}/alerts` | Fetch anomaly-scored scatterers from a completed job |
| `POST` | `/api/v1/copilot/chat` | Conversational GeoAI query returning `reply`, `map_layers`, `tool_trace` |

### Example Requests

```bash
# Query critical subsidence intersecting Dam A via DuckDB Spatial
curl -X POST http://localhost:8000/api/v1/copilot/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Show critical subsidence alerts intersecting Dam A"}'

# Schedule an asynchronous SBAS InSAR stack job
curl -X POST http://localhost:8000/api/v1/insar/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "aoi_name": "dam_a_check",
    "bbox": {"min_lon": 78.47, "min_lat": 30.37, "max_lon": 78.49, "max_lat": 30.39},
    "date_range": {"start_date": "2026-01-01", "end_date": "2026-05-01"},
    "orbit_direction": "DESCENDING",
    "backend": "auto"
  }'
```

---

## MCP Server Integration

Expose the geospatial toolset directly to any MCP-compatible client (Claude Desktop, Cursor, custom agents):

```bash
python -m sar_copilot.copilot.mcp_server
```

Registered MCP tools:
* `search_sar_scenes`
* `query_subsidence_alerts`
* `intersect_alerts_with_assets`
* `run_sar_change_detection`
* `schedule_insar_stack`
* `get_insar_job_status`

---

## Docker & Air-Gapped On-Premise Deployment

### Standard Stack (API + Worker + TiTiler)
```bash
docker compose up --build
```
* Viewer & API Docs: `http://localhost:8000/` and `http://localhost:8000/docs`
* TiTiler COG Server: `http://localhost:8080/docs`

### Sovereign Air-Gapped Stack (+ Local Ollama LLM & Redis)
1. **Pre-cache model weights** while online:
   ```bash
   python scripts/download_weights.py --model-id ibm-esa-geospatial/TerraMind-1.0-base
   ```
2. **Launch with the `airgapped` (or `full`) Compose profile** and pull your local model into Ollama:
   ```bash
   docker compose --profile airgapped up --build
   docker compose exec ollama ollama pull qwen2.5:14b
   ```
3. Configure `.env`:
   ```env
   LLM_PROVIDER=ollama
   LLM_BASE_URL=http://ollama:11434/v1
   LLM_MODEL=qwen2.5:14b
   API_KEY=your-enterprise-token
   ```

---

## Testing & Code Quality

```bash
# Lint check
ruff check src tests scripts

# Run full unit & integration suite
pytest -v
```

## Documentation

For full architecture details, scientific references, enterprise/defense use cases, and the production roadmap, see [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md).
