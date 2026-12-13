import { reactive, ref } from "vue";

const DEFAULT_API_BASE =
  typeof window !== "undefined" && window.location.protocol.startsWith("http")
    ? `${window.location.origin}/api/v1`
    : "http://localhost:8000/api/v1";

function nowIsoTime() {
  const d = new Date();
  return d.toTimeString().slice(0, 8);
}

export function useSarApi() {
  const state = reactive({
    apiBase: DEFAULT_API_BASE,
    apiKey: "",
    aoiBbox: [78.47, 30.37, 78.49, 30.39],
    features: [],
    cogOpacity: 0.85,
    cogOverlay: null,
    cogStatus: "None",
    terrain3d: false,
    basemapMode: "airgapped",
    layers: {
      psPoints: true,
      assets: true,
      cogOverlay: true,
    },
    fitTarget: {
      nonce: 0,
      features: [],
    },
    systemStatus: {
      apiHealthy: false,
      workerReady: false,
      geoaiLabel: "GeoAI Ready",
      env: "development",
      tenantRole: "DamOps · Lead",
    },
    sessionId: `vue_${Math.random().toString(16).slice(2, 10)}`,
    lastDataset: "demo_insar.parquet",
    lastAoiName: "demo",
    selectedPoint: null,
    selectedForecast: null,
    transectProfile: null,
    transectLine: null,
    activeTelemetryTab: "timeseries",
    epochIndex: -1,
    catalog: { parquets: [], cogs: [] },
    watchlists: [],
    visibilityReport: null,
    thermalSummary: null,
    insarMode: "sbas",
    applyTdad: true,
    isSendingChat: false,
    jobTracker: {
      visible: true,
      jobId: "IDLE",
      stage: "queued",
      label: "Worker Ready",
    },
    messages: [
      {
        id: 1,
        role: "assistant",
        timestamp: nowIsoTime(),
        text: "SAR + InSAR Command Center ready. Click any scatterer on the map for PELT changepoints & PEW/AEW forecast, load GeoParquet lakes, or ask a spatial question below.",
        plan: [],
        toolTrace: [],
        mapFeatures: [],
      },
    ],
  });

  const nextMsgId = ref(2);

  function headers(isJson = true) {
    const h = {};
    if (isJson) h["Content-Type"] = "application/json";
    const token = state.apiKey.trim();
    if (token) {
      if (token.includes(".")) h.Authorization = `Bearer ${token}`;
      else h["X-API-Key"] = token;
    }
    return h;
  }

  function url(path) {
    return `${state.apiBase.replace(/\/+$/, "")}${path}`;
  }

  function pushMessage(role, text, toolTrace = [], plan = [], mapFeatures = []) {
    state.messages.push({
      id: nextMsgId.value++,
      role,
      timestamp: nowIsoTime(),
      text,
      toolTrace,
      plan,
      mapFeatures,
    });
  }

  async function initApp() {
    try {
      const [healthRes, readyRes] = await Promise.all([
        fetch(url("/health"), { headers: headers() }),
        fetch(url("/ready"), { headers: headers() }),
      ]);
      if (healthRes.ok) {
        const h = await healthRes.json();
        state.systemStatus.apiHealthy = h.status === "ok";
        state.systemStatus.env = h.env || "development";
      }
      if (readyRes.ok) {
        const r = await readyRes.json();
        state.systemStatus.workerReady = Boolean(r.ready);
      }
      const insarRes = await fetch(url("/insar/readiness"), { headers: headers() });
      if (insarRes.ok) {
        const ir = await insarRes.json();
        state.systemStatus.geoaiLabel = ir.isce3 ? "CUDA / ISCE3" : "GeoAI Ready";
      }
    } catch {
      // Keep graceful status badges when offline or guarded.
    }
    await fetchCatalog();
  }

  function setBasemapMode(mode) {
    state.basemapMode = mode === "cartodark" ? "cartodark" : "airgapped";
  }

  function zoomMapToFeatures(features) {
    if (!Array.isArray(features) || features.length === 0) return;
    state.features = features;
    state.fitTarget = {
      nonce: state.fitTarget.nonce + 1,
      features,
    };
  }

  async function loadDemoLake() {
    try {
      const res = await fetch(url("/lake/export-geojson"), { headers: headers() });
      const data = await res.json();
      if (!res.ok) throw new Error(data.message || res.statusText);
      const pts = data.features || [];

      let assetFeats = [];
      try {
        const assetRes = await fetch(
          url("/lake/export-geojson?dataset=demo_assets.parquet"),
          { headers: headers() }
        );
        if (assetRes.ok) {
          const assetData = await assetRes.json();
          assetFeats = assetData.features || [];
        }
      } catch {
        // Optional polygon layer when demo_assets.parquet exists.
      }

      state.features = [...pts, ...assetFeats];
      state.lastDataset = "demo_insar.parquet";
      state.lastAoiName = "demo";
      state.epochIndex = -1;
      await fetchCatalog();
      pushMessage(
        "assistant",
        `Loaded ${pts.length} PS points and ${assetFeats.length} asset polygons from demo Spatial Lake.`
      );
    } catch (err) {
      pushMessage("assistant", `Failed to load GeoParquet lake: ${err.message}`);
    }
  }

  async function askCopilot(promptText) {
    const prompt = promptText.trim();
    if (!prompt) return;
    pushMessage("user", prompt);
    state.isSendingChat = true;

    try {
      const res = await fetch(url("/copilot/chat/stream"), {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({ prompt, session_id: state.sessionId }),
      });
      if (!res.ok) throw new Error(res.statusText);

      const text = await res.text();
      let currentEvent = "";
      let finalPayload = null;
      for (const rawLine of text.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          const parsed = JSON.parse(line.slice(5).trim());
          if (currentEvent === "final" || parsed.reply) {
            finalPayload = parsed;
          }
        }
      }
      if (!finalPayload) throw new Error("Empty SSE stream response");

      const collected = [];
      for (const layer of finalPayload.map_layers || []) {
        if (layer.layer_type === "geojson" && layer.geojson?.features) {
          collected.push(...layer.geojson.features);
        } else if (layer.layer_type === "cog_tiles" && layer.tiles_url) {
          state.cogOverlay = { tilesUrl: layer.tiles_url, bounds: layer.bounds };
        }
      }

      pushMessage(
        "assistant",
        finalPayload.reply,
        finalPayload.tool_trace || [],
        finalPayload.plan || [],
        collected
      );

      if (collected.length > 0) {
        state.features = collected;
      }
    } catch (err) {
      pushMessage("assistant", `Copilot request failed: ${err.message}`);
    } finally {
      state.isSendingChat = false;
    }
  }

  async function runSbasOnAoi() {
    const [minLon, minLat, maxLon, maxLat] = state.aoiBbox;
    const aoiName = `aoi_${Date.now().toString().slice(-5)}`;
    pushMessage("user", `Schedule ${state.insarMode.toUpperCase()} InSAR job for ${aoiName}`);
    state.jobTracker = {
      visible: true,
      jobId: "QUEUING",
      stage: "queued",
      label: `Queuing ${aoiName}...`,
    };

    try {
      const res = await fetch(url("/insar/jobs"), {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({
          aoi_name: aoiName,
          bbox: { min_lon: minLon, min_lat: minLat, max_lon: maxLon, max_lat: maxLat },
          date_range: { start_date: "2026-01-01", end_date: "2026-05-01" },
          orbit_direction: "DESCENDING",
          processing_mode: state.insarMode,
          apply_tdad: state.applyTdad,
          backend: "auto",
        }),
      });
      const job = await res.json();
      if (!res.ok) throw new Error(job.message || res.statusText);
      state.jobTracker = {
        visible: true,
        jobId: job.job_id,
        stage: "slc",
        label: `Discovering STAC/SLC for ${job.job_id}...`,
      };

      for (let i = 0; i < 20; i += 1) {
        await new Promise((r) => setTimeout(r, 400));
        const statusRes = await fetch(url(`/insar/jobs/${job.job_id}`), { headers: headers() });
        const statusData = await statusRes.json();
        if (statusData.status === "running") {
          const st = i < 2 ? "sbas" : i < 4 ? "mintpy" : "anomaly";
          state.jobTracker = {
            visible: true,
            jobId: job.job_id,
            stage: st,
            label: `Running ${job.job_id} (${st.toUpperCase()})...`,
          };
        } else if (statusData.status === "completed") {
          state.jobTracker = {
            visible: true,
            jobId: job.job_id,
            stage: "completed",
            label: `Completed ${job.job_id}`,
          };
          state.lastDataset = `${aoiName}_insar.parquet`;
          state.lastAoiName = aoiName;
          const exportRes = await fetch(
            url(`/lake/export-geojson?dataset=${encodeURIComponent(state.lastDataset)}`),
            { headers: headers() }
          );
          const fc = await exportRes.json();
          state.features = fc.features || [];
          await fetchCatalog();
          pushMessage(
            "assistant",
            `Job ${job.job_id} completed (${statusData.result?.critical_alerts ?? 0} critical alerts, TDAD=${state.applyTdad}).`
          );
          return;
        } else if (statusData.status === "failed") {
          throw new Error(statusData.error || "Worker failed");
        }
      }
    } catch (err) {
      pushMessage("assistant", `InSAR scheduling error: ${err.message}`);
    }
  }

  async function searchStacAoi() {
    const [minLon, minLat, maxLon, maxLat] = state.aoiBbox;
    try {
      const res = await fetch(url("/stac/search"), {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({
          bbox: { min_lon: minLon, min_lat: minLat, max_lon: maxLon, max_lat: maxLat },
          date_range: { start_date: "2026-01-01", end_date: "2026-06-01" },
          collection: "sentinel-1-rtc",
          max_items: 10,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.message || res.statusText);
      pushMessage("assistant", `STAC found ${data.count} sentinel-1-rtc scenes over AOI.`);
    } catch (err) {
      pushMessage("assistant", `STAC search failed: ${err.message}`);
    }
  }

  async function uploadAssetsFile(file) {
    const form = new FormData();
    form.append("file", file);
    form.append("dataset_name", "demo_assets.parquet");
    try {
      const res = await fetch(url("/lake/upload-assets"), {
        method: "POST",
        headers: headers(false),
        body: form,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.message || res.statusText);
      const polyFeats = data.geojson?.features || [];
      state.features = [...state.features, ...polyFeats];
      await fetchCatalog();
      pushMessage(
        "assistant",
        `Uploaded ${data.asset_count} custom assets (${(data.asset_types || []).join(", ")}).`
      );
    } catch (err) {
      pushMessage("assistant", `Asset upload failed: ${err.message}`);
    }
  }

  async function fetchPointForecast(pointId) {
    state.selectedForecast = null;
    state.activeTelemetryTab = "timeseries";
    try {
      const aoi = state.lastAoiName || state.lastDataset.replace(/_insar\.parquet$/, "");
      const res = await fetch(url("/insar/forecast"), {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({ aoi_name: aoi, horizon_days: 90, top_k: 50 }),
      });
      if (!res.ok) return;
      const data = await res.json();
      const match = (data.point_forecasts || []).find((p) => p.point_id === pointId);
      if (match) {
        state.selectedForecast = {
          ...match,
          combined_alert_level: data.combined_alert_level,
          aew_affected_area_m2: data.aew_affected_area_m2,
        };
      }
    } catch {
      // Forecast overlay is optional when point series came from non-InSAR dataset.
    }
  }

  async function watchCurrentAoi() {
    const [minLon, minLat, maxLon, maxLat] = state.aoiBbox;
    const aoiName = `watch_${Date.now().toString().slice(-5)}`;
    try {
      const res = await fetch(url("/watchlists"), {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({
          aoi_name: aoiName,
          bbox: { min_lon: minLon, min_lat: minLat, max_lon: maxLon, max_lat: maxLat },
          revisit_days: 6,
          notify_channels: ["webhook"],
          dry_run_notifications: true,
        }),
      });
      const item = await res.json();
      if (!res.ok) throw new Error(item.message || res.statusText);
      await refreshWatchlists();
      pushMessage(
        "assistant",
        `Registered recurring 6-day AOI watchlist '${item.aoi_name}' (ID: ${item.watchlist_id}).`
      );
    } catch (err) {
      pushMessage("assistant", `Watchlist registration failed: ${err.message}`);
    }
  }

  async function loadDataset(datasetName) {
    try {
      const res = await fetch(url(`/lake/export-geojson?dataset=${encodeURIComponent(datasetName)}`), {
        headers: headers(),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.message || res.statusText);
      state.features = data.features || [];
      state.lastDataset = datasetName;
      state.lastAoiName = datasetName.replace(/_insar\.parquet$|\.parquet$/, "");
      state.epochIndex = -1;
      pushMessage("assistant", `Loaded ${state.features.length} features from ${datasetName}.`);
    } catch (err) {
      pushMessage("assistant", `Failed loading ${datasetName}: ${err.message}`);
    }
  }

  async function fetchCatalog() {
    try {
      const res = await fetch(url("/lake/datasets"), { headers: headers() });
      if (!res.ok) return;
      state.catalog = await res.json();
    } catch {
      // Optional refresh.
    }
  }

  async function extractTransect(coords) {
    if (!coords || coords.length !== 2) return;
    try {
      const res = await fetch(url("/lake/transect-profile"), {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({
          dataset: state.lastDataset,
          start_lon: coords[0][0],
          start_lat: coords[0][1],
          end_lon: coords[1][0],
          end_lat: coords[1][1],
          buffer_m: 400.0,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.message || res.statusText);
      state.transectProfile = data;
      state.activeTelemetryTab = "transect";
      pushMessage(
        "assistant",
        `Extracted transect profile (${data.length_m} m, ${data.sample_count} samples).`
      );
    } catch (err) {
      pushMessage("assistant", `Transect failed: ${err.message}`);
    }
  }

  async function exportDatasetFormat(fmt) {
    try {
      const res = await fetch(
        url(`/lake/export-format?dataset=${encodeURIComponent(state.lastDataset)}&format=${fmt}`),
        { headers: headers() }
      );
      if (!res.ok) throw new Error(res.statusText);
      const blob = await res.blob();
      const ext = fmt === "shapefile_zip" ? "zip" : fmt;
      const blobUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = `${state.lastDataset.replace(/\.parquet$/, "")}.${ext}`;
      link.click();
      URL.revokeObjectURL(blobUrl);
      pushMessage("assistant", `Exported ${state.lastDataset} as ${fmt.toUpperCase()}.`);
    } catch (err) {
      pushMessage("assistant", `Export failed: ${err.message}`);
    }
  }

  async function planVisibilityOnAoi() {
    const [minLon, minLat, maxLon, maxLat] = state.aoiBbox;
    try {
      const res = await fetch(url("/insar/visibility-plan"), {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({
          aoi_name: state.lastAoiName || "visibility",
          bbox: { min_lon: minLon, min_lat: minLat, max_lon: maxLon, max_lat: maxLat },
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.message || res.statusText);
      state.visibilityReport = data;
      if (data.tiles_url) {
        state.cogOverlay = { tilesUrl: data.tiles_url, bounds: data.bounds };
        state.layers.cogOverlay = true;
      }
      pushMessage(
        "assistant",
        `Radar visibility recommends ${data.recommended_orbit} pass (Asc clear: ${data.ascending.clear_pct}%, Desc clear: ${data.descending.clear_pct}%).`
      );
    } catch (err) {
      pushMessage("assistant", `Visibility planner failed: ${err.message}`);
    }
  }

  async function runThermalSeparation() {
    try {
      const aoi = state.lastAoiName || state.lastDataset.replace(/_insar\.parquet$|\.parquet$/, "");
      const res = await fetch(url("/insar/thermal-separate"), {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({ aoi_name: aoi, top_k: 10 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.message || res.statusText);
      state.thermalSummary = data.points?.[0] || null;
      if (state.thermalSummary) {
        pushMessage(
          "assistant",
          `Thermal separation (${aoi}): peak structural velocity ${state.thermalSummary.structural_velocity_mm_yr} mm/yr, sensitivity ${state.thermalSummary.thermal_sensitivity_mm_per_c} mm/°C.`
        );
      }
    } catch (err) {
      pushMessage("assistant", `Thermal separation failed: ${err.message}`);
    }
  }

  async function refreshWatchlists() {
    try {
      const res = await fetch(url("/watchlists"), { headers: headers() });
      if (res.ok) state.watchlists = await res.json();
    } catch {
      // Optional refresh.
    }
  }

  async function triggerWatchlist(watchlistId) {
    try {
      const res = await fetch(url(`/watchlists/${watchlistId}/run`), {
        method: "POST",
        headers: headers(),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.message || res.statusText);
      pushMessage(
        "assistant",
        `Watchlist '${data.aoi_name}' completed (${data.sbas_summary?.critical_alerts ?? 0} critical alerts).`
      );
      await fetchCatalog();
    } catch (err) {
      pushMessage("assistant", `Watchlist run failed: ${err.message}`);
    }
  }

  async function deleteWatchlist(watchlistId) {
    try {
      const res = await fetch(url(`/watchlists/${watchlistId}`), {
        method: "DELETE",
        headers: headers(),
      });
      if (res.ok) await refreshWatchlists();
    } catch {
      // Optional delete.
    }
  }

  async function downloadBriefingPdf() {
    try {
      const res = await fetch(url("/reports/briefing"), {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({ dataset: state.lastDataset, format: "pdf" }),
      });
      if (!res.ok) throw new Error(res.statusText);
      const blob = await res.blob();
      const blobUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = "sar-insar-risk-briefing.pdf";
      link.click();
      URL.revokeObjectURL(blobUrl);
      pushMessage("assistant", "Generated & downloaded Executive PDF Risk Briefing.");
    } catch (err) {
      pushMessage("assistant", `Briefing export failed: ${err.message}`);
    }
  }

  return {
    state,
    initApp,
    setBasemapMode,
    zoomMapToFeatures,
    loadDemoLake,
    askCopilot,
    runSbasOnAoi,
    searchStacAoi,
    uploadAssetsFile,
    fetchPointForecast,
    watchCurrentAoi,
    loadDataset,
    fetchCatalog,
    extractTransect,
    exportDatasetFormat,
    planVisibilityOnAoi,
    runThermalSeparation,
    refreshWatchlists,
    triggerWatchlist,
    deleteWatchlist,
    downloadBriefingPdf,
  };
}
