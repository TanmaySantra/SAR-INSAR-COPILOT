/* global maplibregl, deck */

const DEFAULT_API_BASE =
  window.location.protocol.startsWith("http") && window.location.port === "8000"
    ? `${window.location.origin}/api/v1`
    : "http://localhost:8000/api/v1";

const state = {
  aoiBbox: [78.47, 30.37, 78.49, 30.39],
  drawing: false,
  drawStart: null,
  currentFeatures: [],
  cogOpacity: 0.75,
  activeCogSourceId: null,
};

const apiBaseInput = document.getElementById("api-base");
apiBaseInput.value = DEFAULT_API_BASE;

const map = new maplibregl.Map({
  container: "map",
  style: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
  center: [78.48, 30.38],
  zoom: 12,
});

const deckOverlay = new deck.MapboxOverlay({
  interleaved: false,
  layers: [],
});
map.addControl(deckOverlay);
map.addControl(new maplibregl.NavigationControl(), "top-right");

function getHeaders() {
  const headers = { "Content-Type": "application/json" };
  const apiKey = document.getElementById("api-key").value.trim();
  if (apiKey) {
    headers["X-API-Key"] = apiKey;
  }
  return headers;
}

function apiUrl(path) {
  return `${apiBaseInput.value.replace(/\/+$/, "")}${path}`;
}

function velocityToColor(velocity) {
  if (velocity <= -12.0) return [239, 68, 68, 230];
  if (velocity <= -3.0) return [245, 158, 11, 220];
  return [34, 197, 94, 210];
}

function updateTooltip(info) {
  const el = document.getElementById("tooltip");
  if (!info || !info.object) {
    el.style.display = "none";
    return;
  }
  const props = info.object.properties || info.object;
  el.style.display = "block";
  el.style.left = `${info.x + 12}px`;
  el.style.top = `${info.y + 12}px`;
  el.innerHTML = [
    `<b>${props.point_id || props.alert_id || "Feature"}</b>`,
    props.velocity_mm_yr !== undefined ? `Velocity: <b>${props.velocity_mm_yr} mm/yr</b>` : "",
    props.coherence !== undefined ? `Coherence: ${props.coherence}` : "",
    props.asset_name ? `Asset: ${props.asset_name}` : "",
    props.area_m2 !== undefined ? `Area: ${props.area_m2} m²` : "",
  ]
    .filter(Boolean)
    .join("<br>");
}

function renderDeckLayers() {
  const pointFeatures = state.currentFeatures.filter(
    (f) => f.geometry && f.geometry.type === "Point"
  );
  const polygonFeatures = state.currentFeatures.filter(
    (f) => f.geometry && f.geometry.type !== "Point"
  );

  const aoiPolygon = {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        geometry: {
          type: "Polygon",
          coordinates: [
            [
              [state.aoiBbox[0], state.aoiBbox[1]],
              [state.aoiBbox[2], state.aoiBbox[1]],
              [state.aoiBbox[2], state.aoiBbox[3]],
              [state.aoiBbox[0], state.aoiBbox[3]],
              [state.aoiBbox[0], state.aoiBbox[1]],
            ],
          ],
        },
        properties: { role: "aoi" },
      },
    ],
  };

  const layers = [
    new deck.GeoJsonLayer({
      id: "aoi-bbox-layer",
      data: aoiPolygon,
      stroked: true,
      filled: true,
      getFillColor: [56, 189, 248, 24],
      getLineColor: [56, 189, 248, 220],
      lineWidthMinPixels: 2,
    }),
  ];

  if (polygonFeatures.length > 0) {
    layers.push(
      new deck.GeoJsonLayer({
        id: "geoai-polygons",
        data: { type: "FeatureCollection", features: polygonFeatures },
        pickable: true,
        stroked: true,
        filled: true,
        getFillColor: [56, 189, 248, 95],
        getLineColor: [14, 165, 233, 255],
        lineWidthMinPixels: 2,
        onHover: updateTooltip,
      })
    );
  }

  if (pointFeatures.length > 0) {
    layers.push(
      new deck.ScatterplotLayer({
        id: "insar-scatterers",
        data: pointFeatures,
        pickable: true,
        radiusUnits: "pixels",
        getPosition: (d) => d.geometry.coordinates,
        getRadius: (d) => (d.properties?.velocity_mm_yr <= -12 ? 9 : 6),
        getFillColor: (d) => velocityToColor(Number(d.properties?.velocity_mm_yr ?? 0)),
        getLineColor: [15, 23, 42, 255],
        lineWidthMinPixels: 1.5,
        stroked: true,
        onHover: updateTooltip,
      })
    );
  }

  deckOverlay.setProps({ layers });
}

function fitToGeoJson(features) {
  if (!features || features.length === 0) return;
  const bounds = new maplibregl.LngLatBounds();
  for (const feat of features) {
    if (!feat.geometry) continue;
    const { type, coordinates } = feat.geometry;
    if (type === "Point") {
      bounds.extend(coordinates);
    } else if (type === "Polygon") {
      for (const ring of coordinates) {
        for (const pt of ring) bounds.extend(pt);
      }
    } else if (type === "MultiPolygon") {
      for (const poly of coordinates) {
        for (const ring of poly) {
          for (const pt of ring) bounds.extend(pt);
        }
      }
    }
  }
  if (!bounds.isEmpty()) {
    map.fitBounds(bounds, { padding: 70, maxZoom: 14, duration: 700 });
  }
}

function addCogOverlay(tilesUrl, bounds) {
  if (!tilesUrl) return;
  const sourceId = "titiler-cog-source";
  const layerId = "titiler-cog-layer";
  if (map.getLayer(layerId)) map.removeLayer(layerId);
  if (map.getSource(sourceId)) map.removeSource(sourceId);

  map.addSource(sourceId, {
    type: "raster",
    tiles: [tilesUrl],
    tileSize: 256,
  });
  map.addLayer({
    id: layerId,
    type: "raster",
    source: sourceId,
    paint: { "raster-opacity": state.cogOpacity },
  });
  state.activeCogSourceId = layerId;
  if (Array.isArray(bounds) && bounds.length === 4) {
    map.fitBounds(
      [
        [bounds[0], bounds[1]],
        [bounds[2], bounds[3]],
      ],
      { padding: 50, duration: 700 }
    );
  }
}

function appendChatMessage(role, text, toolTrace = []) {
  const log = document.getElementById("chat-log");
  const card = document.createElement("div");
  card.className = `msg ${role}`;
  card.textContent = text;
  if (Array.isArray(toolTrace) && toolTrace.length > 0) {
    const traceWrap = document.createElement("div");
    for (const item of toolTrace) {
      const pill = document.createElement("span");
      pill.className = "trace-pill";
      pill.textContent = `tool: ${item.tool}`;
      traceWrap.appendChild(pill);
    }
    card.appendChild(traceWrap);
  }
  log.appendChild(card);
  log.scrollTop = log.scrollHeight;
}

async function loadDemoLake() {
  try {
    const res = await fetch(apiUrl("/lake/export-geojson"), { headers: getHeaders() });
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || res.statusText);
    state.currentFeatures = data.features || [];
    renderDeckLayers();
    fitToGeoJson(state.currentFeatures);
    appendChatMessage("assistant", `Loaded ${state.currentFeatures.length} InSAR scatterers from GeoParquet.`);
  } catch (err) {
    appendChatMessage("assistant", `Failed to load GeoParquet lake: ${err.message}`);
  }
}

async function askCopilot(customPrompt = null) {
  const promptInput = document.getElementById("prompt");
  const prompt = (customPrompt ?? promptInput.value).trim();
  if (!prompt) return;
  if (!customPrompt) promptInput.value = "";

  appendChatMessage("user", prompt);
  try {
    const res = await fetch(apiUrl("/copilot/chat"), {
      method: "POST",
      headers: getHeaders(),
      body: JSON.stringify({ prompt }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || res.statusText);

    appendChatMessage("assistant", data.reply, data.tool_trace || []);

    const collectedFeatures = [];
    for (const layer of data.map_layers || []) {
      if (layer.layer_type === "geojson" && layer.geojson?.features) {
        collectedFeatures.push(...layer.geojson.features);
      } else if (layer.layer_type === "cog_tiles" && layer.tiles_url) {
        addCogOverlay(layer.tiles_url, layer.bounds);
      }
    }
    if (collectedFeatures.length > 0) {
      state.currentFeatures = collectedFeatures;
      renderDeckLayers();
      fitToGeoJson(collectedFeatures);
    }
  } catch (err) {
    appendChatMessage("assistant", `Copilot request failed: ${err.message}`);
  }
}

async function runSbasOnAoi() {
  const [minLon, minLat, maxLon, maxLat] = state.aoiBbox;
  const aoiName = `aoi_${Date.now().toString().slice(-5)}`;
  appendChatMessage("user", `Schedule SBAS InSAR stack for ${aoiName}`);
  try {
    const res = await fetch(apiUrl("/insar/jobs"), {
      method: "POST",
      headers: getHeaders(),
      body: JSON.stringify({
        aoi_name: aoiName,
        bbox: { min_lon: minLon, min_lat: minLat, max_lon: maxLon, max_lat: maxLat },
        date_range: { start_date: "2026-01-01", end_date: "2026-05-01" },
        orbit_direction: "DESCENDING",
        backend: "auto",
      }),
    });
    const job = await res.json();
    if (!res.ok) throw new Error(job.message || res.statusText);
    appendChatMessage("assistant", `Job ${job.job_id} queued. Waiting for results...`);

    for (let i = 0; i < 15; i += 1) {
      await new Promise((r) => setTimeout(r, 400));
      const statusRes = await fetch(apiUrl(`/insar/jobs/${job.job_id}`), { headers: getHeaders() });
      const statusData = await statusRes.json();
      if (statusData.status === "completed") {
        const exportRes = await fetch(
          apiUrl(`/lake/export-geojson?dataset=${encodeURIComponent(`${aoiName}_insar.parquet`)}`),
          { headers: getHeaders() }
        );
        const fc = await exportRes.json();
        state.currentFeatures = fc.features || [];
        renderDeckLayers();
        fitToGeoJson(state.currentFeatures);
        appendChatMessage(
          "assistant",
          `Job ${job.job_id} completed (${statusData.result?.critical_alerts ?? 0} critical alerts).`
        );
        return;
      }
      if (statusData.status === "failed") {
        throw new Error(statusData.error || "Worker failed");
      }
    }
  } catch (err) {
    appendChatMessage("assistant", `SBAS scheduling error: ${err.message}`);
  }
}

async function searchStacAoi() {
  const [minLon, minLat, maxLon, maxLat] = state.aoiBbox;
  try {
    const res = await fetch(apiUrl("/stac/search"), {
      method: "POST",
      headers: getHeaders(),
      body: JSON.stringify({
        bbox: { min_lon: minLon, min_lat: minLat, max_lon: maxLon, max_lat: maxLat },
        date_range: { start_date: "2026-01-01", end_date: "2026-06-01" },
        collection: "sentinel-1-rtc",
        max_items: 10,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || res.statusText);
    appendChatMessage("assistant", `STAC found ${data.count} sentinel-1-rtc scenes over AOI.`);
  } catch (err) {
    appendChatMessage("assistant", `STAC search failed: ${err.message}`);
  }
}

function updateAoiText() {
  const formatted = state.aoiBbox.map((v) => v.toFixed(4)).join(", ");
  document.getElementById("aoi-box").textContent = `AOI BBox (EPSG:4326): [${formatted}]`;
  renderDeckLayers();
}

// Interactive AOI bounding box drawing
const drawBtn = document.getElementById("btn-draw-aoi");
drawBtn.addEventListener("click", () => {
  state.drawing = !state.drawing;
  drawBtn.classList.toggle("active", state.drawing);
  map.getCanvas().style.cursor = state.drawing ? "crosshair" : "";
  if (state.drawing) {
    map.dragPan.disable();
  } else {
    map.dragPan.enable();
  }
});

map.on("mousedown", (e) => {
  if (!state.drawing) return;
  state.drawStart = e.lngLat;
});

map.on("mousemove", (e) => {
  if (!state.drawing || !state.drawStart) return;
  const minLon = Math.min(state.drawStart.lng, e.lngLat.lng);
  const minLat = Math.min(state.drawStart.lat, e.lngLat.lat);
  const maxLon = Math.max(state.drawStart.lng, e.lngLat.lng);
  const maxLat = Math.max(state.drawStart.lat, e.lngLat.lat);
  if (maxLon > minLon && maxLat > minLat) {
    state.aoiBbox = [minLon, minLat, maxLon, maxLat];
    updateAoiText();
  }
});

map.on("mouseup", () => {
  if (!state.drawing || !state.drawStart) return;
  state.drawStart = null;
  state.drawing = false;
  drawBtn.classList.remove("active");
  map.getCanvas().style.cursor = "";
  map.dragPan.enable();
});

document.getElementById("btn-load-lake").addEventListener("click", loadDemoLake);
document.getElementById("btn-run-insar").addEventListener("click", runSbasOnAoi);
document.getElementById("btn-search-stac").addEventListener("click", searchStacAoi);
document.getElementById("btn-ask").addEventListener("click", () => askCopilot());
document.getElementById("cog-opacity").addEventListener("input", (e) => {
  state.cogOpacity = Number(e.target.value);
  if (state.activeCogSourceId && map.getLayer(state.activeCogSourceId)) {
    map.setPaintProperty(state.activeCogSourceId, "raster-opacity", state.cogOpacity);
  }
});
document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => askCopilot(btn.dataset.prompt));
});

map.on("load", () => {
  renderDeckLayers();
});
