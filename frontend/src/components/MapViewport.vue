<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import { MapboxOverlay } from "@deck.gl/mapbox";
import { ColumnLayer, GeoJsonLayer, PathLayer, ScatterplotLayer } from "@deck.gl/layers";
import AppIcon from "./AppIcon.vue";
import SwipeSplitModal from "./SwipeSplitModal.vue";

const props = defineProps({
  state: { type: Object, required: true },
  workstationOpen: { type: Boolean, default: false },
});

const emit = defineEmits([
  "load-lake",
  "run-insar",
  "search-stac",
  "run-ccd",
  "watch-aoi",
  "toggle-workstation",
  "extract-transect",
  "select-point",
  "upload-assets",
]);

const mapContainer = ref(null);
const drawing = ref(false);
const drawingTransect = ref(false);
const showSwipe = ref(false);
const tooltipInfo = ref(null);
const playing = ref(false);

function getActiveBasemapStyle() {
  if (props.state.basemapMode === "airgapped") {
    const base = props.state.apiBase.replace(/\/+$/, "");
    return `${base}/basemap/style.json`;
  }
  return "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json";
}

let map = null;
let deckOverlay = null;
let drawStart = null;
let activeCogLayerId = null;
let playTimer = null;

const pointCount = computed(
  () => props.state.features.filter((f) => f?.geometry?.type === "Point").length
);

const polygonCount = computed(
  () => props.state.features.filter((f) => f?.geometry && f.geometry.type !== "Point").length
);

const maxEpoch = computed(() => {
  for (const feat of props.state.features) {
    const ser = feat?.properties?.displacement_series_mm;
    if (Array.isArray(ser) && ser.length > 1) return ser.length - 1;
  }
  return 0;
});

function velocityToColor(feature) {
  const p = feature?.properties || {};
  if (
    props.state.epochIndex >= 0 &&
    Array.isArray(p.displacement_series_mm) &&
    p.displacement_series_mm[props.state.epochIndex] !== undefined
  ) {
    const val = Number(p.displacement_series_mm[props.state.epochIndex]);
    if (val <= -10.0) return [239, 68, 68, 235];
    if (val <= -3.0) return [245, 158, 11, 225];
    return [16, 185, 129, 220];
  }
  const velocity = Number(p.velocity_mm_yr ?? 0);
  if (velocity <= -10.0) return [239, 68, 68, 235];
  if (velocity <= -3.0) return [245, 158, 11, 225];
  if (velocity >= 3.0) return [56, 189, 248, 225];
  return [16, 185, 129, 220];
}

function pointElevationMeters(feature) {
  const p = feature?.properties || {};
  if (
    props.state.epochIndex >= 0 &&
    Array.isArray(p.displacement_series_mm) &&
    p.displacement_series_mm[props.state.epochIndex] !== undefined
  ) {
    return Math.max(30, Math.abs(Number(p.displacement_series_mm[props.state.epochIndex])) * 18);
  }
  const vel = Math.abs(Number(p.velocity_mm_yr ?? 0));
  return Math.max(30, vel * 18);
}

function handleHover(info) {
  if (!info || !info.object) {
    tooltipInfo.value = null;
    return;
  }
  tooltipInfo.value = {
    x: info.x,
    y: info.y,
    props: info.object.properties || info.object,
  };
}

function handleClick(info) {
  if (!info || !info.object) return;
  const p = info.object.properties || info.object;
  if (p.point_id || p.velocity_mm_yr !== undefined) {
    props.state.selectedPoint = p;
    props.state.activeTelemetryTab = "timeseries";
    if (p.point_id) emit("select-point", p.point_id);
  }
}

function renderDeckLayers() {
  if (!deckOverlay) return;
  const pointFeatures = props.state.features.filter(
    (f) => f.geometry && f.geometry.type === "Point"
  );
  const polygonFeatures = props.state.features.filter(
    (f) => f.geometry && f.geometry.type !== "Point"
  );

  const [minLon, minLat, maxLon, maxLat] = props.state.aoiBbox;
  const aoiPolygon = {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        geometry: {
          type: "Polygon",
          coordinates: [
            [
              [minLon, minLat],
              [maxLon, minLat],
              [maxLon, maxLat],
              [minLon, maxLat],
              [minLon, minLat],
            ],
          ],
        },
        properties: { role: "aoi" },
      },
    ],
  };

  const layers = [
    new GeoJsonLayer({
      id: "aoi-bbox-layer",
      data: aoiPolygon,
      stroked: true,
      filled: true,
      getFillColor: [56, 189, 248, 22],
      getLineColor: [56, 189, 248, 230],
      lineWidthMinPixels: 2,
    }),
  ];

  if (props.state.layers.assets && polygonFeatures.length > 0) {
    layers.push(
      new GeoJsonLayer({
        id: "geoai-polygons",
        data: { type: "FeatureCollection", features: polygonFeatures },
        pickable: true,
        stroked: true,
        filled: true,
        extruded: props.state.terrain3d,
        getElevation: props.state.terrain3d ? 180 : 0,
        getFillColor: [56, 189, 248, 85],
        getLineColor: [56, 189, 248, 255],
        lineWidthMinPixels: 2,
        onHover: handleHover,
      })
    );
  }

  if (Array.isArray(props.state.transectLine) && props.state.transectLine.length === 2) {
    layers.push(
      new PathLayer({
        id: "transect-line",
        data: [{ path: props.state.transectLine }],
        getPath: (d) => d.path,
        getColor: [245, 158, 11, 255],
        widthMinPixels: 3,
      })
    );
  }

  if (props.state.layers.psPoints && pointFeatures.length > 0) {
    const selectedId = props.state.selectedPoint?.point_id;
    if (props.state.terrain3d) {
      layers.push(
        new ColumnLayer({
          id: "insar-scatterers-3d",
          data: pointFeatures,
          diskResolution: 14,
          radius: 32,
          extruded: true,
          pickable: true,
          elevationScale: 1,
          getPosition: (d) => d.geometry.coordinates,
          getFillColor: (d) => velocityToColor(d),
          getLineColor: (d) =>
            selectedId && d.properties?.point_id === selectedId
              ? [243, 244, 246, 255]
              : [9, 13, 22, 255],
          getElevation: (d) => pointElevationMeters(d),
          lineWidthMinPixels: 1,
          stroked: true,
          updateTriggers: {
            getFillColor: [props.state.epochIndex],
            getElevation: [props.state.epochIndex],
            getLineColor: [selectedId],
          },
          onHover: handleHover,
          onClick: handleClick,
        })
      );
    } else {
      layers.push(
        new ScatterplotLayer({
          id: "insar-scatterers",
          data: pointFeatures,
          pickable: true,
          radiusUnits: "pixels",
          getPosition: (d) => d.geometry.coordinates,
          getRadius: (d) => {
            if (selectedId && d.properties?.point_id === selectedId) return 10;
            return d.properties?.velocity_mm_yr <= -10 ? 7.5 : 5.5;
          },
          getFillColor: (d) => velocityToColor(d),
          getLineColor: (d) =>
            selectedId && d.properties?.point_id === selectedId
              ? [243, 244, 246, 255]
              : [9, 13, 22, 255],
          lineWidthMinPixels: 1.5,
          stroked: true,
          updateTriggers: {
            getFillColor: [props.state.epochIndex],
            getRadius: [selectedId],
            getLineColor: [selectedId],
          },
          onHover: handleHover,
          onClick: handleClick,
        })
      );
    }
  }

  deckOverlay.setProps({ layers });
}

function fitToFeatures(features) {
  if (!map || !features || features.length === 0) return;
  const bounds = new maplibregl.LngLatBounds();
  for (const feat of features) {
    if (!feat.geometry) continue;
    const { type, coordinates } = feat.geometry;
    if (type === "Point") bounds.extend(coordinates);
    else if (type === "Polygon") {
      for (const ring of coordinates) for (const pt of ring) bounds.extend(pt);
    } else if (type === "MultiPolygon") {
      for (const poly of coordinates) {
        for (const ring of poly) for (const pt of ring) bounds.extend(pt);
      }
    }
  }
  if (!bounds.isEmpty()) map.fitBounds(bounds, { padding: 70, maxZoom: 14, duration: 700 });
}

async function applyCogOverlay(overlay) {
  if (!map || !overlay?.tilesUrl) return;
  const sourceId = "titiler-cog-source";
  const layerId = "titiler-cog-layer";
  if (map.getLayer(layerId)) map.removeLayer(layerId);
  if (map.getSource(sourceId)) map.removeSource(sourceId);
  if (!props.state.layers.cogOverlay) return;

  // Probe TiTiler reachability via FastAPI so MapLibre never floods console when TiTiler is offline.
  try {
    const apiBase = props.state.apiBase.replace(/\/+$/, "");
    const statusRes = await fetch(`${apiBase}/lake/titiler-status`);
    if (statusRes.ok) {
      const statusData = await statusRes.json();
      if (!statusData.available) {
        props.state.cogStatus = "TiTiler Offline";
        return;
      }
    }
  } catch {
    // Proceed if probe fails unexpectedly.
  }

  props.state.cogStatus = "Loaded";
  map.addSource(sourceId, { type: "raster", tiles: [overlay.tilesUrl], tileSize: 256 });
  map.addLayer({
    id: layerId,
    type: "raster",
    source: sourceId,
    paint: { "raster-opacity": Number(props.state.cogOpacity) },
  });
  activeCogLayerId = layerId;
  if (Array.isArray(overlay.bounds) && overlay.bounds.length === 4) {
    map.fitBounds(
      [
        [overlay.bounds[0], overlay.bounds[1]],
        [overlay.bounds[2], overlay.bounds[3]],
      ],
      { padding: 50, duration: 700 }
    );
  }
}

function toggleDraw() {
  drawingTransect.value = false;
  drawing.value = !drawing.value;
  if (!map) return;
  map.getCanvas().style.cursor = drawing.value ? "crosshair" : "";
  if (drawing.value) map.dragPan.disable();
  else map.dragPan.enable();
}

function toggleTransect() {
  drawing.value = false;
  drawingTransect.value = !drawingTransect.value;
  if (!map) return;
  map.getCanvas().style.cursor = drawingTransect.value ? "crosshair" : "";
  if (drawingTransect.value) map.dragPan.disable();
  else map.dragPan.enable();
}

function togglePlayEpochs() {
  if (playing.value) {
    playing.value = false;
    if (playTimer) clearInterval(playTimer);
    return;
  }
  if (maxEpoch.value <= 0) return;
  playing.value = true;
  if (props.state.epochIndex < 0) props.state.epochIndex = 0;
  playTimer = setInterval(() => {
    props.state.epochIndex =
      props.state.epochIndex >= maxEpoch.value ? 0 : props.state.epochIndex + 1;
  }, 450);
}

function applyTerrainState() {
  if (!map) return;
  if (!props.state.terrain3d) {
    map.setTerrain(null);
    return;
  }
  const sourceId = "terrain-dem";
  if (!map.getSource(sourceId)) {
    const apiBase = props.state.apiBase.replace(/\/+$/, "");
    const tilesUrl =
      props.state.basemapMode === "airgapped"
        ? `${apiBase}/basemap/terrain/{z}/{x}/{y}.png`
        : "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png";
    map.addSource(sourceId, {
      type: "raster-dem",
      encoding: "terrarium",
      tiles: [tilesUrl],
      tileSize: 256,
      maxzoom: 14,
    });
  }
  map.setTerrain({ source: sourceId, exaggeration: 1.4 });
}

function toggle3D() {
  props.state.terrain3d = !props.state.terrain3d;
  if (map) {
    applyTerrainState();
    map.easeTo({
      pitch: props.state.terrain3d ? 55 : 0,
      bearing: props.state.terrain3d ? -18 : 0,
      duration: 500,
    });
  }
  renderDeckLayers();
}

function onFileChange(e) {
  const file = e.target.files?.[0];
  if (file) emit("upload-assets", file);
  e.target.value = "";
}

watch(
  () => props.state.basemapMode,
  () => {
    if (map) {
      map.setStyle(getActiveBasemapStyle());
      map.once("styledata", () => {
        applyTerrainState();
        if (props.state.cogOverlay) applyCogOverlay(props.state.cogOverlay);
      });
    }
  }
);

watch(
  () => props.state.features,
  (feats) => {
    renderDeckLayers();
    fitToFeatures(feats);
  },
  { deep: true }
);

watch(
  () => props.state.fitTarget.nonce,
  () => {
    fitToFeatures(props.state.fitTarget.features || props.state.features);
  }
);

watch(
  () => [
    props.state.aoiBbox,
    props.state.epochIndex,
    props.state.transectLine,
    props.state.layers.psPoints,
    props.state.layers.assets,
    props.state.selectedPoint?.point_id,
  ],
  () => renderDeckLayers(),
  { deep: true }
);

watch(
  () => props.state.cogOpacity,
  (val) => {
    if (map && activeCogLayerId && map.getLayer(activeCogLayerId)) {
      map.setPaintProperty(activeCogLayerId, "raster-opacity", Number(val));
    }
  }
);

watch(
  () => [props.state.cogOverlay, props.state.layers.cogOverlay],
  ([overlay, visible]) => {
    if (!map) return;
    if (!visible) {
      if (activeCogLayerId && map.getLayer(activeCogLayerId)) {
        map.setLayoutProperty(activeCogLayerId, "visibility", "none");
      }
      return;
    }
    if (activeCogLayerId && map.getLayer(activeCogLayerId)) {
      map.setLayoutProperty(activeCogLayerId, "visibility", "visible");
    }
    if (overlay?.tilesUrl) applyCogOverlay(overlay);
  }
);

function finishInteractiveDrag() {
  if (!drawStart) return;
  const wasTransect = drawingTransect.value;
  drawStart = null;
  drawing.value = false;
  drawingTransect.value = false;
  if (map) {
    map.getCanvas().style.cursor = "";
    map.dragPan.enable();
  }
  if (wasTransect && Array.isArray(props.state.transectLine) && props.state.transectLine.length === 2) {
    const [a, b] = props.state.transectLine;
    const distDeg = Math.hypot(a[0] - b[0], a[1] - b[1]);
    if (distDeg > 0.0002) {
      emit("extract-transect", props.state.transectLine);
    } else {
      props.state.transectLine = null;
    }
  }
}

onMounted(() => {
  map = new maplibregl.Map({
    container: mapContainer.value,
    style: getActiveBasemapStyle(),
    center: [78.48, 30.38],
    zoom: 12,
    attributionControl: false,
  });
  deckOverlay = new MapboxOverlay({ interleaved: false, layers: [] });
  map.addControl(deckOverlay);
  map.addControl(new maplibregl.NavigationControl(), "top-right");
  map.addControl(new maplibregl.AttributionControl({ compact: true }), "top-right");

  map.on("mousedown", (e) => {
    if (drawing.value || drawingTransect.value) drawStart = e.lngLat;
  });
  map.on("mousemove", (e) => {
    if (!drawStart) return;
    if (drawing.value) {
      const minLon = Math.min(drawStart.lng, e.lngLat.lng);
      const minLat = Math.min(drawStart.lat, e.lngLat.lat);
      const maxLon = Math.max(drawStart.lng, e.lngLat.lng);
      const maxLat = Math.max(drawStart.lat, e.lngLat.lat);
      if (maxLon > minLon && maxLat > minLat) {
        props.state.aoiBbox = [minLon, minLat, maxLon, maxLat];
      }
    } else if (drawingTransect.value) {
      props.state.transectLine = [
        [drawStart.lng, drawStart.lat],
        [e.lngLat.lng, e.lngLat.lat],
      ];
    }
  });
  map.on("mouseup", finishInteractiveDrag);
  window.addEventListener("mouseup", finishInteractiveDrag);
  map.on("load", () => {
    applyTerrainState();
    renderDeckLayers();
  });
});

onBeforeUnmount(() => {
  window.removeEventListener("mouseup", finishInteractiveDrag);
  if (playTimer) clearInterval(playTimer);
  if (deckOverlay && typeof deckOverlay.finalize === "function") {
    deckOverlay.finalize();
  }
  if (map) map.remove();
});
</script>

<template>
  <main id="map-wrap">
    <!-- TOP-LEFT FLOATING MAP HUD BAR -->
    <div class="hud-bar">
      <!-- Group 1: Data & Discovery -->
      <div class="hud-group">
        <span class="hud-group-label">Data</span>
        <button type="button" class="hud-btn" @click="emit('load-lake')">
          <AppIcon name="database" :size="13" class="text-primary" />
          <span>Load Demo Lake</span>
        </button>
        <button type="button" class="hud-btn" @click="emit('search-stac')">
          <AppIcon name="satellite_alt" :size="13" class="text-primary" />
          <span>Search STAC</span>
        </button>
        <label class="hud-btn">
          <AppIcon name="upload_file" :size="13" class="text-primary" />
          <span>Upload Assets</span>
          <input
            type="file"
            accept=".geojson,.json,.zip,.kml,.gpkg"
            style="display: none"
            @change="onFileChange"
          />
        </label>
      </div>

      <!-- Group 2: Physics & GeoAI -->
      <div class="hud-group">
        <span class="hud-group-label">Physics</span>
        <button type="button" class="hud-btn" :class="{ active: drawing }" @click="toggleDraw">
          <AppIcon name="polyline" :size="13" class="text-primary" />
          <span>Draw AOI</span>
        </button>
        <select v-model="state.insarMode" class="hud-select" title="InSAR Inversion Mode">
          <option value="sbas">SBAS</option>
          <option value="ps">PS-InSAR</option>
          <option value="hybrid_ps_sbas">Hybrid</option>
        </select>
        <label class="hud-check" title="Tropospheric Delay Atmospheric Removal">
          <input v-model="state.applyTdad" type="checkbox" style="margin: 0; accent-color: #38bdf8" />
          <span>TDAD</span>
        </label>
        <button type="button" class="hud-btn hud-accent" @click="emit('run-insar')">
          <AppIcon name="play_arrow" :size="13" class="text-primary" />
          <span>Run {{ state.insarMode.toUpperCase() }}{{ state.applyTdad ? " + TDAD" : "" }}</span>
        </button>
        <button type="button" class="hud-btn" @click="emit('run-ccd')">
          <AppIcon name="waves" :size="13" class="text-primary" />
          <span>SAR Coherence / CCD</span>
        </button>
        <button type="button" class="hud-btn" @click="emit('watch-aoi')">
          <AppIcon name="visibility" :size="13" class="text-warning" />
          <span>Watch AOI</span>
        </button>
      </div>

      <!-- Group 3: Analysis & Workstation -->
      <div class="hud-group">
        <button type="button" class="hud-btn" :class="{ active: drawingTransect }" @click="toggleTransect">
          <AppIcon name="show_chart" :size="13" class="text-warning" />
          <span>Draw Transect</span>
        </button>
        <button type="button" class="hud-btn" :class="{ active: showSwipe }" @click="showSwipe = !showSwipe">
          <AppIcon name="splitscreen" :size="13" class="text-primary" />
          <span>SAR/Opt Split</span>
        </button>
        <button type="button" class="hud-btn" :class="{ active: state.terrain3d }" @click="toggle3D">
          <AppIcon name="terrain3d" :size="13" class="text-primary" />
          <span>3D Relief</span>
        </button>
        <button
          type="button"
          class="hud-btn"
          :class="{ active: workstationOpen }"
          @click="emit('toggle-workstation')"
        >
          <AppIcon name="tune" :size="13" class="text-primary" />
          <span>Workstation</span>
        </button>
      </div>
    </div>

    <!-- REAL MAPLIBRE + DECK.GL CANVAS -->
    <div ref="mapContainer" id="map"></div>

    <!-- HOVER TELEMETRY TOOLTIP -->
    <div
      v-if="tooltipInfo"
      class="tooltip"
      :style="{ left: `${tooltipInfo.x + 12}px`, top: `${tooltipInfo.y + 12}px` }"
    >
      <div class="mono" style="font-weight: 600; color: var(--primary)">
        {{ tooltipInfo.props.point_id || tooltipInfo.props.asset_name || "Spatial Feature" }}
      </div>
      <div v-if="tooltipInfo.props.velocity_mm_yr !== undefined" class="mono">
        Velocity: <b>{{ Number(tooltipInfo.props.velocity_mm_yr).toFixed(2) }} mm/yr</b>
      </div>
      <div v-if="tooltipInfo.props.coherence !== undefined" class="mono">
        Coherence: γ {{ Number(tooltipInfo.props.coherence).toFixed(2) }}
      </div>
      <div v-if="tooltipInfo.props.asset_name">Asset: {{ tooltipInfo.props.asset_name }}</div>
      <div v-if="tooltipInfo.props.point_id" style="color: var(--on-surface-variant); font-size: 10px">
        Click scatterer for PELT time-series &amp; forecast
      </div>
    </div>

    <!-- SAR VS OPTICAL SWIPE MODAL -->
    <SwipeSplitModal :visible="showSwipe" @close="showSwipe = false" />

    <!-- BOTTOM MAP HUD ROW: Legend Card (left) + Context-Aware Telemetry Drawers (right) -->
    <div class="bottom-hud-row">
      <div class="legend-stack">
        <div v-if="maxEpoch > 0" class="timelapse-pill">
          <button type="button" class="hud-btn" style="padding: 3px 7px" @click="togglePlayEpochs">
            <AppIcon :name="playing ? 'pause' : 'play_arrow'" :size="12" />
            <span>{{ playing ? "Pause" : "Play" }}</span>
          </button>
          <span>{{ state.epochIndex < 0 ? "Vel (mm/yr)" : `Epoch #${state.epochIndex + 1}` }}</span>
          <input
            v-model.number="state.epochIndex"
            type="range"
            :min="-1"
            :max="maxEpoch"
            style="width: 82px; accent-color: #38bdf8"
          />
        </div>

        <article class="legend-card">
          <div style="display: flex; align-items: center; justify-content: space-between">
            <h3 style="margin: 0; font-size: 13px; font-weight: 600">PS Velocity &amp; Layers</h3>
            <span class="mono" style="font-size: 10px; color: var(--on-surface-variant)">EPSG:4326</span>
          </div>

          <div style="display: flex; flex-direction: column; gap: 4px">
            <div class="velocity-ramp"></div>
            <div class="legend-scale">
              <span class="text-error">-25 mm/yr</span>
              <span class="text-success">0</span>
              <span class="text-primary">+10 mm/yr</span>
            </div>
          </div>

          <div class="layer-toggle-list">
            <label class="layer-row">
              <span class="layer-row-left">
                <input v-model="state.layers.psPoints" type="checkbox" style="accent-color: #38bdf8" />
                <span>PS Points</span>
              </span>
              <span class="mono" style="font-size: 10px; color: var(--on-surface-variant)">
                {{ pointCount }}
              </span>
            </label>
            <label class="layer-row">
              <span class="layer-row-left">
                <input v-model="state.layers.assets" type="checkbox" style="accent-color: #38bdf8" />
                <span>Asset Polygons</span>
              </span>
              <span class="mono text-primary" style="font-size: 10px">{{ polygonCount }}</span>
            </label>
            <label class="layer-row">
              <span class="layer-row-left">
                <input v-model="state.layers.cogOverlay" type="checkbox" style="accent-color: #38bdf8" />
                <span>TiTiler COG Overlay</span>
              </span>
              <span
                class="mono"
                :class="
                  state.cogStatus === 'Loaded'
                    ? 'text-success'
                    : state.cogStatus === 'TiTiler Offline'
                      ? 'text-warning'
                      : 'text-muted'
                "
                style="font-size: 10px"
              >
                {{ state.cogStatus }}
              </span>
            </label>
            <div style="display: flex; align-items: center; gap: 8px; padding-top: 2px">
              <span style="font-size: 10px; font-weight: 600; color: var(--on-surface-variant)">
                Opacity
              </span>
              <input
                v-model.number="state.cogOpacity"
                type="range"
                min="0"
                max="1"
                step="0.05"
                class="range-thin"
              />
              <span class="mono" style="font-size: 10px; width: 32px; text-align: right">
                {{ Math.round(state.cogOpacity * 100) }}%
              </span>
            </div>
          </div>
        </article>
      </div>

      <!-- SLOT: Tabbed Time-Series / Transect Telemetry Drawer -->
      <slot name="telemetry" />
    </div>

    <!-- SLOT: Analyst Workstation Slide-Over Drawer -->
    <slot name="workstation" />
  </main>
</template>
