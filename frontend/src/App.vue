<script setup>
import { onMounted, ref } from "vue";
import TopStatusBar from "./components/TopStatusBar.vue";
import MapViewport from "./components/MapViewport.vue";
import TelemetryDrawer from "./components/TelemetryDrawer.vue";
import WorkstationPanel from "./components/WorkstationPanel.vue";
import CopilotSidebar from "./components/CopilotSidebar.vue";
import { useSarApi } from "./composables/useSarApi";

const showWorkstation = ref(false);

const {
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
} = useSarApi();

onMounted(() => {
  initApp();
});

function toggleWorkstation() {
  showWorkstation.value = !showWorkstation.value;
  if (showWorkstation.value) {
    fetchCatalog();
    refreshWatchlists();
  }
}

function loadCog(cogItem) {
  if (cogItem?.tiles_url) {
    state.cogOverlay = { tilesUrl: cogItem.tiles_url, bounds: cogItem.bounds };
    state.layers.cogOverlay = true;
  }
}
</script>

<template>
  <!-- 1. Top Slim Status Bar -->
  <TopStatusBar
    :state="state"
    @set-basemap="setBasemapMode"
    @load-dataset="loadDataset"
    @export-pdf="downloadBriefingPdf"
    @refresh-status="initApp"
  />

  <!-- Main 3-Region Workspace -->
  <div class="command-body">
    <!-- 2. Primary Geospatial Map Canvas + Floating HUD & Overlays -->
    <MapViewport
      :state="state"
      :workstation-open="showWorkstation"
      @load-lake="loadDemoLake"
      @run-insar="runSbasOnAoi"
      @search-stac="searchStacAoi"
      @run-ccd="askCopilot('Query critical subsidence alerts and check AOI SAR coherence risk')"
      @watch-aoi="watchCurrentAoi"
      @toggle-workstation="toggleWorkstation"
      @extract-transect="extractTransect"
      @select-point="fetchPointForecast"
      @upload-assets="uploadAssetsFile"
    >
      <template #telemetry>
        <TelemetryDrawer
          v-model:active-tab="state.activeTelemetryTab"
          :point="state.selectedPoint"
          :forecast="state.selectedForecast"
          :profile="state.transectProfile"
          @close-point="state.selectedPoint = null; state.selectedForecast = null"
          @close-transect="state.transectProfile = null; state.transectLine = null"
        />
      </template>

      <template #workstation>
        <WorkstationPanel
          :visible="showWorkstation"
          :state="state"
          @close="showWorkstation = false"
          @refresh-catalog="fetchCatalog"
          @load-dataset="loadDataset"
          @load-cog="loadCog"
          @export-format="exportDatasetFormat"
          @plan-visibility="planVisibilityOnAoi"
          @run-thermal="runThermalSeparation"
          @refresh-watchlists="refreshWatchlists"
          @run-watchlist="triggerWatchlist"
          @delete-watchlist="deleteWatchlist"
        />
      </template>
    </MapViewport>

    <!-- 3. Right Agentic Copilot Sidebar -->
    <CopilotSidebar
      :state="state"
      @ask="askCopilot"
      @zoom-alerts="zoomMapToFeatures"
    />
  </div>
</template>
