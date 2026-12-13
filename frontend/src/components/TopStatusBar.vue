<script setup>
import { computed, ref } from "vue";
import AppIcon from "./AppIcon.vue";

const props = defineProps({
  state: { type: Object, required: true },
});

const emit = defineEmits(["set-basemap", "load-dataset", "export-pdf", "refresh-status"]);

const showDatasetMenu = ref(false);
const showAuthMenu = ref(false);

const formattedAoiCompact = computed(() => {
  const [minLon, minLat, maxLon, maxLat] = props.state.aoiBbox.map((v) => Number(v).toFixed(2));
  return `${minLon},${minLat}→${maxLon},${maxLat}`;
});

const formattedAoiFull = computed(() => {
  const [minLon, minLat, maxLon, maxLat] = props.state.aoiBbox.map((v) => Number(v).toFixed(4));
  return `${minLon}, ${minLat} -> ${maxLon}, ${maxLat}`;
});

const pointCount = computed(() =>
  props.state.features.filter((f) => f?.geometry?.type === "Point").length
);

const systemHealthy = computed(
  () => props.state.systemStatus.apiHealthy && props.state.systemStatus.workerReady
);

function selectDataset(name) {
  showDatasetMenu.value = false;
  emit("load-dataset", name);
}

function applyAuth() {
  emit("refresh-status");
  showAuthMenu.value = false;
}
</script>

<template>
  <header class="topbar">
    <!-- Left: Logo Badge, Product Title, Stack Pill -->
    <div class="topbar-group">
      <div class="logo-badge">
        <AppIcon name="radar" :size="16" />
      </div>
      <h1 class="app-title">All-Weather SAR + InSAR Copilot</h1>
      <span class="stack-pill">STAC · COG · GeoParquet · MCP</span>
    </div>

    <!-- Center: Active AOI Pill & Clickable Dataset Switcher -->
    <div class="topbar-group topbar-center">
      <div class="telemetry-pill aoi-pill" :title="`AOI (EPSG:4326): ${formattedAoiFull}`">
        <AppIcon name="crop_free" :size="12" class="text-primary" />
        <span>{{ formattedAoiCompact }}</span>
      </div>

      <div class="telemetry-pill clickable" @click="showDatasetMenu = !showDatasetMenu">
        <span class="status-dot dot-success"></span>
        <span class="dataset-label">
          {{ state.lastDataset }} ·
          {{ pointCount > 0 ? `${pointCount} pts` : `${state.features.length} feats` }}
        </span>
        <AppIcon name="expand_more" :size="12" class="text-muted" />

        <div v-if="showDatasetMenu" class="popover-menu" @click.stop>
          <div style="font-size: 10px; font-weight: 600; color: var(--on-surface-variant)">
            DATA LAKE GEOPARQUETS
          </div>
          <div v-if="!state.catalog.parquets?.length" style="font-size: 11px; color: var(--on-surface-muted)">
            Click "Load Demo Lake" or "Workstation" to populate catalog.
          </div>
          <button
            v-for="pq in state.catalog.parquets"
            :key="pq.name"
            type="button"
            class="catalog-item"
            :class="{ active: pq.name === state.lastDataset }"
            @click="selectDataset(pq.name)"
          >
            <span>{{ pq.name }}</span>
            <span class="text-success">{{ pq.row_count }} rows</span>
          </button>
        </div>
      </div>
    </div>

    <!-- Right: Segmented Basemap Toggle, Readiness Pills, Auth Config, Export PDF -->
    <div class="topbar-group topbar-right">
      <div class="segmented-toggle" role="group" aria-label="Basemap mode">
        <button
          type="button"
          class="seg-btn"
          :class="{ active: state.basemapMode === 'airgapped' }"
          @click="emit('set-basemap', 'airgapped')"
        >
          Air-Gapped
        </button>
        <button
          type="button"
          class="seg-btn"
          :class="{ active: state.basemapMode === 'cartodark' }"
          @click="emit('set-basemap', 'cartodark')"
        >
          CARTO Dark
        </button>
      </div>

      <span
        class="badge-pill"
        :class="systemHealthy ? 'badge-success' : 'badge-warning'"
        :title="`API: ${state.systemStatus.apiHealthy ? 'OK' : 'Offline'} | Worker: ${state.systemStatus.workerReady ? 'Ready' : 'Checking'}`"
      >
        <span class="status-dot" :class="systemHealthy ? 'dot-success' : 'dot-warning'"></span>
        <span>{{ systemHealthy ? "System Ready" : "API Offline" }}</span>
      </span>

      <span class="badge-pill badge-primary">
        <span class="status-dot dot-primary"></span>
        <span>{{ state.systemStatus.geoaiLabel }}</span>
      </span>

      <div class="telemetry-pill clickable" @click="showAuthMenu = !showAuthMenu" title="Endpoint & Auth Config">
        <AppIcon name="shield_person" :size="12" class="text-muted" />
        <span>{{ state.apiKey ? "Token Set" : state.systemStatus.tenantRole }}</span>

        <form v-if="showAuthMenu" class="popover-menu" @click.stop @submit.prevent="applyAuth">
          <div style="font-size: 10px; font-weight: 600; color: var(--on-surface-variant)">
            CONNECTION &amp; AUTHENTICATION
          </div>
          <label for="cfg-api-base" style="font-size: 10px; color: var(--on-surface-variant)">
            API Base URL
            <input
              id="cfg-api-base"
              v-model="state.apiBase"
              name="api_base"
              autocomplete="url"
              class="dark-input"
              style="margin-top: 3px"
            />
          </label>
          <label for="cfg-api-key" style="font-size: 10px; color: var(--on-surface-variant)">
            API Key or JWT Bearer
            <input
              id="cfg-api-key"
              v-model="state.apiKey"
              name="api_key"
              type="password"
              autocomplete="current-password"
              placeholder="Optional X-API-Key / Bearer"
              class="dark-input"
              style="margin-top: 3px"
            />
          </label>
          <div style="display: flex; justify-content: flex-end; gap: 6px; margin-top: 2px">
            <button type="submit" class="hud-btn">Apply &amp; Recheck</button>
          </div>
        </form>
      </div>

      <button type="button" class="btn-primary-cta" @click="emit('export-pdf')">
        <AppIcon name="picture_as_pdf" :size="13" />
        <span>Export PDF</span>
      </button>
    </div>
  </header>
</template>
