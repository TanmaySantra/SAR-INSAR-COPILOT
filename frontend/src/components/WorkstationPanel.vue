<script setup>
import AppIcon from "./AppIcon.vue";

defineProps({
  visible: { type: Boolean, default: false },
  state: { type: Object, required: true },
});

const emit = defineEmits([
  "close",
  "refresh-catalog",
  "load-dataset",
  "load-cog",
  "export-format",
  "plan-visibility",
  "run-thermal",
  "refresh-watchlists",
  "run-watchlist",
  "delete-watchlist",
]);
</script>

<template>
  <aside v-if="visible" class="workstation-drawer" aria-label="Analyst Workstation">
    <header
      style="
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 10px;
        border-bottom: 1px solid var(--outline-variant);
      "
    >
      <div style="display: flex; align-items: center; gap: 8px">
        <AppIcon name="tune" :size="17" class="text-primary" />
        <h2 style="margin: 0; font-size: 14px; font-weight: 600">Analyst Workstation</h2>
      </div>
      <button type="button" class="icon-btn" style="width: 26px; height: 26px" @click="emit('close')">
        <AppIcon name="close" :size="14" />
      </button>
    </header>

    <!-- Card 1: Data Lake Catalog -->
    <article class="ws-card">
      <div class="ws-card-header">
        <h3 class="ws-card-title">Data Lake Catalog</h3>
        <div style="display: flex; align-items: center; gap: 6px">
          <span class="mono text-muted" style="font-size: 10px">GeoParquet &amp; COG</span>
          <button type="button" class="hud-btn" style="padding: 2px 6px" @click="emit('refresh-catalog')">
            <AppIcon name="refresh" :size="12" />
          </button>
        </div>
      </div>

      <div style="display: flex; flex-direction: column; gap: 5px; max-height: 150px; overflow-y: auto">
        <button
          v-for="pq in state.catalog.parquets"
          :key="pq.name"
          type="button"
          class="catalog-item"
          :class="{ active: pq.name === state.lastDataset }"
          @click="emit('load-dataset', pq.name)"
        >
          <span>{{ pq.name }}</span>
          <span class="text-success">{{ pq.row_count }} rows</span>
        </button>
        <button
          v-for="cg in state.catalog.cogs"
          :key="cg.name"
          type="button"
          class="catalog-item"
          @click="emit('load-cog', cg)"
        >
          <span class="text-primary">{{ cg.name }}</span>
          <span class="text-primary">COG Overlay</span>
        </button>
        <div
          v-if="!state.catalog.parquets?.length && !state.catalog.cogs?.length"
          class="mono text-muted"
          style="font-size: 11px"
        >
          No catalog items yet. Click "Load Demo Lake" to seed data.
        </div>
      </div>
    </article>

    <!-- Card 2: Orbit Visibility & Thermal Separation -->
    <article class="ws-card">
      <div class="ws-card-header">
        <h3 class="ws-card-title">Orbit Visibility &amp; Structural Separation</h3>
      </div>

      <div class="metrics-grid-2">
        <div class="metric-tile">
          <div class="metric-tile-label">Ascending Clear-Sky</div>
          <div class="metric-tile-val text-success">
            {{ state.visibilityReport ? `${state.visibilityReport.ascending?.clear_pct}%` : "—" }}
          </div>
        </div>
        <div class="metric-tile">
          <div class="metric-tile-label">Descending Clear-Sky</div>
          <div class="metric-tile-val text-primary">
            {{ state.visibilityReport ? `${state.visibilityReport.descending?.clear_pct}%` : "—" }}
          </div>
        </div>
        <div class="metric-tile">
          <div class="metric-tile-label">Peak Structural</div>
          <div class="metric-tile-val text-error">
            {{
              state.thermalSummary
                ? `${state.thermalSummary.structural_velocity_mm_yr} mm/yr`
                : "—"
            }}
          </div>
        </div>
        <div class="metric-tile">
          <div class="metric-tile-label">Thermal Sensitivity</div>
          <div class="metric-tile-val text-warning">
            {{
              state.thermalSummary
                ? `${state.thermalSummary.thermal_sensitivity_mm_per_c} mm/°C`
                : "—"
            }}
          </div>
        </div>
      </div>

      <div
        v-if="state.visibilityReport"
        class="mono text-muted"
        style="font-size: 10.5px"
      >
        Recommended Pass: <b class="text-primary">{{ state.visibilityReport.recommended_orbit }}</b>
      </div>

      <div
        style="
          display: flex;
          gap: 6px;
          padding-top: 6px;
          border-top: 1px solid var(--outline-variant);
        "
      >
        <button type="button" class="hud-btn" @click="emit('plan-visibility')">
          Plan Visibility
        </button>
        <button type="button" class="hud-btn" @click="emit('run-thermal')">
          Thermal Separation
        </button>
      </div>
    </article>

    <!-- Card 3: CAD / GIS Multi-Format Export -->
    <article class="ws-card">
      <div class="ws-card-header">
        <h3 class="ws-card-title">CAD / GIS Multi-Format Export</h3>
        <span class="mono text-muted" style="font-size: 10px">{{ state.lastDataset }}</span>
      </div>
      <div style="display: flex; flex-wrap: wrap; gap: 5px">
        <button type="button" class="hud-btn mono" @click="emit('export-format', 'dxf')">
          AutoCAD DXF
        </button>
        <button type="button" class="hud-btn mono" @click="emit('export-format', 'gpkg')">
          GeoPackage
        </button>
        <button type="button" class="hud-btn mono" @click="emit('export-format', 'shapefile_zip')">
          Shapefile ZIP
        </button>
        <button type="button" class="hud-btn mono" @click="emit('export-format', 'geojson')">
          GeoJSON
        </button>
        <button type="button" class="hud-btn mono" @click="emit('export-format', 'csv')">
          CSV
        </button>
      </div>
    </article>

    <!-- Card 4: Active AOI Watchlists -->
    <article class="ws-card">
      <div class="ws-card-header">
        <h3 class="ws-card-title">Active AOI Watchlists ({{ state.watchlists.length }})</h3>
        <button type="button" class="hud-btn" style="padding: 2px 6px" @click="emit('refresh-watchlists')">
          <AppIcon name="refresh" :size="12" />
        </button>
      </div>

      <div style="display: flex; flex-direction: column; gap: 6px">
        <div
          v-for="wl in state.watchlists"
          :key="wl.watchlist_id"
          style="
            padding: 7px 9px;
            border-radius: 4px;
            background: var(--surface-container);
            border: 1px solid var(--outline-variant);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
          "
        >
          <div style="min-width: 0">
            <div style="font-size: 12px; font-weight: 500; color: var(--on-surface)">
              {{ wl.aoi_name }}
            </div>
            <div class="mono text-muted" style="font-size: 10px">
              {{ wl.revisit_days }}d revisit · active={{ wl.active }}
            </div>
          </div>
          <div style="display: flex; align-items: center; gap: 4px; flex-shrink: 0">
            <button
              type="button"
              class="badge-pill badge-primary"
              style="cursor: pointer"
              @click="emit('run-watchlist', wl.watchlist_id)"
            >
              Run Now
            </button>
            <button
              type="button"
              class="icon-btn"
              style="width: 24px; height: 24px"
              title="Delete watchlist"
              @click="emit('delete-watchlist', wl.watchlist_id)"
            >
              <AppIcon name="delete" :size="13" />
            </button>
          </div>
        </div>
        <div v-if="!state.watchlists.length" class="mono text-muted" style="font-size: 11px">
          No active watchlists. Click "Watch AOI" in the map HUD to register one.
        </div>
      </div>
    </article>
  </aside>
</template>
