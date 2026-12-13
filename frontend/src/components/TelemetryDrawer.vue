<script setup>
import { computed } from "vue";
import AppIcon from "./AppIcon.vue";

const props = defineProps({
  point: { type: Object, default: null },
  forecast: { type: Object, default: null },
  profile: { type: Object, default: null },
  activeTab: { type: String, default: "timeseries" },
});

const emit = defineEmits(["update:activeTab", "close-point", "close-transect"]);

const currentTab = computed(() => {
  if (props.activeTab === "transect" && props.profile) return "transect";
  if (props.point) return "timeseries";
  if (props.profile) return "transect";
  return "timeseries";
});

const severity = computed(() => {
  const vel = Number(props.point?.velocity_mm_yr ?? 0);
  if (vel <= -10.0) return { label: "CRITICAL", cls: "badge-error" };
  if (vel <= -3.0) return { label: "WARNING", cls: "badge-warning" };
  return { label: "STABLE", cls: "badge-success" };
});

const series = computed(() => {
  if (!props.point) return [];
  if (Array.isArray(props.point.displacement_series_mm)) {
    return props.point.displacement_series_mm.map(Number);
  }
  const vel = Number(props.point.velocity_mm_yr ?? -8.0);
  return Array.from({ length: 10 }, (_, i) => Number(((vel * i * 12) / 365.25).toFixed(2)));
});

const changepoints = computed(() =>
  Array.isArray(props.point?.changepoints) ? props.point.changepoints : []
);

const tsGeometry = computed(() => {
  const vals = series.value;
  const fcVals = Array.isArray(props.forecast?.predicted_mm)
    ? props.forecast.predicted_mm.map(Number)
    : [];
  const combinedVals = [...vals, ...fcVals];
  const totalCount = combinedVals.length;
  const w = 600;
  const h = 132;
  const padL = 38;
  const padR = 16;
  const padY = 18;
  const minY = Math.min(...combinedVals, -1);
  const maxY = Math.max(...combinedVals, 1);
  const spanY = Math.max(maxY - minY, 1);

  const toXY = (v, idx) => {
    const x = padL + (idx / Math.max(1, totalCount - 1)) * (w - padL - padR);
    const y = h - padY - ((v - minY) / spanY) * (h - 2 * padY);
    return { x: Number(x.toFixed(1)), y: Number(y.toFixed(1)) };
  };

  const coords = vals.map((v, idx) => toXY(v, idx));
  const pathD = coords.map((pt, i) => `${i === 0 ? "M" : "L"}${pt.x},${pt.y}`).join(" ");

  let forecastPathD = "";
  let forecastStartX = null;
  if (fcVals.length > 0 && coords.length > 0) {
    const anchor = coords[coords.length - 1];
    forecastStartX = anchor.x;
    const fcCoords = fcVals.map((v, i) => toXY(v, vals.length + i));
    forecastPathD = [anchor, ...fcCoords]
      .map((pt, i) => `${i === 0 ? "M" : "L"}${pt.x},${pt.y}`)
      .join(" ");
  }

  const cpX = changepoints.value.map((idx) =>
    Number((padL + (idx / Math.max(1, totalCount - 1)) * (w - padL - padR)).toFixed(1))
  );

  return { coords, pathD, forecastPathD, forecastStartX, cpX, minY, maxY, padL, padR, padY, w, h };
});

const transectGeometry = computed(() => {
  const samples = props.profile?.samples || [];
  const w = 600;
  const h = 132;
  const padL = 42;
  const padR = 18;
  const padY = 18;
  if (samples.length === 0) {
    return { w, h, padL, padR, padY, velPath: "", elevPath: "", points: [], minV: -10, maxV: 0 };
  }
  const maxD = Math.max(...samples.map((s) => Number(s.distance_m)), 1);
  const vels = samples.map((s) => Number(s.velocity_mm_yr));
  const minV = Math.min(...vels, -5);
  const maxV = Math.max(...vels, 2);
  const spanV = Math.max(maxV - minV, 1);

  const elevs = samples.map((s) => Number(s.elevation_m));
  const minE = Math.min(...elevs);
  const maxE = Math.max(...elevs);
  const spanE = Math.max(maxE - minE, 1);

  const pts = samples.map((s) => {
    const x = padL + (Number(s.distance_m) / maxD) * (w - padL - padR);
    const yV = h - padY - ((Number(s.velocity_mm_yr) - minV) / spanV) * (h - 2 * padY);
    const yE = h - padY - ((Number(s.elevation_m) - minE) / spanE) * ((h - 2 * padY) * 0.55);
    return {
      x: Number(x.toFixed(1)),
      yV: Number(yV.toFixed(1)),
      yE: Number(yE.toFixed(1)),
      id: s.point_id,
    };
  });

  const velPath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x},${p.yV}`).join(" ");
  const elevPath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x},${p.yE}`).join(" ");
  return { w, h, padL, padR, padY, velPath, elevPath, points: pts, minV, maxV };
});

function closeCurrent() {
  if (currentTab.value === "transect") emit("close-transect");
  else emit("close-point");
}
</script>

<template>
  <section v-if="point || profile" class="telemetry-card">
    <div class="telemetry-header">
      <div class="drawer-tabs">
        <button
          v-if="point"
          type="button"
          class="drawer-tab"
          :class="{ active: currentTab === 'timeseries' }"
          @click="emit('update:activeTab', 'timeseries')"
        >
          Point Time-Series &amp; Forecast
        </button>
        <button
          v-if="profile"
          type="button"
          class="drawer-tab"
          :class="{ active: currentTab === 'transect' }"
          @click="emit('update:activeTab', 'transect')"
        >
          Spatial Transect ({{ profile.length_m }} m)
        </button>
      </div>

      <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
        <template v-if="currentTab === 'timeseries' && point">
          <span class="mono" style="font-size: 11px; font-weight: 600">
            {{ point.point_id || "Scatterer" }}
          </span>
          <span class="badge-pill" :class="severity.cls">{{ severity.label }}</span>
          <span class="mono text-error" style="font-size: 10.5px">
            {{ Number(point.velocity_mm_yr ?? 0).toFixed(1) }} mm/yr
          </span>
          <span v-if="point.acceleration_mm_yr2 !== undefined" class="mono text-warning" style="font-size: 10.5px">
            {{ Number(point.acceleration_mm_yr2).toFixed(1) }} mm/yr²
          </span>
          <span v-if="point.coherence !== undefined" class="mono text-success" style="font-size: 10.5px">
            γ {{ Number(point.coherence).toFixed(2) }}
          </span>
        </template>
        <template v-else-if="currentTab === 'transect' && profile">
          <span class="mono text-primary" style="font-size: 10.5px">
            {{ profile.sample_count }} samples
          </span>
        </template>

        <button
          type="button"
          class="icon-btn"
          style="width: 24px; height: 24px"
          title="Close telemetry drawer"
          @click="closeCurrent"
        >
          <AppIcon name="close" :size="13" />
        </button>
      </div>
    </div>

    <!-- DRAWER A: Time-Series + PELT + PEW/AEW Forecast -->
    <div v-if="currentTab === 'timeseries' && point" style="display: flex; flex-direction: column; gap: 6px">
      <div class="chart-frame">
        <svg class="ts-chart" :viewBox="`0 0 ${tsGeometry.w} ${tsGeometry.h}`">
          <line
            :x1="tsGeometry.padL"
            :y1="tsGeometry.padY"
            :x2="tsGeometry.w - tsGeometry.padR"
            :y2="tsGeometry.padY"
            stroke="#1F2937"
          />
          <line
            :x1="tsGeometry.padL"
            :y1="tsGeometry.h / 2"
            :x2="tsGeometry.w - tsGeometry.padR"
            :y2="tsGeometry.h / 2"
            stroke="#1F2937"
            stroke-dasharray="2 3"
          />
          <line
            :x1="tsGeometry.padL"
            :y1="tsGeometry.h - tsGeometry.padY"
            :x2="tsGeometry.w - tsGeometry.padR"
            :y2="tsGeometry.h - tsGeometry.padY"
            stroke="#1F2937"
          />

          <text x="4" :y="tsGeometry.padY + 4" fill="#6B7280" font-family="JetBrains Mono" font-size="9">
            {{ tsGeometry.maxY.toFixed(1) }}
          </text>
          <text x="4" :y="tsGeometry.h - tsGeometry.padY" fill="#6B7280" font-family="JetBrains Mono" font-size="9">
            {{ tsGeometry.minY.toFixed(1) }}
          </text>

          <rect
            v-if="tsGeometry.forecastStartX !== null"
            :x="tsGeometry.forecastStartX"
            :y="tsGeometry.padY"
            :width="Math.max(0, tsGeometry.w - tsGeometry.padR - tsGeometry.forecastStartX)"
            :height="tsGeometry.h - 2 * tsGeometry.padY"
            fill="#EF4444"
            fill-opacity="0.08"
          />

          <line
            v-for="(x, idx) in tsGeometry.cpX"
            :key="`cp-${idx}`"
            :x1="x"
            :y1="tsGeometry.padY"
            :x2="x"
            :y2="tsGeometry.h - tsGeometry.padY"
            stroke="#F59E0B"
            stroke-dasharray="4 3"
            stroke-width="1.4"
          />

          <path :d="tsGeometry.pathD" fill="none" stroke="#38BDF8" stroke-width="2" />
          <path
            v-if="tsGeometry.forecastPathD"
            :d="tsGeometry.forecastPathD"
            fill="none"
            stroke="#EF4444"
            stroke-dasharray="4 3"
            stroke-width="2"
          />

          <circle
            v-for="(pt, idx) in tsGeometry.coords"
            :key="`dot-${idx}`"
            :cx="pt.x"
            :cy="pt.y"
            r="2.8"
            fill="#38BDF8"
          />
        </svg>
      </div>

      <div style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 6px; font-size: 11px">
        <span class="mono text-muted">
          Changepoints: {{ changepoints.length ? changepoints.join(", ") : "none" }}
        </span>
        <span v-if="forecast" class="mono text-primary">
          PEW: <b>{{ forecast.pew_alert_level?.toUpperCase() }}</b> · Projected:
          {{ forecast.projected_velocity_mm_yr }} mm/yr · Horizon:
          {{ forecast.time_to_threshold_days ?? "N/A" }} d
        </span>
      </div>
    </div>

    <!-- DRAWER B: Spatial Transect Profile -->
    <div v-if="currentTab === 'transect' && profile" class="chart-frame">
      <svg class="ts-chart" :viewBox="`0 0 ${transectGeometry.w} ${transectGeometry.h}`">
        <line
          :x1="transectGeometry.padL"
          :y1="transectGeometry.padY"
          :x2="transectGeometry.w - transectGeometry.padR"
          :y2="transectGeometry.padY"
          stroke="#1F2937"
        />
        <line
          :x1="transectGeometry.padL"
          :y1="transectGeometry.h - transectGeometry.padY"
          :x2="transectGeometry.w - transectGeometry.padR"
          :y2="transectGeometry.h - transectGeometry.padY"
          stroke="#1F2937"
        />
        <path
          v-if="transectGeometry.elevPath"
          :d="transectGeometry.elevPath"
          fill="none"
          stroke="#6B7280"
          stroke-dasharray="3 3"
          stroke-width="1.5"
        />
        <path
          v-if="transectGeometry.velPath"
          :d="transectGeometry.velPath"
          fill="none"
          stroke="#F59E0B"
          stroke-width="2"
        />
        <circle
          v-for="(pt, idx) in transectGeometry.points"
          :key="`tr-${idx}`"
          :cx="pt.x"
          :cy="pt.yV"
          r="3"
          fill="#EF4444"
          stroke="#F3F4F6"
          stroke-width="1"
        />
        <text x="4" :y="transectGeometry.padY + 4" fill="#6B7280" font-family="JetBrains Mono" font-size="9">
          {{ transectGeometry.maxV.toFixed(1) }}
        </text>
        <text x="4" :y="transectGeometry.h - transectGeometry.padY" fill="#6B7280" font-family="JetBrains Mono" font-size="9">
          {{ transectGeometry.minV.toFixed(1) }}
        </text>
        <text :x="transectGeometry.padL" y="12" fill="#9CA3AF" font-family="JetBrains Mono" font-size="9">
          Velocity mm/yr (solid) · Elevation (dashed)
        </text>
      </svg>
    </div>
  </section>
</template>
