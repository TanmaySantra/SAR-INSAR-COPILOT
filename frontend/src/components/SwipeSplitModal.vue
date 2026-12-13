<script setup>
import { ref } from "vue";

defineProps({
  visible: { type: Boolean, default: false },
});

const emit = defineEmits(["close"]);
const splitPct = ref(50);
</script>

<template>
  <div v-if="visible" class="swipe-panel">
    <div style="display: flex; justify-content: space-between; align-items: center">
      <strong>SAR vs. Synthetic Optical</strong>
      <button class="hud-btn" style="padding: 2px 6px" @click="emit('close')">×</button>
    </div>
    <div class="swipe-canvas-wrap">
      <div class="swipe-left">Raw Sentinel-1 VV/VH</div>
      <div class="swipe-right" :style="{ clipPath: `inset(0 0 0 ${splitPct}%)` }">
        TerraMind Optical + CCD
      </div>
    </div>
    <input
      v-model.number="splitPct"
      type="range"
      min="0"
      max="100"
      style="margin-top: 6px; padding: 0"
    />
  </div>
</template>
