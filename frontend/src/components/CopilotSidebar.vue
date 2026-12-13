<script setup>
import { nextTick, ref, watch } from "vue";
import AppIcon from "./AppIcon.vue";

const props = defineProps({
  state: { type: Object, required: true },
});

const emit = defineEmits(["ask", "zoom-alerts"]);
const promptText = ref("");
const chatLogRef = ref(null);
const listening = ref(false);
const hasVoiceSupport =
  typeof window !== "undefined" &&
  Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);

function toggleVoiceInput() {
  if (!hasVoiceSupport || listening.value) return;
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  const rec = new SpeechRec();
  rec.lang = "en-US";
  listening.value = true;
  rec.onresult = (event) => {
    const transcript = event.results?.[0]?.[0]?.transcript || "";
    if (transcript) promptText.value = transcript;
  };
  rec.onend = () => {
    listening.value = false;
  };
  rec.onerror = () => {
    listening.value = false;
  };
  rec.start();
}

const stages = [
  { key: "queued", label: "Queued" },
  { key: "slc", label: "SLC/STAC" },
  { key: "sbas", label: "PyGMTSAR" },
  { key: "mintpy", label: "MintPy" },
  { key: "anomaly", label: "PELT/TDAD" },
];

function stageClass(stageKey) {
  const order = stages.map((s) => s.key);
  const current = props.state.jobTracker.stage;
  if (props.state.jobTracker.jobId === "IDLE") return "";
  if (current === "completed") return "done";
  const idx = order.indexOf(stageKey);
  const activeIdx = order.indexOf(current);
  if (idx < activeIdx) return "done";
  if (idx === activeIdx) return "active";
  return "";
}

function submitPrompt(custom = null) {
  const value = (custom ?? promptText.value).trim();
  if (!value) return;
  if (custom === null) promptText.value = "";
  emit("ask", value);
}

function onComposerKeydown(e) {
  if ((e.ctrlKey || !e.shiftKey) && e.key === "Enter") {
    e.preventDefault();
    submitPrompt();
  }
}

watch(
  () => props.state.messages.length,
  async () => {
    await nextTick();
    if (chatLogRef.value) {
      chatLogRef.value.scrollTop = chatLogRef.value.scrollHeight;
    }
  }
);
</script>

<template>
  <aside id="sidebar" aria-label="GeoAI Copilot Sidebar">
    <!-- TOP: 5-Stage Live InSAR Pipeline Progress Stepper -->
    <section class="pipeline-panel">
      <div style="display: flex; align-items: center; justify-content: space-between; gap: 8px">
        <div style="display: flex; align-items: center; gap: 6px">
          <span
            class="status-dot"
            :class="state.jobTracker.jobId === 'IDLE' ? 'dot-success' : 'dot-primary'"
          ></span>
          <h2 style="margin: 0; font-size: 13px; font-weight: 600">Live InSAR Pipeline</h2>
        </div>
        <span class="badge-pill badge-primary mono">{{ state.jobTracker.jobId || "IDLE" }}</span>
      </div>

      <div class="pipeline-stages">
        <div
          v-for="st in stages"
          :key="st.key"
          class="pipeline-stage"
          :class="stageClass(st.key)"
        >
          <div class="pipeline-bar"></div>
          <span class="pipeline-label">{{ st.label }}</span>
        </div>
      </div>

      <div class="mono text-muted" style="font-size: 10px">
        {{ state.jobTracker.label }}
      </div>
    </section>

    <!-- MIDDLE: Suggested Chips & SSE Conversation Stream -->
    <section ref="chatLogRef" class="chat-scroll">
      <div class="chips-wrap">
        <button
          type="button"
          class="quick-chip"
          @click="submitPrompt('Show critical subsidence alerts intersecting Dam A')"
        >
          Critical Dam A alerts
        </button>
        <button
          type="button"
          class="quick-chip"
          @click="submitPrompt('Query critical subsidence alerts and check AOI SAR coherence risk')"
        >
          Detect flood / CCD change
        </button>
        <button
          type="button"
          class="quick-chip"
          @click="submitPrompt('Filter those below -10 mm/yr')"
        >
          Filter &le; -10 mm/yr
        </button>
        <button
          type="button"
          class="quick-chip"
          @click="submitPrompt('Search Sentinel-1 SAR scenes over AOI')"
        >
          Search SAR scenes
        </button>
      </div>

      <template v-for="msg in state.messages" :key="msg.id">
        <div v-if="msg.role === 'user'" class="chat-bubble-user">
          {{ msg.text }}
        </div>

        <div v-else class="chat-bubble-assistant">
          <div style="display: flex; align-items: center; justify-content: space-between; gap: 6px">
            <div style="display: flex; align-items: center; gap: 6px">
              <AppIcon name="smart_toy" :size="15" class="text-primary" />
              <span style="font-size: 12.5px; font-weight: 600">GeoAI Copilot</span>
            </div>
            <span class="mono text-muted" style="font-size: 10px">
              SSE · {{ msg.timestamp || "now" }}
            </span>
          </div>

          <div class="msg-text">{{ msg.text }}</div>

          <div v-if="msg.plan && msg.plan.length > 0">
            <span class="badge-pill badge-neutral mono">Plan: {{ msg.plan.length }} steps</span>
          </div>

          <!-- Collapsible MCP Tool Trace Details -->
          <div
            v-if="msg.toolTrace && msg.toolTrace.length > 0"
            style="
              display: flex;
              flex-direction: column;
              gap: 4px;
              padding-top: 6px;
              border-top: 1px solid var(--outline-variant);
            "
          >
            <details
              v-for="(item, idx) in msg.toolTrace"
              :key="idx"
              class="trace-details"
              :open="idx === 0"
            >
              <summary>
                <span>MCP: {{ item.tool }}</span>
                <span class="text-success">{{ item.status || "ok" }}</span>
              </summary>
              <div class="trace-details-body">
                {{ JSON.stringify(item.args || item.summary || item) }}
              </div>
            </details>
          </div>

          <!-- Clickable Map Action Chip -->
          <div v-if="msg.mapFeatures && msg.mapFeatures.length > 0">
            <button
              type="button"
              class="zoom-chip-btn"
              @click="emit('zoom-alerts', msg.mapFeatures)"
            >
              <AppIcon name="center_focus_strong" :size="13" class="text-primary" />
              <span>Zoom Map to Alerts ({{ msg.mapFeatures.length }})</span>
            </button>
          </div>
        </div>
      </template>
    </section>

    <!-- BOTTOM: Prompt Composer -->
    <footer class="composer-footer">
      <form class="composer-box" @submit.prevent="submitPrompt()">
        <textarea
          v-model="promptText"
          rows="2"
          class="composer-textarea"
          placeholder="Ask about deformation alerts, run GeoAI flood change, or schedule InSAR..."
          @keydown="onComposerKeydown"
        ></textarea>

        <div class="composer-actions">
          <span class="mono text-muted" style="font-size: 10px">
            {{ state.isSendingChat ? "Streaming MCP response..." : "MCP · GeoAI tools ready" }}
          </span>
          <div style="display: flex; align-items: center; gap: 6px">
            <button
              v-if="hasVoiceSupport"
              type="button"
              class="icon-btn"
              :class="{ active: listening }"
              title="Voice dictation"
              @click="toggleVoiceInput"
            >
              <AppIcon name="mic" :size="15" />
            </button>
            <button type="submit" class="btn-primary-cta" :disabled="state.isSendingChat">
              <span>{{ state.isSendingChat ? "Running..." : "Send" }}</span>
              <AppIcon name="send" :size="13" />
            </button>
          </div>
        </div>
      </form>
    </footer>
  </aside>
</template>
