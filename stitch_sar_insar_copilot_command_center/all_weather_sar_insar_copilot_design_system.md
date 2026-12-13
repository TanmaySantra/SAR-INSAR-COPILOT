---
name: "All-Weather SAR + InSAR Copilot — Design System"
description: "Dark tactical mission-control design system for geospatial SAR/InSAR intelligence, telemetry, and agentic GeoAI workflows."
---

## Overview

The **All-Weather SAR + InSAR Copilot** design system embodies a **dark tactical mission-control** aesthetic inspired by Palantir Foundry, Felt, and QGIS telemetry consoles. Designed for geospatial intelligence analysts, geotechnical engineers, and infrastructure operators, it prioritizes high-density spatial legibility, unmistakable semantic alert states, and calm glassmorphic HUD floating controls over a full-bleed interactive map canvas.

- **Brand Personality:** Precision-engineered, authoritative, analytical, and calm under critical infrastructure alerts.
- **Design Style:** Dark obsidian-slate surfaces with crisp 1px structural borders, tabular monospace telemetry, and restrained glassmorphism on floating map overlays (`backdrop-blur-md` with translucent `#111827` fills). No cartoonish gradients, neon glow blobs, or decorative clutter.

## Colors

Deep obsidian-slate surfaces anchor the full-bleed map canvas (`#090D16`) and elevated telemetry panels (`#111827`), separated by subtle 1px `#1F2937` borders. Semantic geospatial hues carry strict analytical meaning: **Radar Cyan** (`#38BDF8`) for primary actions, AOI bounds, and active pipeline focus; **Emerald** (`#10B981`) for stable scatterers, valid COGs, and healthy system readiness; **Amber** (`#F59E0B`) for medium velocity acceleration warnings; and **Crimson** (`#EF4444`) for critical subsidence alerts (`<= -10 mm/yr`).

```yaml
colors:
  surface: "#090D16"
  on-surface: "#F3F4F6"
  surface-container-low: "#0D1320"
  surface-container: "#111827"
  surface-container-high: "#182235"
  surface-hud: "#111827"
  on-surface-variant: "#9CA3AF"
  on-surface-muted: "#6B7280"
  outline: "#374151"
  outline-variant: "#1F2937"

  primary: "#38BDF8"
  on-primary: "#001E2C"
  primary-container: "#00354A"
  on-primary-container: "#C4E7FF"

  success: "#10B981"
  on-success: "#002113"
  success-container: "#003824"
  on-success-container: "#6FFBBE"

  warning: "#F59E0B"
  on-warning: "#2A1700"
  warning-container: "#472A00"
  on-warning-container: "#FFDDB8"

  error: "#EF4444"
  on-error: "#000000"
  error-container: "#410004"
  on-error-container: "#FFDAD7"

  radar-cyan: "#38BDF8"
  emerald: "#10B981"
  amber: "#F59E0B"
  crimson: "#EF4444"
```

## Typography

A dual-family technical pairing: **Inter** for UI headings, navigation, and conversational GeoAI prose, and **JetBrains Mono** for coordinates, bounding boxes, velocity metrics (`mm/yr`), coherence values, job IDs, and MCP tool traces. All numeric telemetry uses `tabular-nums` for vertical alignment in tables, drawers, and status bars.

```yaml
typography:
  headline-lg:
    fontFamily: "Inter"
    fontSize: 20px
    fontWeight: 600
    lineHeight: 28px
    letterSpacing: -0.2px
  headline-md:
    fontFamily: "Inter"
    fontSize: 16px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: -0.15px
  headline-sm:
    fontFamily: "Inter"
    fontSize: 14px
    fontWeight: 600
    lineHeight: 20px
    letterSpacing: -0.1px
  title-md:
    fontFamily: "Inter"
    fontSize: 13px
    fontWeight: 600
    lineHeight: 18px
    letterSpacing: 0px
  body-md:
    fontFamily: "Inter"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0px
  body-sm:
    fontFamily: "Inter"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 18px
    letterSpacing: 0px
  label-lg:
    fontFamily: "Inter"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0.1px
  label-md:
    fontFamily: "Inter"
    fontSize: 11px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0.2px
  label-sm:
    fontFamily: "Inter"
    fontSize: 10px
    fontWeight: 600
    lineHeight: 14px
    letterSpacing: 0.5px
  mono-md:
    fontFamily: "JetBrains Mono"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 18px
    letterSpacing: 0px
  mono-sm:
    fontFamily: "JetBrains Mono"
    fontSize: 11px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0px
  mono-xs:
    fontFamily: "JetBrains Mono"
    fontSize: 10px
    fontWeight: 500
    lineHeight: 14px
    letterSpacing: 0.1px
```

## Layout & Spacing

The desktop command center uses a **3-Region Split Command Center** grid over a `min-h-screen` viewport: a slim `48px` top status bar, a primary geospatial map canvas (~70% width) with floating HUD controls and bottom telemetry drawers, an expandable `440px` Analyst Workstation slide-over drawer, and a fixed `400px` right-hand Agentic Copilot sidebar. Spacing adheres to a strict `4px` base grid (`4px`, `8px`, `12px`, `16px`, `24px`).

```yaml
spacing:
  gutter-2xs: 2px
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 12px
  gutter-lg: 16px
  gutter-xl: 24px
  panel-pad: 16px
  hud-pad: 12px
  topbar-h: 48px
```

## Elevation & Depth

Hierarchy is established through **tonal surface steps** (`#090D16` -> `#111827` -> `#182235`) paired with **crisp 1px borders** (`#1F2937` and `#374151`). Floating map HUD controls (action bar, legend card, telemetry drawers, and slide-over workstation) use restrained glassmorphism (`bg-surface-container/90 backdrop-blur-md`) with subtle dark ambient shadows (`0 8px 24px rgba(0,0,0,0.45)`) so the underlying SAR/InSAR map layers remain readable without visual noise.

## Shapes

Sharp, technical corner radii reinforce the precision engineering character: `4px` (`sm`) for badges, telemetry pills, and compact HUD buttons; `8px` (`DEFAULT`) for cards, inputs, and chat bubbles; `12px` (`md`) for floating HUD panels and drawers; and `9999px` (`full`) for status indicator dots and quick-prompt chips.

```yaml
rounded:
  sm: 4px
  DEFAULT: 8px
  md: 12px
  lg: 16px
  full: 9999px
```

## Motion & Micro-interaction

Motion is crisp, mechanical, and restrained. Interactive state changes (HUD button hovers, layer toggles, chip selections) resolve in `100ms`, while slide-over drawers (Analyst Workstation, bottom telemetry drawers) decelerate smoothly over `220ms`. Nothing loops decoratively; only active pipeline stages display a subtle progress pulse.

```yaml
motion:
  state-change:
    duration: 100ms
    delay: 0ms
    timingFunction: ease-out
  drawer-enter:
    duration: 220ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
  drawer-exit:
    duration: 150ms
    delay: 0ms
    timingFunction: cubic-bezier(0.3, 0, 1, 1)
```

## Voice & Content Strategy

- **Tone of Voice:** Technical, concise, and verifiable. Every geospatial claim cites units (`mm/yr`, `mm/yr²`), coordinate reference systems (`EPSG:4326`), coherence thresholds (`γ ≥ 0.75`), or MCP tool provenance.
- **Capitalisation:** Title Case for panel headers, button actions, and pipeline stages; `UPPERCASE` with wide tracking only for compact severity badges (`CRITICAL`, `WARNING`, `STABLE`) and micro-labels.
- **Button & Action Labels:** Direct verb-object pairs (`Load Demo Lake`, `Search STAC`, `Run SBAS + TDAD`, `Export PDF Briefing`, `Zoom Map to Alerts`).
- **Numbers, Dates, and Units:** Always `tabular-nums` in `JetBrains Mono`. Velocities carry explicit signs (`-18.4 mm/yr`, `+2.1 mm/yr`), coordinates use 4 decimal places (`78.4700, 30.3700`), and dates use ISO-8601 (`2026-12-13`).

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Badge** → `@components/badge.html` — `badge-numeric`, `badge-dot`
- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Drawer** → `@components/drawer.html` — `drawer-left`
