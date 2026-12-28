---
name: llm-bot admin
mode: configure
colors:
  bg-canvas: { light: "#f5f5f6", dark: "#141414" }
  bg-sidebar: { light: "#efeff1", dark: "#141414" }
  bg-surface: { light: "#ffffff", dark: "#1a1a1a" }
  bg-recessed: { light: "#f1f1f3", dark: "#181818" }
  bg-control: { light: "rgba(20,20,20,0.06)", dark: "rgba(255,255,255,0.07)" }
  border-hairline: { light: "rgba(20,20,20,0.075)", dark: "rgba(255,255,255,0.065)" }
  border-strong: { light: "rgba(20,20,20,0.13)", dark: "rgba(255,255,255,0.11)" }
  text-primary: { light: "#1c1c1e", dark: "#f2f2f2" }
  text-secondary: { light: "#5f5f64", dark: "#a3a3a7" }
  action-primary: { light: "#1a1a1a", dark: "#f0f0f0" }
  action-primary-ink: { light: "#ffffff", dark: "#141414" }
  accent: { light: "#0066cc", dark: "#64d2ff" }
  ok: { light: "#186f3b", dark: "#4cc38a" }
  warn: { light: "#9a4d00", dark: "#e8a13d" }
  danger: { light: "#bd261f", dark: "#ff6b63" }
typography:
  body: "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Segoe UI', system-ui, sans-serif"
  mono: "ui-monospace, 'SF Mono', Menlo, Consolas, monospace"
  weights: [400, 500, 600]
  scale: "title 28/600, section 17/600, body 15/400, label 13/600, meta 12/400"
spacing: [4, 6, 8, 10, 12, 14, 16, 18, 22, 24, 36]
radii:
  control: "8px"
  card: "14px"
  chip: "6px"
icons: "inline Lucide-style SVG · 1.6px stroke · 18/24px · currentColor"
---

# Design System: llm-bot admin

## North Star
A calm settings desk: neutral chrome everywhere, color only where it means a real state (connected, limited, warning, destructive), so the owner can scan what is wrong and change one setting without guessing.

## Chrome vs States
- **Chrome (95 %)**: one neutral ramp per theme (light canvas `#f5f5f6`, surface `#ffffff`; dark canvas `#141414`, surface `#1a1a1a`), hairlines 6.5-13 % opacity, zero card shadows, primary action solid neutral (light dark/white, dark light/dark).
- **States**: status pills and banners use calibrated `ok` / `warn` / `danger` / `run` tints; icons stay neutral; category and state color lives in the dot of the pill or banner text only.

## Token Intent (when to use / never)
- `action-primary`: the primary action of a view (Save, Add a character, Sign in, confirm primary) uses the blue `accent` and its ink; secondary, ghost and danger actions stay quiet.
- `accent`: primary buttons, links, focus ring, brand mark, sidebar icons and source metadata. Surfaces stay neutral without shadows.
- `ok` / `warn` / `danger` / `run`: real state only, as dot, pill tint or text (connected, restart pending, limited tool, destructive delete).
- `shadow`: none; dialogs, save bar and toasts are separated by a hairline and surface step, never elevation blur. Scrim is `--scrim`.

## Controls & Components
- Buttons: 36 px desktop (44 px touch), radius 8, weight 600 max. Primary action neutral; destructive action uses the danger tint.
- Switches: real `<button role="switch" aria-checked>` with a 28 px track drawn inside a 44 px target; label points to the button; disabled state dims and keeps the reason visible.
- Fields: one recessed surface, 1 px hairline, focus ring in `accent`; labels sentence case. File pickers hide the native input behind a "Choose a photo" / "Change photo" button and show the chosen file name.
- Segmented controls (Provider mode, issue access): neutral recessed track, selected segment gets the raised neutral surface; no blue fill.
- Surfaces: one layer per region, hairline border, no card-in-card; lists use hairline row separators; dialogs are the only elevated layer.
- Copy: sentence case, no uppercase eyebrows, metadata separated by commas or on its own line, no middle-dot chains, em-dashes or Unicode icon glyphs.

## Accessibility & Motion
- Focus visible with a 2 px `accent` outline everywhere; dialogs are native `<dialog>` (Escape, backdrop click, focus return); tabs and sections keep their keyboard reach.
- Motion is short (`120-220 ms`, `cubic-bezier(.23,1,.32,1)`) and disabled under `prefers-reduced-motion`.

## References Measured (2026-12-29)
- `emoubarak/agentdesk` `DESIGN.md` and commits `7697eff`, `b7d948b`, `a22c8db`, `b516393`; `emoubarak/camera-studio` `d3970b7` and `emoubarak/mashup` `cf4da80`.
- Tokens checked by `tests/test_ui.py`: contrast of muted text, status chips, accent and action ink in both themes; zero raw colours outside token blocks.
