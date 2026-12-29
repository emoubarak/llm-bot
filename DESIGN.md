---
name: llm-bot admin
mode: configure
colors:
  bg-rail: { light: "#f5f5f5", dark: "#050505" }
  bg-canvas: { light: "#fcfcfc", dark: "#09090b" }
  bg-sidebar: { light: "#f5f5f5", dark: "#050505" }
  bg-surface: { light: "#f1f1f2", dark: "#121215" }
  bg-recessed: { light: "#f2f2f4", dark: "#0e0e11" }
  bg-control: { light: "rgba(9,9,11,0.06)", dark: "#1b1b1f" }
  border-hairline: { light: "rgba(9,9,11,0.08)", dark: "rgba(255,255,255,0.08)" }
  border-strong: { light: "rgba(9,9,11,0.15)", dark: "rgba(255,255,255,0.15)" }
  text-primary: { light: "#09090b", dark: "#fafafa" }
  text-secondary: { light: "#52525b", dark: "#a1a1aa" }
  text-dim: { light: "#63636e", dark: "#82828c" }
  action-primary: { light: "#09090b", dark: "#fafafa" }
  action-primary-ink: { light: "#fafafa", dark: "#09090b" }
  ok: { light: "#166534", dark: "#22c55e" }
  warn: { light: "#92400e", dark: "#f59e0b" }
  danger: { light: "#b91c1c", dark: "#f87171" }
typography:
  body: "'Geist', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif"
  mono: "'Geist Mono', ui-monospace, 'SF Mono', SFMono-Regular, Menlo, Consolas, monospace"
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
- **Chrome (95 %)**: Harness Design System v2.1 ("Monochrome Precision", Grok Bot style) — light rail `#f5f5f5`, canvas `#fcfcfc`, surface `#f1f1f2`; dark rail `#050505`, canvas `#09090b`, surface `#121215`, hairlines 8-15 % opacity, zero card shadows, zero decorative blue, primary action solid neutral (`#fafafa` / `#09090b` dark, `#09090b` / `#fafafa` light).
- **Open Canvas**: flat lists (`.tools`, `.person`) and folded accordions (`.fold`) sit directly on the canvas with hairlines; `--card` (`#121215` / `#f1f1f2`) is kept for modals, save bar, toasts, and stat/config panels.
- **States**: status pills and banners use calibrated `ok` / `warn` / `danger` tints; icons stay neutral; category and state color lives in the dot of the pill or banner text only.

## Token Intent (when to use / never)
- `action-primary`: the primary action of a view (Save, Add a character, Sign in, confirm primary) uses the monochrome neutral action token and its ink; secondary, ghost and danger actions stay quiet.
- `mono`: `Geist Mono` (`tabular-nums`) for counts, timings, models and technical values.
- `ok` / `warn` / `danger`: real state only, as dot, pill tint or text (connected, restart pending, limited tool, destructive delete).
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
