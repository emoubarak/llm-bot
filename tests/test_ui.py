"""Static checks on the admin page: neutral tokens and contrast, SVG icons, switch buttons,
no native selects/checkboxes/visible file inputs, no icon glyphs or em-dashes, touch sizes,
and all endpoints and controls preserved."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "llmbot" / "static" / "admin.html").read_text()
CSS = HTML.split("<style>", 1)[1].split("</style>", 1)[0]
JS = HTML.split("<script>", 1)[1].rsplit("</script>", 1)[0]


def tokens(text):
    out = {}
    for m in re.finditer(r"--([\w-]+)\s*:\s*([^;]+);", text):
        out[m.group(1)] = m.group(2).strip()
    return out


LIGHT = tokens(CSS.split(':root[data-theme="dark"]')[0])
DARK = tokens(CSS.split(':root[data-theme="dark"]')[1].split("@media")[0])


def lum(hex_):
    r, g, b = [int(hex_.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    f = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast(a, b):
    la, lb = lum(a), lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def blend(rgba, base):
    nums = re.findall(r"[\d.]+", rgba)
    r, g, b, a = [float(x) for x in nums[:4]]
    fr = [int(base.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    out = [round(fr[i] * (1 - a) + (r, g, b)[i] * a) for i in range(3)]
    return "#" + "".join(f"{x:02x}" for x in out)


class TokensAndContrast(unittest.TestCase):
    def test_neutral_ramps_and_docs(self):
        self.assertIn('--bg:#fcfcfc;', CSS)
        self.assertIn('--bg:#09090b;', CSS)
        self.assertIn('--card:#f1f1f2;', CSS)
        self.assertIn('--card:#121215;', CSS)
        self.assertIn('font-family:"Geist"', CSS)
        self.assertIn('font-family:"Geist Mono"', CSS)
        prod = (ROOT / "PRODUCT.md").read_text()
        design = (ROOT / "DESIGN.md").read_text()
        self.assertIn("# Product: llm-bot admin", prod)
        for key in ("#fcfcfc", "#09090b", "action-primary", "text-secondary"):
            self.assertIn(key, design)

    def test_no_raw_colour_outside_token_declarations(self):
        literal = re.compile(r"(#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\()")
        for i, line in enumerate(CSS.splitlines(), 1):
            s = line.strip()
            if not s or s.startswith(("/*", "*")) or s.startswith("--") or re.match(r"^--[\w-]+\s*:", s):
                continue
            code = re.sub(r"/\*.*?\*/", "", line)
            self.assertIsNone(literal.search(code), f"admin.html:{i} raw colour outside tokens: {line}")

    def test_text_and_status_contrast_in_both_themes(self):
        for theme, tok in (("light", LIGHT), ("dark", DARK)):
            for bg in ("bg", "card", "side"):
                for fg in ("fg", "mut"):
                    c = contrast(tok[fg], tok[bg])
                    self.assertGreaterEqual(c, 4.5, f"{theme} {fg} on {bg}: {c:.2f}")
            for state, chip in (("ok", "okb"), ("warn", "warnb"), ("bad", "badb"), ("run", "runb")):
                c = contrast(tok[state], blend(tok[chip], tok["card"]))
                self.assertGreaterEqual(c, 4.5, f"{theme} {state} on {chip}: {c:.2f}")
            self.assertGreaterEqual(contrast(tok["action-ink"], tok["action"]), 7)
            self.assertGreaterEqual(contrast(tok["acc"], tok["card"]), 4.5, f"{theme} accent on card")

    def test_no_text_below_12px(self):
        for m in re.finditer(r"font(?:-size)?\s*:\s*[^;}]*?(\d+(?:\.\d+)?)px", CSS):
            self.assertGreaterEqual(float(m.group(1)), 12, m.group(0))


class ChromeAndControls(unittest.TestCase):
    def test_no_heavy_type_shadows_uppercase_or_raw_ui_colour(self):
        flat = re.sub(r"\s+", "", CSS)
        for banned in ("font-weight:700", "font-weight:800", "text-transform:uppercase", "box-shadow", "border-left:4px"):
            self.assertNotIn(banned, flat, banned)
        self.assertNotIn("background:#000", flat)
        self.assertNotIn("#000000", HTML)

    def test_icons_are_single_stroke_svg_no_glyphs_or_em_dash(self):
        self.assertIn("stroke-width:1.6", CSS)
        self.assertIn("viewBox=\"0 0 24 24\"", JS)
        banned = "✦✕✖✗✘→←‹›▶✓×·—"
        for name, text in (("html", HTML), ("css", CSS), ("js", JS)):
            for ch in banned:
                self.assertNotIn(ch, text, f"{name} uses {ch!r}")
        self.assertIn('svg{width:18px;height:18px;fill:none;stroke:currentColor', CSS)

    def test_switches_are_buttons_and_no_native_select_or_checkbox(self):
        self.assertNotIn("<select", HTML.lower())
        self.assertNotIn('type: "checkbox"', JS)
        self.assertNotIn('type="checkbox"', HTML)
        self.assertIn('role: "switch"', JS)
        self.assertIn('"aria-checked"', JS)
        self.assertIn('.sw[aria-checked="true"]', CSS)
        self.assertRegex(CSS, r"\.sw\{[^}]*height:44px")

    def test_file_inputs_are_hidden_behind_choose_photo(self):
        self.assertIn('.person input[type=file],.charbox input[type=file]{display:none}', CSS)
        self.assertIn('type: "file"', JS)
        self.assertIn('"Choose a photo"', JS)
        self.assertIn('"Change photo"', JS)
        self.assertIn("chosen.textContent = f.name", JS)

    def test_segments_use_neutral_selected_surface(self):
        self.assertEqual(CSS.count("background:var(--segon)"), 1)
        self.assertIn(".seg button.on{background:var(--segon);font-weight:600}", CSS)

    def test_touch_focus_and_motion(self):
        for need in ("@media (pointer:coarse)", "min-height:44px", "font-size:16px", "prefers-reduced-motion", ":focus-visible{outline:2px solid var(--acc)"):
            self.assertIn(need, CSS)
        self.assertIn('.in-hub .side .brand', CSS)

    def test_theme_meta_and_js_match_tokens(self):
        self.assertIn('<meta name="theme-color" content="#fcfcfc"', HTML)
        self.assertIn('<meta name="theme-color" content="#09090b"', HTML)
        self.assertIn('const BAR = { light: "#fcfcfc", dark: "#09090b" };', JS)

    def test_existing_capabilities_stay_reachable(self):
        for need in ("Signal bot settings", "Provider", "Tools", "People", "Account and groups", "Behaviour", "Light / dark", "Install app"):
            self.assertIn(need, HTML + JS)
        for endpoint in ("/api/state", "/api/config", "/api/login", "/api/logout", "/api/signal", "/api/signal/qr", "/api/restart",
                         "/api/test/provider", "/api/test/tool", "/api/models", "/api/people", "/api/people/photo",
                         "/api/people/character", "/api/people/delete", "/healthz"):
            self.assertIn(endpoint, JS, endpoint)
        for need in ("admin-theme", "__FRAME_ORIGINS__", "in-hub", "serviceWorker", "install-slot", "savebar", "savecount", "restart_pending", "restart"):
            self.assertIn(need, JS if need not in ("savebar", "savecount") else HTML + JS)
        for tab in ("overview", "provider", "tools", "people", "account", "behavior"):
            self.assertIn(tab, JS)
        self.assertNotIn("sk-or", HTML)
        self.assertNotIn("ALWAYS_ON", HTML)


if __name__ == "__main__":
    unittest.main()
