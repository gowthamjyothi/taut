"""Tests for hex color swatch chips in rendered responses.

A reply that names a color ("Primary: #1E3A8A", "#fff", "#0000") shows a
chip with the actual color beside the code, so asking the assistant to
design a site or show a palette answers with colors you can see. The
chips come from the shared renderer (/js/markdown.js), so the app, the
public share view and mobile all render them identically; styles.css
(the first two) and mobile.html's own style block carry the chip CSS.

These tests run the real renderer through node — the same tool
scripts/check_frontend_js.py already relies on — instead of asserting
on source strings only.
"""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from app import server as server_module

FRONTEND = server_module.FRONTEND_DIR


def _render(source: str) -> str:
    """Run the shared renderer on source (through node) and return the HTML."""
    renderer = (FRONTEND / "js" / "markdown.js").read_text(encoding="utf-8")
    script = (
        renderer
        + "\nconsole.log(renderMarkdown("
        + json.dumps(source)
        + "))"
    )
    result = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise AssertionError(
            "node failed to run the renderer:\n" + result.stderr[:1500]
        )
    # The renderer emits one line per renderMarkdown call.
    return result.stdout.rstrip("\n")


@unittest.skipIf(shutil.which("node") is None, "node is not installed")
class ColorChipsInText(unittest.TestCase):
    def test_hex_codes_in_prose_become_chips(self):
        html = _render("Palette: primary #1E3A8A and accent #F59E0B.")
        self.assertIn(
            '<span class="md-color"><span class="md-color-dot" '
            'style="background:#1E3A8A"></span>'
            '<span class="md-color-hex">#1E3A8A</span></span>',
            html,
        )
        self.assertIn('style="background:#F59E0B"', html)

    def test_short_hex_lengths_chip_too(self):
        # #RGB, #RGBA and #RRGGBBAA all pass straight into the CSS
        # background, which understands every length.
        for sample in ("#fff", "#0000", "#22c1e6aa"):
            html = _render(f"Use {sample} for the header.")
            self.assertIn(
                f'style="background:{sample}"', html, msg=sample
            )
            self.assertIn(f'<span class="md-color-hex">{sample}</span>', html)

    def test_chips_render_in_lists_tables_and_headings(self):
        html = _render("## Palette\n- Ink #0f172a\n- Slate #64748B")
        self.assertIn('style="background:#0f172a"', html)
        html = _render(
            "| Role | Hex |\n|---|---|\n| Primary | #1E3A8A |"
        )
        self.assertIn(
            '<td><span class="md-color">', html
        )

    def test_bold_color_still_chips(self):
        html = _render("Paint it **#FF5733**.")
        self.assertIn("<b>", html)
        self.assertIn('style="background:#FF5733"', html)

    def test_inline_code_span_keeps_code_and_gains_a_dot(self):
        html = _render("Set it to `#3B82F6` exactly.")
        self.assertIn("<code>#3B82F6</code>", html)
        # The lone dot rides right after the code span.
        self.assertIn(
            '<code>#3B82F6</code>'
            '<span class="md-color md-color-solo">'
            '<span class="md-color-dot" style="background:#3B82F6">'
            "</span></span>",
            html,
        )
        # A span that is not one plain hex (an id selector) stays bare.
        html = _render("Target `#navbar` and `color: #fff` stays code.")
        self.assertIn("<code>#navbar</code>", html)
        self.assertIn("<code>color: #fff</code>", html)
        self.assertNotIn("md-color", html)


@unittest.skipIf(shutil.which("node") is None, "node is not installed")
class NotAColorStaysPlain(unittest.TestCase):
    def test_code_blocks_stay_code(self):
        html = _render(
            "```css\nbody { color: #fff; background: #000; }\n```"
        )
        self.assertIn(
            "<pre><code>body { color: #fff; background: #000; }</code></pre>",
            html,
        )
        self.assertNotIn("md-color", html)

    def test_urls_and_fragments_are_not_chipped(self):
        # A # inside a URL, path or query is not a color.
        html = _render(
            "Logo at https://x.com/i.png#fff and "
            "[file](https://x.com/#fff) plus ?c=#fff."
        )
        self.assertNotIn("md-color", html)
        self.assertIn('href="https://x.com/#fff"', html)

    def test_escaped_entities_are_not_chipped(self):
        # escapeHtml turns "&#39;" into "&amp;#39;"; the # sits behind a
        # semicolon and must stay plain.
        html = _render("It's #ff0000 but &#39;#abc stays plain.")
        self.assertIn('style="background:#ff0000"', html)
        self.assertNotIn("#abc", html.replace("&amp;#39;#abc", ""))

    def test_non_hex_lengths_stay_plain(self):
        html = _render("Row #12345 skipped, also #12 and #1234567.")
        self.assertNotIn("md-color", html)

    def test_image_alt_text_never_carries_chip_markup(self):
        # A color inside an image alt must not leak span markup into the
        # alt/title attributes.
        html = _render("![the #ff0000 logo](https://x.com/logo.png)")
        self.assertIn('alt="the #ff0000 logo"', html)
        self.assertNotIn('alt="the <span', html)


class ChipStylesAreWiredEverywhere(unittest.TestCase):
    """The chip markup the renderer emits must meet its CSS in all three
    pages that load /js/markdown.js (styles.css serves index.html and
    share.html; mobile.html styles itself)."""

    def test_styles_css_has_the_chip_styles(self):
        css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
        for rule in (".md-color {", ".md-color-solo {", ".md-color-dot {",
                     ".md-color-hex {"):
            self.assertIn(rule, css, msg=rule)

    def test_mobile_has_the_chip_styles_too(self):
        html = (FRONTEND / "mobile.html").read_text(encoding="utf-8")
        for rule in (".md-color {", ".md-color-dot {"):
            self.assertIn(rule, html, msg=rule)

    def test_renderer_builds_the_chip_markup(self):
        renderer = (FRONTEND / "js" / "markdown.js").read_text(
            encoding="utf-8"
        )
        self.assertIn("COLOR_CHIP_PATTERN", renderer)
        self.assertIn("function buildColorChipHtml", renderer)
        # index.html and share.html both load the shared renderer, so
        # they get the chips through it (mobile.html loads it too).
        for page in ("index.html", "share.html", "mobile.html"):
            source = (FRONTEND / page).read_text(encoding="utf-8")
            self.assertIn("/js/markdown.js", source, msg=page)


if __name__ == "__main__":
    unittest.main()
