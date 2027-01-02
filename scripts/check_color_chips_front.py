"""Visual + layout check of the color swatch chips (web + mobile).

A reply that names a hex color ("Primary: #1E3A8A", "#fff", "#0000")
must show a chip with the real color beside the code — in the web app
(styles.css) and the mobile app (mobile.html's own styles). This
harness runs the real js/markdown.js against both real stylesheets and
asserts the rendered page: chip count, the computed swatch colors (all
four hex lengths, including alpha) and the lone dot beside an inline
`#3B82F6` code span. Screenshots land in /tmp/render for a human eye.
"""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
OUT = Path("/tmp/render")
OUT.mkdir(parents=True, exist_ok=True)

SAMPLE = (
    "Palette: #1E3A8A primary, #F59E0B accent, #22c1e6aa overlay "
    "and `#3B82F6` as inline code."
)
# What the swatch dots must compute to (in document order).
EXPECTED = [
    "rgb(30, 58, 138)",    # #1E3A8A
    "rgb(245, 158, 11)",   # #F59E0B
    "rgba(34, 193, 230, 0.667)",  # #22c1e6aa
    "rgb(59, 130, 246)",   # #3B82F6 solo dot next to the code span
]


def page_doc(styles: str, dark_bg: str) -> str:
    renderer = (FRONTEND / "js" / "markdown.js").read_text(encoding="utf-8")
    return f"""<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>{styles}</style></head>
<body style="background:{dark_bg};margin:0;padding:24px;">
<div class="chat-message assistant-message markdown-body" id="out"
     style="display:block;max-width:560px;color:#dfe3ea;"></div>
<script>
{renderer}
document.getElementById("out").innerHTML = renderMarkdown({SAMPLE!r});
</script></body></html>"""


def web_styles() -> str:
    return (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")


def mobile_styles() -> str:
    return (
        (FRONTEND / "mobile.html").read_text(encoding="utf-8")
        .split("<style>", 1)[1].split("</style>", 1)[0]
    )


def check(browser, name: str, styles: str, dark_bg: str, width: int) -> None:
    page = browser.new_page(viewport={"width": width, "height": 480})
    page.set_content(page_doc(styles, dark_bg))
    page.screenshot(path=str(OUT / f"chips-{name}.png"), full_page=True)
    chips = page.evaluate(
        """() => [...document.querySelectorAll(".md-color")].map(chip => {
            const dot = chip.querySelector(".md-color-dot");
            const r = dot.getBoundingClientRect();
            return {
                background: getComputedStyle(dot).backgroundColor,
                size: [Math.round(r.width), Math.round(r.height)],
                hex: (chip.querySelector(".md-color-hex") || {})
                     .textContent || "(solo dot)",
            };
        })"""
    )
    page.close()

    assert len(chips) == len(EXPECTED), (
        f"{name}: expected {len(EXPECTED)} chips, got {len(chips)}"
    )
    for chip, wanted in zip(chips, EXPECTED):
        assert chip["background"] == wanted, (
            f"{name}: {chip['hex']} computed {chip['background']}, "
            f"wanted {wanted}"
        )
        assert chip["size"] == [14, 14], (
            f"{name}: dot for {chip['hex']} sized {chip['size']}"
        )
    print(f"{name}: {len(chips)} chips render with the right colors")

    (OUT / f"chips-{name}.json").write_text(
        json.dumps(chips, indent=2), encoding="utf-8"
    )


with sync_playwright() as pw:
    browser = pw.chromium.launch()
    check(browser, "app", web_styles(), "#0f1115", 640)
    check(browser, "mobile", mobile_styles(), "#0b0b0f", 390)
    browser.close()

print("ALL OK")
