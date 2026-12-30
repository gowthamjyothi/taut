#!/usr/bin/env python3
"""Build a static harness of the new home screen + Browser tab panels
from frontend/index.html so a browser can screenshot them."""

from pathlib import Path
import html

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
OUT = Path("/tmp/render/harness.html")

source = (FRONTEND / "index.html").read_text(encoding="utf-8")
css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")


def tag_body(source, marker):
    position = source.find(marker)
    if position == -1:
        raise SystemExit(f"marker not found: {marker}")
    start = position if source[position] == "<" else source.rfind("<", 0, position + 1)
    name_end = start + 1
    while name_end < len(source) and (source[name_end].isalnum() or source[name_end] == "-"):
        name_end += 1
    tag_name = source[start + 1:name_end]
    open_end = source.find(">", position)
    depth = 1
    cursor = open_end + 1
    while cursor < len(source):
        opening = source.find(f"<{tag_name}", cursor)
        closing = source.find(f"</{tag_name}", cursor)
        if closing == -1:
            raise SystemExit("unbalanced")
        if opening != -1 and opening < closing:
            depth += 1
            cursor = opening + len(tag_name) + 1
        else:
            depth -= 1
            end = closing + len(tag_name) + 3
            if depth == 0:
                return source[start:end]
            cursor = end


# The home screen now frames the standalone /home page; the harness has no
# server, so embed that page whole inside a srcdoc iframe — its own styles,
# the demo player script and the buttons all keep working isolated.
home_page = (FRONTEND / "home.html").read_text(encoding="utf-8")
home = (
    '<iframe title="TAUT home" style="width:100%;height:860px;border:1px solid #444;'
    'border-radius:10px;background:#222" srcdoc="'
    + html.escape(home_page, quote=True)
    + '"></iframe>'
)
google_chat = tag_body(source, 'id="chat-google-apps-panel"')
google_agent = tag_body(source, 'id="agent-google-apps-panel"')
browser_chat = tag_body(source, 'id="chat-browser-agent-panel"')

html = f"""<!doctype html>
<html><head><meta charset="utf-8">
<title>TAUT harness</title>
<style>{css}</style>
<style>
  body {{ margin: 0; background: #181818; }}
  .harness {{ max-width: 1100px; margin: 0 auto; padding: 18px; display: flex; flex-direction: column; gap: 22px; }}
  .harness h2 {{ color: #9a9a9a; font: 600 13px Arial; letter-spacing: .08em; text-transform: uppercase; }}
  .window-body {{ display: block; overflow: visible; }}
</style>
</head><body>
<div class="harness">
  <section>{home}</section>
  <h2>Chat window &rarr; Browser tab (browser agent + Google apps)</h2>
  <section class="tool-window" style="display:flex">{browser_chat}{google_chat}</section>
  <h2>Agent window &rarr; Browser tab (Google apps)</h2>
  <section class="tool-window" style="display:flex">{google_agent}</section>
</div>
</body></html>"""

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT} ({len(html)} bytes)")
