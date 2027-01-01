"""Visual + layout check of the generated-video UI (web + app + share).

A tool run that generated videos must render the player in the chat —
a card with <video controls> for each clip, the badge "Generated
video", and the file it was saved as — in the web app and the mobile
app, the Files tab must list saved clips with a compact player, and
the share page must rewrite the chat's local file URLs to the
read-only share endpoint. This harness runs the REAL builders from
index.html, mobile.html, and share.html against the real styles.css
and asserts the rendered page with a real (tiny) MP4.
"""

import shutil
import sys
import threading
import http.server
import socketserver
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
OUT = Path("/tmp/render")
OUT.mkdir(parents=True, exist_ok=True)

# A real 1-second 160x120 H.264 clip so <video> metadata genuinely
# loads (preload="metadata" must reach HAVE_METADATA).
CLIP = tempfile.NamedTemporaryFile(
    suffix=".mp4", prefix="taut-clip-", delete=False
)
CLIP.close()
subprocess.run(
    [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=1:size=160x120:rate=12",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", CLIP.name,
    ],
    check=True,
)
CLIP_PATH = Path(CLIP.name)


def span(text: str, start_marker: str, end_marker: str) -> str:
    """The JS slice from one marker to the next (both excluded)."""
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    return text[start:end]


def web_js() -> str:
    index = (FRONTEND / "index.html").read_text()
    return span(index, "const CARD_ICONS", "async function send()")


def web_files_js() -> str:
    index = (FRONTEND / "index.html").read_text()
    return span(index, "function isHtmlPath", "async function load_chat_files")


def mobile_js() -> str:
    mobile = (FRONTEND / "mobile.html").read_text()
    # el()'s tiny body: include its own closing brace.
    start = mobile.index("function el(")
    end = mobile.index("\n}", start) + 2
    el_block = mobile[start:end]
    cards = span(mobile, "function prettyToolName", "function upsertToolCard")
    return el_block + "\n" + cards


def share_js() -> str:
    share = (FRONTEND / "share.html").read_text()
    return span(share, "var ICONS", "function render(data)")


def mobile_css() -> str:
    mobile = (FRONTEND / "mobile.html").read_text()
    import re

    match = re.search(r"<style>(.*?)</style>", mobile, re.DOTALL)
    return match.group(1) if match else ""


HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link rel="stylesheet" href="/css/styles.css">
<script src="/js/markdown.js"></script>
<style>
  body { background: #161618; font: 15px/1.45 Arial, Helvetica, sans-serif;
         color: #eee; margin: 0; padding: 24px; }
  .stage { display: flex; flex-direction: column; gap: 12px;
           max-width: 760px; margin: 0 auto; }
  .mobile-stage { width: 390px; border: 8px solid #333; border-radius: 26px;
                  padding: 16px; background: #000; }
</style>
</head>
<body>
<div class="stage" id="web-stage">
  <div class="chat-message user-message">make a 5 second clip of a sunset</div>
  <div class="tool-cards" id="web-cards"></div>
  <div class="chat-files-panel">
    <ul class="chat-files-list" id="chat-files-list"></ul>
    <button type="button" id="chat-files-zip">Download all</button>
  </div>
</div>
<div class="mobile-stage" id="mobile-stage">
  <div class="tool-cards" id="mobile-cards"></div>
</div>
<div class="stage" id="share-stage" style="margin-top:24px">
  <div class="tool-cards" id="share-cards"></div>
</div>
<script>
window.SHARE_ID = "demo";
var buildWebToolCard = (function () {
__WEB_JS__
  return buildToolCard;
})();
var webRenderChatFiles = (function () {
__WEB_FILES_JS__
  return render_chat_files;
})();
var buildMobileToolCard = (function () {
__MOBILE_JS__
  return buildToolCard;
})();
var buildShareToolCard = (function () {
__SHARE_JS__
  return buildToolCard;
})();

// Stubs for globals render_chat_files reaches outside its own span.
var current_chat_id = "demo";
function renderChatPreviewSetup() {}
function loadChatPreview() {}
function switch_tab() {}

// 1. Web: a video tool run renders the player card.
document.getElementById("web-cards").append(buildWebToolCard({
  name: "mcp__videogen__create", status: "completed", activity_id: "1",
  args: {prompt: "a sunset over the sea"},
  videos: ["/CLIP_NAME", "https://cdn.example.com/two.mp4"]
}, {}));

// 2. Web: the Files tab lists the saved clip with a compact player.
webRenderChatFiles([
  {path: "README.md", bytes: 420},
  {path: "videos/generated-demo01.mp4", bytes: 5482},
], "preview-token", false);

// 3. Mobile: the same video tool run in the app's card.
document.getElementById("mobile-cards").append(buildMobileToolCard({
  name: "mcp__videogen__create", status: "completed", activity_id: "2",
  videos: ["/api/chat/demo/file/videos/generated-demo01.mp4"]
}, function (path) { return "/api/chat/demo/file/" + path; }));

// 4. Share: the public page rewrites the chat's local file URLs.
document.getElementById("share-cards").append(buildShareToolCard({
  name: "mcp__videogen__create", status: "completed",
  videos: ["/api/chat/demo/file/videos/generated-demo01.mp4"]
}));
</script>
<style>
__MOBILE_CSS__
</style>
</body>
</html>
"""


def main() -> int:
    clip_name = CLIP_PATH.name
    html = (
        HTML
        .replace("__WEB_JS__", web_js())
        .replace("__WEB_FILES_JS__", web_files_js())
        .replace("__MOBILE_JS__", mobile_js())
        .replace("__SHARE_JS__", share_js())
        .replace("/CLIP_NAME", "/" + clip_name)
        .replace("__MOBILE_CSS__", mobile_css())
    )
    # The clip rides along as a static file next to the demo page.
    shutil.copy(CLIP_PATH, FRONTEND / clip_name)
    demo = FRONTEND / "generated-videos-demo.html"
    demo.write_text(html)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(FRONTEND), **kwargs)

        def log_message(self, *args):
            pass

    checks = []
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as httpd:
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 900, "height": 1500})
            errors = []
            # Only real script errors fail the harness: the demo's
            # /api/share/... clip intentionally answers 404 here (the
            # backend is not part of this static page).
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{port}/generated-videos-demo.html")
            page.wait_for_timeout(1200)

            def check(label, condition):
                checks.append((label, bool(condition)))

            # Web player card.
            web_card = page.locator("#web-cards .generated-image-card")
            check("web: video tool renders the player card",
                  web_card.count() == 1)
            check("web: badge says generated video",
                  "GENERATED VIDEO" in web_card.locator(
                      ".generated-image-badge").inner_text())
            check("web: no prompt text on the video card",
                  "a sunset over" not in web_card.first.inner_text())
            players = web_card.locator(".generated-videos video")
            check("web: both clips render players", players.count() == 2)
            check("web: players have controls",
                  all(p.get_attribute("controls") is not None
                      for p in [players.nth(i) for i in range(2)]))
            check("web: the local clip's metadata really loads",
                  page.evaluate(
                      "document.querySelector('#web-cards "
                      ".generated-videos video').readyState") >= 1)
            check("web: each clip has an open link",
                  web_card.locator(".generated-video-open").count() == 2)
            check("web: remote clip keeps its hosted URL",
                  "https://cdn.example.com/two.mp4" in (
                      players.nth(1).get_attribute("src") or ""))
            # Files tab.
            files = page.locator("#chat-files-list li")
            check("web: files tab lists both entries", files.count() == 2)
            file_video = files.nth(1).locator("video.chat-file-video")
            check("web: the clip row carries a compact player",
                  file_video.count() == 1)
            check("web: the player points at the saved file",
                  "videos/generated-demo01.mp4" in (
                      file_video.first.get_attribute("src") or ""))
            check("web: text file has no player",
                  files.nth(0).locator("video.chat-file-video").count() == 0)

            # Mobile card.
            mobile_card = page.locator("#mobile-cards .generated-image-card")
            check("app: video tool renders the mobile player card",
                  mobile_card.count() == 1)
            mplayer = mobile_card.locator(".gen-videos video")
            check("app: player present with controls and playsinline",
                  mplayer.count() == 1
                  and mplayer.first.get_attribute("controls") is not None
                  and mplayer.first.get_attribute("playsinline") is not None)
            saved = mobile_card.locator(".gen-saved a")
            check("app: saved-to-files link present",
                  saved.count() == 1 and "videos/generated-demo01.mp4" in (
                      saved.first.get_attribute("href") or ""))
            check("app: saved note present",
                  "Saved to Files" in mobile_card.locator(
                      ".gen-saved").inner_text())

            # Share card.
            share_card = page.locator("#share-cards .generated-image-card")
            check("share: video tool renders the share player",
                  share_card.count() == 1)
            share_video = share_card.locator(".generated-videos video").first
            check("share: chat file URL rewritten to the share endpoint",
                  (share_video.get_attribute("src") or "").startswith(
                      "/api/share/demo/files/videos/"))
            check("share: player has controls",
                  share_video.get_attribute("controls") is not None)
            check("share: no page errors", not errors)

            page.screenshot(path=str(OUT / "generated-videos.png"), full_page=True)
            browser.close()
    httpd.shutdown()
    demo.unlink()
    (FRONTEND / clip_name).unlink()
    CLIP_PATH.unlink()

    failures = [label for label, ok in checks if not ok]
    for label, ok in checks:
        print(("  ok  " if ok else "FAIL  ") + label)
    if failures:
        print(f"\n{len(failures)} check(s) failed")
        return 1
    print(f"\n{len(checks)}/{len(checks)} checks passed")
    print("rendered:", OUT / "generated-videos.png")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    finally:
        CLIP_PATH.unlink(missing_ok=True)
