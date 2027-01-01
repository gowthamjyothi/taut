"""Visual + layout check of the generated-image UI (web + app + share).

A tool run that generated pictures must render the picture itself in
the chat — a big gallery card with the file it was saved as — in the
web app and the mobile app, markdown replies must show ![alt](url)
pictures as real <img> tags, and the Files tab must list saved pictures
with a thumbnail. This harness runs the REAL builders from index.html,
mobile.html, share.html, and js/markdown.js against the real styles.css
and asserts the rendered page.
"""

import re
import sys
import threading
import http.server
import socketserver
from pathlib import Path

from playwright.sync_api import sync_playwright

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
OUT = Path("/tmp/render")
OUT.mkdir(parents=True, exist_ok=True)

ONE_PIXEL_PNG = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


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
  <div class="chat-message user-message">draw me a red panda holding a coffee</div>
  <div class="tool-cards" id="web-cards"></div>
  <div class="chat-message assistant-message markdown-body" id="web-reply"></div>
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
// (chat_preview_token_value and chat_html_seen are declared inside the
// extracted files span itself.)
var current_chat_id = "demo";
function renderChatPreviewSetup() {}
function loadChatPreview() {}
function switch_tab() {}

// 1. Web: an image tool run renders the picture as the card.
document.getElementById("web-cards").append(buildWebToolCard({
  name: "mcp__imggen__create", status: "completed", activity_id: "1",
  args: {prompt: "a red panda holding a coffee"},
  images: ["/icons/mobile-icon-192.png", "__ONE_PIXEL__"]
}, {}));

// 2. Web: a markdown reply's picture renders as a real <img>.
document.getElementById("web-reply").innerHTML = renderMarkdown(
  "Here is your picture:\\n\\n![a red panda](http://127.0.0.1:PORT/icons/mobile-icon-512.png)\\n\\nEnjoy!"
);

// 3. Web: the Files tab lists the saved picture with a thumbnail.
webRenderChatFiles([
  {path: "README.md", bytes: 420},
  {path: "images/generated-demo01.png", bytes: 8137},
], "preview-token", false);

// 4. Mobile: the same image tool run in the app's card.
document.getElementById("mobile-cards").append(buildMobileToolCard({
  name: "mcp__imggen__create", status: "completed", activity_id: "2",
  images: ["/icons/mobile-icon-192.png",
           "/api/chat/demo/file/images/generated-demo01.png"]
}, function (path) { return "/api/chat/demo/file/" + path; }));

// 5. Share: the public page rewrites the chat's local file URLs.
document.getElementById("share-cards").append(buildShareToolCard({
  name: "mcp__imggen__create", status: "completed",
  images: ["/api/chat/demo/file/images/generated-demo01.png"]
}));
</script>
<style>
__MOBILE_CSS__
</style>
</body>
</html>
"""


def main() -> int:
    html = (
        HTML
        .replace("__WEB_JS__", web_js())
        .replace("__WEB_FILES_JS__", web_files_js())
        .replace("__MOBILE_JS__", mobile_js())
        .replace("__SHARE_JS__", share_js())
        .replace("__ONE_PIXEL__", ONE_PIXEL_PNG)
        .replace("__MOBILE_CSS__", mobile_css())
    )
    demo = FRONTEND / "generated-images-demo.html"
    demo.write_text(html)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(FRONTEND), **kwargs)

        def log_message(self, *args):
            pass

    checks = []
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as httpd:
        port = httpd.server_address[1]
        html_fixed = html.replace("PORT", str(port))
        demo.write_text(html_fixed)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 900, "height": 1500})
            errors = []
            # Only real script errors fail the harness: the demo's
            # /api/share/... picture intentionally answers 404 here (the
            # backend is not part of this static page).
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{port}/generated-images-demo.html")
            page.wait_for_timeout(600)

            def check(label, condition):
                checks.append((label, bool(condition)))

            # Web gallery card.
            web_card = page.locator("#web-cards .generated-image-card")
            check("web: image tool renders the generated-image card",
                  web_card.count() == 1)
            check("web: no prompt text on the image card",
                  "a red panda holding" not in web_card.first.inner_text())
            check("web: gallery shows both pictures",
                  web_card.locator(".generated-images img").count() == 2)
            check("web: badge present",
                  "GENERATED IMAGE" in web_card.locator(
                      ".generated-image-badge").inner_text())
            check("web: pictures render with size",
                  all(img["natural_width"] > 0 for img in page.evaluate(
                      "Array.from(document.querySelectorAll("
                      "'#web-cards .generated-images img'))"
                      ".map(img => ({natural_width: img.naturalWidth}))")))
            check("web: data-url picture kept renderable",
                  page.evaluate(
                      "document.querySelectorAll('#web-cards "
                      ".generated-images img')[1].src.startsWith('data:image/')"))
            # Markdown picture.
            reply_img = page.locator("#web-reply img.md-image")
            check("web: markdown picture renders as img",
                  reply_img.count() == 1)
            check("web: markdown img loads",
                  page.evaluate(
                      "document.querySelector('#web-reply img.md-image')"
                      ".naturalWidth") > 0)
            check("web: markdown link text not left behind",
                  "![" not in page.locator("#web-reply").inner_text())
            # Files tab.
            files = page.locator("#chat-files-list li")
            check("web: files tab lists both entries", files.count() == 2)
            check("web: picture row has a thumbnail",
                  files.nth(1).locator("img.chat-file-thumb").count() == 1)
            check("web: thumbnail href points at the saved file",
                  "images/generated-demo01.png" in files.nth(1).locator(
                      "a").first.get_attribute("href"))
            check("web: text file has no thumbnail",
                  files.nth(0).locator("img.chat-file-thumb").count() == 0)

            # Mobile card.
            mobile_card = page.locator("#mobile-cards .generated-image-card")
            check("app: image tool renders the mobile image card",
                  mobile_card.count() == 1)
            check("app: gallery shows the pictures",
                  mobile_card.locator(".gen-images img").count() == 2)
            saved = mobile_card.locator(".gen-saved a")
            check("app: saved-to-files link present",
                  saved.count() == 1 and "images/generated-demo01.png" in (
                      saved.first.get_attribute("href") or ""))
            check("app: saved note present",
                  "Saved to Files" in mobile_card.locator(
                      ".gen-saved").inner_text())

            # Share card.
            share_card = page.locator("#share-cards .generated-image-card")
            check("share: image tool renders the share gallery",
                  share_card.count() == 1)
            share_img = share_card.locator(".generated-images img").first
            check("share: chat file URL rewritten to the share endpoint",
                  (share_img.get_attribute("src") or "").startswith(
                      "/api/share/demo/files/images/"))
            check("share: no page errors", not errors)

            page.screenshot(path=str(OUT / "generated-images.png"), full_page=True)
            browser.close()
    httpd.shutdown()
    demo.unlink()

    failures = [label for label, ok in checks if not ok]
    for label, ok in checks:
        print(("  ok  " if ok else "FAIL  ") + label)
    if failures:
        print(f"\n{len(failures)} check(s) failed")
        return 1
    print(f"\n{len(checks)}/{len(checks)} checks passed")
    print("rendered:", OUT / "generated-images.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
