"""Visual check of the tool cards against the real styles.css.

Builds a static page with the app's own DOM structure (user bubble,
tool cards, response without bubble) and screenshots it, so the card
renderings can be inspected before shipping.
"""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
OUT = Path("/tmp/render")
OUT.mkdir(parents=True, exist_ok=True)


def card_js() -> str:
    index = (FRONTEND / "index.html").read_text()
    start = index.index("const CARD_ICONS")
    end = index.index("async function send()")
    return index[start:end]


def share_js() -> str:
    share = (FRONTEND / "share.html").read_text()
    start = share.index("var ICONS")
    end = share.index("function render(data)")
    return share[start:end]


HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link rel="stylesheet" href="/css/styles.css">
<style>
  body { background: #2b2b2b; font: 15px/1.45 Arial, Helvetica, sans-serif;
         color: #eee; margin: 0; }
  .stage { display: flex; flex-direction: column; gap: 12px;
           padding: 24px; max-width: 760px; margin: 0 auto; }
  .window-bar { height: 40px; background: #1c1c1c; display: flex;
      align-items: flex-end; gap: 6px; padding: 0 10px;
      border-bottom: 1px solid #444; margin: 0 -24px 18px; }
  .window-tab { background: #222; color: #aaa; padding: 8px 16px;
      border-radius: 8px 8px 0 0; font-size: 14px; cursor: pointer; }
  .window-tab.active { background: #2b2b2b; color: white; }
</style>
</head>
<body>
<div class="stage">
  <div class="window-bar">
    <div class="window-tab active">Chat</div>
    <div class="window-tab">Preview</div>
    <div class="window-tab">Browser</div>
    <div class="window-tab">Files</div>
    <button type="button" class="share-link" aria-label="Share"><svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="18" cy="5" r="3"></circle><circle cx="6" cy="12" r="3"></circle><circle cx="18" cy="19" r="3"></circle><line x1="8.6" y1="10.6" x2="15.4" y2="6.4"></line><line x1="8.6" y1="13.4" x2="15.4" y2="17.6"></line></svg></button>
  </div>

  <div class="chat-messages" style="display:flex;flex-direction:column;gap:12px">
    <div class="chat-message user-message">email Kartik that the demo moved to Friday, then find the new Next.js caching docs and make a README</div>

    <div class="tool-cards" id="cards"></div>

    <div class="chat-message assistant-message markdown-body"><p>Done — the email went out, here are the docs I used, and the README is ready to download.</p></div>
    <div class="response-meta" style="display:flex;justify-content:flex-end"><span class="response-time">Dec 31, 09:24</span></div>
  </div>
</div>
<script>
window.SHARE_ID = "demo";
__CARD_JS__
// The share page's own builders (kept under an alias so both sets can be
// asserted side by side).
var buildShareToolCard = (function () {
__SHARE_JS__
  return buildToolCard;
})();

const cards = document.getElementById("cards");
const fileHref = path => "/api/chat/demo/file/" + path;

// 1. mail sent
cards.append(buildToolCard({
  name: "gmail_send", status: "completed", activity_id: "1",
  args: {to: "kartik@example.com", subject: "Demo moved to Friday",
         body: "Hi,\\nThe demo has moved to Friday at the usual time. Same room, same link.\\nThanks!"},
  result: {sent: true, to: ["kartik@example.com"], subject: "Demo moved to Friday"},
}, {fileHref}));

// 2. mail sending (live spinner state)
cards.append(buildToolCard({
  name: "gmail_send", status: "running", activity_id: "2",
  args: {to: "kartik@example.com", subject: "Demo moved to Friday",
         body: "Hi,\\nThe demo has moved to Friday at the usual time."},
}));

// 3. web search with a stack
cards.append(buildToolCard({
  name: "web_search", status: "completed", activity_id: "3",
  args: {query: "next.js caching docs"},
  result: {query: "next.js caching docs", sources: [
    {title: "Caching guide, Next.js docs", url: "https://nextjs.org/docs/app/building-your-application/caching",
     snippet: "Next.js caches by default to improve performance. This guide walks through every caching strategy."},
    {title: "How Next.js caching works in v15", url: "https://vercel.com/blog/nextjs-caching",
     snippet: "The App Router caching model explained with examples."},
    {title: "revalidatePath API reference", url: "https://nextjs.org/docs/app/api-reference/functions/revalidatePath",
     snippet: "Revalidate data cached on demand."},
  ]},
}, {fileHref}));

// 4. read card
cards.append(buildToolCard({
  name: "web_read", status: "completed", activity_id: "4",
  args: {url: "https://nextjs.org/docs/app/building-your-application/caching"},
  result: {url: "https://nextjs.org/docs/caching", title: "Caching guide"},
}, {fileHref}));

// 5. file card with download
cards.append(buildToolCard({
  name: "create_file", status: "completed", activity_id: "5",
  args: {path: "README.md"},
  result: {path: "README.md", bytes: 420, created: true},
}, {fileHref}));
</script>
</body>
</html>
"""


def main() -> int:
    import http.server
    import socketserver
    import threading

    html = HTML.replace("__CARD_JS__", card_js()).replace("__SHARE_JS__", share_js())
    (FRONTEND / "cards-demo.html").write_text(html)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(FRONTEND), **kwargs)

        def log_message(self, *args):
            pass

    with socketserver.TCPServer(("127.0.0.1", 8791), Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        errors = []
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 860, "height": 1250})
            page.on("console", lambda message: errors.append(message.text)
                    if message.type == "error" else None)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto("http://127.0.0.1:8791/cards-demo.html")
            page.wait_for_timeout(600)
            page.screenshot(path=str(OUT / "cards.png"), full_page=True)
            browser.close()
        httpd.shutdown()
    (FRONTEND / "cards-demo.html").unlink()
    if errors:
        print("PAGE ERRORS:")
        for error in errors:
            print(" -", error)
        return 1
    print("rendered:", OUT / "cards.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
