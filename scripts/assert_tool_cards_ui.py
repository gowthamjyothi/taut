"""Layout assertions for the tool cards harness (runs with the real
styles.css and the real builders from index.html)."""

import json
import sys
import threading
import http.server
import socketserver
from pathlib import Path

from playwright.sync_api import sync_playwright

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_tool_cards_ui import HTML, card_js, share_js  # noqa: E402


def main() -> int:
    html = HTML.replace("__CARD_JS__", card_js()).replace("__SHARE_JS__", share_js())
    (FRONTEND / "cards-demo.html").write_text(html)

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
            page = browser.new_page(viewport={"width": 860, "height": 1250})
            page.goto(f"http://127.0.0.1:{port}/cards-demo.html")
            page.wait_for_timeout(400)

            def check(label, condition):
                checks.append((label, bool(condition)))

            # Cards exist and are laid out vertically in order.
            cards = page.locator("#cards .tool-card")
            check("five cards rendered", cards.count() == 5)

            mail_sent = page.locator(".mail-card.sent").first
            check("sent mail shows tick", mail_sent.locator(".mail-tick").count() == 1)
            check("sent mail says Sent",
                  "Sent" in mail_sent.locator(".mail-status").inner_text())
            # A running gmail_send renders its animated flow pipeline
            # (the live pipeline replaced the old static mail spinner).
            # The label is uppercased by CSS, so compare case-insensitively.
            sending_flow = page.locator(".flow-card:not(.done)").first
            sending_label = sending_flow.locator(".flow-label").inner_text().lower()
            check("sending mail runs the flow pipeline",
                  sending_flow.locator(".flow-node").count() >= 3
                  and "connecting" in sending_label)
            check("mail to row", "kartik@example.com"
                  in mail_sent.locator(".mail-to").inner_text())
            check("mail subject", "Demo moved"
                  in mail_sent.locator(".mail-subject").inner_text())

            source = page.locator(".sources-card").first
            check("source badge text",
                  "SOURCE 1 OF 3" in source.locator(".source-count").inner_text())
            check("source favicon img", source.locator(".source-favicon").count() == 1)
            check("source title",
                  "Caching guide" in source.locator(".source-title").inner_text())
            check("stack deck edges", page.evaluate(
                "getComputedStyle(document.querySelector("
                "'.sources-stack.has-stack'), '::before').content"
            ) != "none")
            check("flip next enabled", source.locator(
                ".sources-nav button").nth(1).is_enabled())
            check("flip prev disabled", not source.locator(
                ".sources-nav button").nth(0).is_enabled())
            # Flipping swaps the title.
            source.locator(".sources-nav button").nth(1).click()
            check("flip shows source 2", "SOURCE 2 OF 3" in source.locator(
                ".source-count").inner_text())
            check("flip swaps title", "How Next.js caching works"
                  in source.locator(".source-title").inner_text())

            read = page.locator(".line-card").first
            check("read card domain", "nextjs.org"
                  in read.locator(".line-link").inner_text())

            file_card = page.locator(".file-card").first
            check("file card name", file_card.locator(
                ".file-name").inner_text() == "README.md")
            check("file card ext badge", file_card.locator(
                ".file-icon").inner_text() == "MD")
            check("file card verb", "Created" in file_card.locator(
                ".file-sub").inner_text())
            check("file download href", file_card.locator(
                ".file-download").get_attribute("href")
                == "/api/chat/demo/file/README.md")

            # Response rides in its own bubble (the .text spec): a quiet
            # panel, thin gray rim, wide soft glow — on the RIGHT side.
            bubble = page.locator(".assistant-message").first
            bg = bubble.evaluate("el => getComputedStyle(el).backgroundImage")
            color = bubble.evaluate("el => getComputedStyle(el).backgroundColor")
            border = bubble.evaluate(
                "el => getComputedStyle(el).borderTopWidth + ' ' "
                "+ getComputedStyle(el).borderTopColor"
            )
            shadow = bubble.evaluate("el => getComputedStyle(el).boxShadow")
            bubble_side = bubble.evaluate("el => getComputedStyle(el).alignSelf")
            check(
                "response is the .text bubble",
                bg == "none"
                and color == "rgb(28, 28, 31)"
                and border == "1px rgb(102, 102, 102)"
                and shadow != "none"
                and bubble_side == "flex-end",
            )

            # User bubble: the .user spec — dark panel, thin white rim,
            # soft glow — on the LEFT side, so the exchange reads
            # left (user) / right (TAUT).
            user = page.locator(".user-message").first
            user_bg = user.evaluate("el => getComputedStyle(el).backgroundColor")
            user_border = user.evaluate(
                "el => getComputedStyle(el).borderTopWidth + ' ' "
                "+ getComputedStyle(el).borderTopColor"
            )
            user_side = user.evaluate("el => getComputedStyle(el).alignSelf")
            check(
                "user bubble is the .user spec on the left",
                user_bg == "rgb(37, 37, 40)"
                and user_border == "1px rgb(255, 255, 255)"
                and user_side == "flex-start",
            )

            # Share link: an SVG icon button on the far right of the
            # tab bar — no box, strokes inheriting the quiet gray.
            share = page.locator(".share-link").first
            share_bg = share.evaluate("el => getComputedStyle(el).backgroundColor")
            box = share.bounding_box()
            tab_bar = page.locator(".window-bar").first.bounding_box()
            check("share control is an svg icon",
                  share.locator("svg").count() == 1)
            check("share link is text (no box)",
                  share_bg in ("rgba(0, 0, 0, 0)", "transparent"))
            check("share link on the right",
                  box["x"] + box["width"] > tab_bar["x"] + tab_bar["width"] - 90)

            # Every card has non-zero size (nothing collapsed).
            sizes = page.evaluate(
                "Array.from(document.querySelectorAll('#cards .tool-card'))"
                ".map(el => el.getBoundingClientRect()).map(r => [r.width, r.height])")
            check("all cards sized", all(w > 100 and h > 30 for w, h in sizes))

            # The share page's own builders produce the same shapes, with
            # the share download endpoints wired in.
            share_file = page.evaluate("""
                () => {
                    const card = buildShareToolCard({
                        name: "create_file", status: "completed",
                        args: {path: "README.md"},
                        result: {path: "README.md", bytes: 420, created: true},
                    });
                    const holder = document.createElement("div");
                    holder.append(card);
                    document.body.append(holder);
                    return {
                        href: card.querySelector(".file-download").href,
                        name: card.querySelector(".file-name").textContent,
                    };
                }
            """)
            check("share file card endpoint",
                  share_file["href"].endswith("/api/share/demo/files/README.md"))
            check("share file card name", share_file["name"] == "README.md")
            browser.close()
        httpd.shutdown()

    (FRONTEND / "cards-demo.html").unlink()
    failed = [label for label, ok in checks if not ok]
    for label, ok in checks:
        print(("PASS " if ok else "FAIL ") + label)
    print(f"\n{len(checks) - len(failed)}/{len(checks)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
