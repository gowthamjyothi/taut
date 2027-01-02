#!/usr/bin/env python3
"""Drive the real web app in Chromium end to end: log in, create a chat,
send a message, and watch the response generate. Captures console
errors, page errors, failed requests — and checks the reply rendered
(including the color chips). Usage: python e2e_drive.py [port]"""

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PORT = sys.argv[1] if len(sys.argv) > 1 else "8877"
BASE = f"http://127.0.0.1:{PORT}"
OUT = Path("/tmp/render")
OUT.mkdir(parents=True, exist_ok=True)

PROMPT = "design a website palette"
EXPECTED_REPLY_MARK = "That is the full plan."

console_errors = []
page_errors = []
failed_requests = []

with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    page.on(
        "console",
        lambda msg: console_errors.append(msg.text)
        if msg.type == "error" else None,
    )
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on(
        "requestfailed",
        lambda req: failed_requests.append(f"{req.method} {req.url}: {req.failure}"),
    )

    # Log in through the dev route (sets the session cookie).
    page.goto(f"{BASE}/__dev_login")
    page.goto(f"{BASE}/")
    page.wait_for_load_state("networkidle")

    # Create a chat the way the UI does.
    page.evaluate("newChat()")
    page.wait_for_timeout(500)

    # Type and send the message.
    page.fill("#user", PROMPT)
    page.click("#panel-chat button:has-text(\"Send\")")

    # Wait for the reply bubble to fill with the full mock answer.
    deadline = time.time() + 30
    reply_text = ""
    while time.time() < deadline:
        reply_text = page.evaluate(
            """() => {
                const bubbles = document.querySelectorAll(
                    ".chat-message.assistant-message");
                return bubbles.length ? bubbles[bubbles.length - 1].innerText : "";
            }"""
        )
        if EXPECTED_REPLY_MARK in reply_text:
            break
        time.sleep(0.25)

    time.sleep(1.5)  # let complete/recommendations settle
    page.screenshot(path=str(OUT / "e2e-chat.png"), full_page=False)

    chips = page.evaluate(
        """() => {
            const bubbles = document.querySelectorAll(
                ".chat-message.assistant-message");
            const last = bubbles[bubbles.length - 1];
            return last ? last.querySelectorAll(".md-color").length : -1;
        }"""
    )
    reply_box = page.evaluate(
        """() => {
            const bubbles = document.querySelectorAll(
                ".chat-message.assistant-message");
            const last = bubbles[bubbles.length - 1];
            return last ? last.innerHTML.slice(0, 300) : "(no bubble)";
        }"""
    )
    browser.close()

print("=== RESULT ===")
print(f"reply generated:      {EXPECTED_REPLY_MARK in reply_text}")
print(f"color chips rendered: {chips}")
print(f"reply html head:      {reply_box[:200]}")
print(f"console errors:       {len(console_errors)}")
for e in console_errors[:5]:
    print(f"  [console] {e[:300]}")
print(f"page errors:          {len(page_errors)}")
for e in page_errors[:5]:
    print(f"  [pageerror] {e[:300]}")
print(f"failed requests:      {len(failed_requests)}")
for f in failed_requests[:5]:
    print(f"  [requestfailed] {f[:300]}")

ok = EXPECTED_REPLY_MARK in reply_text
print("E2E: " + ("PASS" if ok else "FAIL — response did not generate"))
sys.exit(0 if ok else 1)
