#!/usr/bin/env python3
"""Drive the MOBILE app (/mobile) in an emulated phone: open a chat,
send a message, watch the response generate. Captures errors."""

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PORT = sys.argv[1] if len(sys.argv) > 1 else "8877"
BASE = f"http://127.0.0.1:{PORT}"
OUT = Path("/tmp/render")

console_errors = []
page_errors = []

with sync_playwright() as pw:
    browser = pw.chromium.launch()
    ctx = browser.new_context(
        viewport={"width": 390, "height": 844},
        device_scale_factor=2,
        is_mobile=True,
        has_touch=True,
        user_agent=(
            "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
            "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 "
            "Mobile/15E148 Safari/604.1"
        ),
    )
    page = ctx.new_page()
    page.on(
        "console", lambda m: console_errors.append(m.text)
        if m.type == "error" else None
    )
    page.on("pageerror", lambda e: page_errors.append(str(e)))

    page.goto(f"{BASE}/__dev_login")
    page.goto(f"{BASE}/mobile")
    page.wait_for_load_state("networkidle")
    time.sleep(1)

    state = page.evaluate(
        """() => ({
            route: window.S ? S.route.name : null,
            hasInput: !!document.getElementById('chatInput'),
            title: (document.getElementById('viewTitle') || {}).textContent,
        })"""
    )
    print("after load:", state)

    # The mobile app opens on the home view; start a chat like the
    # + New Chat button does.
    page.evaluate("newChat()")
    page.wait_for_timeout(800)
    state = page.evaluate(
        """() => ({
            route: window.S ? S.route.name : null,
            input_visible: (() => {
                const el = document.getElementById('chatInput');
                return el ? el.offsetParent !== null : false;
            })(),
        })"""
    )
    print("after newChat():", state)

    page.fill("#chatInput", "design a website palette")
    page.click("#chatSend")

    deadline = time.time() + 30
    reply = ""
    while time.time() < deadline:
        reply = page.evaluate(
            """() => {
                const bubbles = document.querySelectorAll(
                    '.chat-message.assistant-message');
                return bubbles.length
                    ? bubbles[bubbles.length - 1].innerText : "";
            }"""
        )
        if "That is the full plan." in reply:
            break
        time.sleep(0.25)

    time.sleep(1.5)
    final = page.evaluate(
        """() => {
            const bubbles = document.querySelectorAll(
                '.chat-message.assistant-message');
            const last = bubbles[bubbles.length - 1];
            return {
                bubbles: bubbles.length,
                text: last ? last.innerText.slice(0, 200) : "",
                chips: last ? last.querySelectorAll('.md-color').length : 0,
                streaming: window.S ? !!S.chatStreaming : null,
            };
        }"""
    )
    page.screenshot(path=str(OUT / "e2e-mobile.png"))
    browser.close()

print("=== MOBILE RESULT ===")
ok = "That is the full plan." in final["text"]
print(f"reply generated: {ok}")
print(f"state: {final}")
print(f"console errors: {len(console_errors)}")
for e in console_errors[:8]:
    print(f"  [console] {e[:250]}")
print(f"page errors:  {len(page_errors)}")
for e in page_errors[:8]:
    print(f"  [pageerror] {e[:250]}")
print("MOBILE: " + ("PASS" if ok else "FAIL"))
