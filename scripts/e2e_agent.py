#!/usr/bin/env python3
"""Drive the AGENT tab end to end: create an agent, send a prompt, wait
for the agent's full reply (the mock LLM's answer, with its hex colors
rendering as chips). Captures console/page errors along the way.

Run with the rig: python scripts/e2e_mock_llm.py (8765) and
python scripts/e2e_server.py (8877) first, then this script."""

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PORT = sys.argv[1] if len(sys.argv) > 1 else "8877"
BASE = f"http://127.0.0.1:{PORT}"
OUT = Path("/tmp/render")

PROMPT = "build a small html page"
EXPECTED_MARK = "That is the full plan."

console_errors = []
page_errors = []

with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    page.on(
        "console", lambda m: console_errors.append(m.text)
        if m.type == "error" else None
    )
    page.on("pageerror", lambda e: page_errors.append(str(e)))

    page.goto(f"{BASE}/__dev_login")
    page.goto(f"{BASE}/")
    page.wait_for_load_state("networkidle")

    page.evaluate("newAgent()")
    page.wait_for_timeout(800)
    if not page.evaluate("!!document.getElementById('agent-user')"):
        raise SystemExit("agent composer did not open after newAgent()")

    page.fill("#agent-user", PROMPT)
    page.click("#agent-send-button")

    deadline = time.time() + 60
    reply = ""
    while time.time() < deadline:
        reply = page.evaluate(
            """() => {
                const bubbles = document.querySelectorAll(
                    '.agent-messages .assistant-message');
                return bubbles.length
                    ? bubbles[bubbles.length - 1].innerText : "";
            }"""
        )
        if EXPECTED_MARK in reply:
            break
        time.sleep(0.5)

    time.sleep(1)
    final = page.evaluate(
        """() => {
            const bubbles = document.querySelectorAll(
                '.agent-messages .assistant-message');
            const last = bubbles[bubbles.length - 1];
            return {
                bubbles: bubbles.length,
                text: last ? last.innerText.slice(0, 200) : "",
                chips: last ? last.querySelectorAll('.md-color').length : 0,
            };
        }"""
    )
    page.screenshot(path=str(OUT / "e2e-agent.png"))
    browser.close()

print("=== AGENT RESULT ===")
ok = EXPECTED_MARK in final["text"]
print(f"reply generated: {ok}")
print(f"state: {final}")
print(f"console errors: {len(console_errors)}")
for e in console_errors[:5]:
    print(f"  [console] {e[:300]}")
print(f"page errors:  {len(page_errors)}")
for e in page_errors[:5]:
    print(f"  [pageerror] {e[:300]}")
print("AGENT: " + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
