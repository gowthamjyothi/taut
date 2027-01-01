#!/usr/bin/env python3
"""Static checks for the Google tools placement and the home screen in
frontend/index.html + frontend/home.html.

The Google tools (Gmail, Tasks, Calendar) run in the MAIN chat as
normal chat tools — there is NO separate Google panel in the chat
window's Browser tab (that tab is browsers-only); the agent window
keeps its Browser-tab Google apps lane. The home screen is the full
/home page (cards + demo player) embedded in an iframe whose buttons
postMessage the app. These greps fail loudly when a refactor silently
drops any leg of that structure.

Run from anywhere:
    python scripts/check_browser_google_front.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend" / "index.html"
HOME = ROOT / "frontend" / "home.html"

CHECKS = []


def check(name):
    def register(fn):
        CHECKS.append((name, fn))
        return fn
    return register


# --- The home screen: the full /home page in an iframe ---------------------


@check("the app shows the /home page in the home screen iframe")
def _home_iframe(source):
    home = _tag_body(source, '<div class="home-screen" id="home-screen">')
    return 'src="/home"' in home and 'id="home-frame"' in home


@check("the app listens for the home page's button messages")
def _home_listener(source):
    return (
        'addEventListener("message"' in source
        and 'data.taut !== "chat"' in source
        and 'data.taut !== "agent"' in source
        and "startChatExample" in source
        and "startAgentExample" in source
    )


@check("the home page has no <video> elements")
def _home_no_videos(_source):
    home_page = HOME.read_text(encoding="utf-8")
    return "<video" not in home_page and "gemini_generated_video" not in home_page


@check("the home page shows the SVG icon cards and the demo player")
def _home_icon_cards(_source):
    home_page = HOME.read_text(encoding="utf-8")
    for label in ("Live Info", "Create Applications", "GitHub"):
        if label not in home_page:
            return False
    return (
        # Four feature cards today (Live Info, Create Applications,
        # GitHub, Google Apps) — each carries its inline SVG, and the
        # demo players add more: assert a floor, not an exact count.
        home_page.count("<svg") >= 4
        and 'id="player"' in home_page
        and 'class="cards"' in home_page
    )


@check("the home page buttons bridge to the app via postMessage")
def _home_bridge(_source):
    home_page = HOME.read_text(encoding="utf-8")
    return (
        "parent.postMessage({taut:b.dataset.kind" in home_page
        and 'data-kind="chat"' in home_page
        and 'data-kind="agent"' in home_page
    )


# --- Google tools: normal chat tools; the agent keeps its lane --------------


@check("the chat window's Browser tab has NO separate Google apps panel")
def _chat_panel_removed(source):
    return (
        "chat-google" not in source
        and "ChatGoogleAgent" not in source
        and "chat_google_agent" not in source
    )


@check("the main chat composer hints at the Gmail tool")
def _chat_hint(source):
    return (
        "or send an email from your Gmail" in source
        and 'id="user"' in source
    )


@check("agent window Browser tab has the Google apps panel")
def _agent_panel(source):
    panel = _tag_body(source, 'id="agent-google-apps-panel"')
    return (
        "Google apps" in panel
        and 'id="agent-google-usecase"' in panel
        and 'id="agent-google-agent-messages"' in panel
        and 'id="agent-google-agent-input"' in panel
        and 'sendAgentGoogleAgentMessage()' in panel
    )


@check("the dropdown lists every Gmail/Tasks/Calendar use case")
def _use_case_list(source):
    in_cases = _array_body(source, "const GOOGLE_USE_CASES = [")
    if not in_cases:
        return False
    return all(
        f'value: "{tool}"' in in_cases
        for tool in (
            "gmail_search",
            "gmail_read",
            "gmail_send",
            "gmail_reply",
            "tasks_list",
            "tasks_create",
            "tasks_complete",
            "calendar_list_events",
            "calendar_create_event",
        )
    )


@check("every use case template mentions what it drives")
def _use_case_templates(source):
    in_cases = _array_body(source, "const GOOGLE_USE_CASES = [")
    return (
        "Send an email for me." in in_cases
        and "Search my Gmail for: " in in_cases
        and "Create a Google Task." in in_cases
        and "Create a Google Calendar event." in in_cases
    )


@check("the dropdown still populates the agent's select")
def _populate_selects(source):
    in_populate = _function_body(source, "function populateGoogleUseCases")
    return (
        '.google-usecase-select' in in_populate
        and "optgroup" in in_populate
    )


@check("agent lane talks to /api/agents/{id}/google_agent")
def _agent_endpoints(source):
    in_load = _function_body(source, "async function loadAgentGoogleAgentHistory")
    in_run = _function_body(source, "async function runAgentGoogleAgent")
    return (
        '"/api/agents/" + encodeURIComponent(agent_id) + "/google_agent"' in in_load
        and '"/api/agents/" + encodeURIComponent(agent_id) + "/google_agent"' in in_run
    )


@check("the agent lane streams the google_agent events")
def _streams_events(source):
    in_run = _function_body(source, "async function runAgentGoogleAgent")
    return (
        '"google_agent_delta"' in in_run
        and '"google_agent_message"' in in_run
    )


@check("the lane offers the Google login when it is not connected")
def _login_prompt(source):
    in_error = _function_body(source, "function renderGoogleAgentError")
    return (
        "/api/auth/google" in in_error
        and "Login with Google" in in_error
    )


@check("the agent Browser tab loads its Google lane history when opened")
def _history_hooks(source):
    in_chat = _function_body(source, "function openChatBrowser")
    in_agent = _function_body(source, "async function openAgentBrowser")
    return (
        "loadChatGoogleAgentHistory" not in in_chat
        and "loadAgentGoogleAgentHistory(agent_id)" in in_agent
    )


@check("closing a chat leaves no dangling Google lane state")
def _close_reset(source):
    in_close = _function_body(source, "function close_chat(")
    return "chat_google_agent_loaded_chat" not in in_close


# --- Logout ------------------------------------------------------------------


@check("the Your Works menu links the logout endpoint")
def _logout_link(source):
    menu = _tag_body(source, 'class="works-menu" id="works-menu"')
    return 'href="/api/auth/logout"' in menu


def _function_body(source, signature):
    """The text of one function (brace matching, no parsing games)."""
    start = source.find(signature)
    if start == -1:
        return ""
    paren = source.find("(", start)
    close = source.find(")", paren)
    cursor = source.find("{", close)
    depth = 0
    for position in range(cursor, len(source)):
        if source[position] == "{":
            depth += 1
        elif source[position] == "}":
            depth -= 1
            if depth == 0:
                return source[start:position + 1]
    return source[start:]


def _array_body(source, signature):
    """The text of one `const NAME = [...]` array literal."""
    start = source.find(signature)
    if start == -1:
        return ""
    cursor = source.find("[", start)
    depth = 0
    for position in range(cursor, len(source)):
        if source[position] == "[":
            depth += 1
        elif source[position] == "]":
            depth -= 1
            if depth == 0:
                return source[start:position + 1]
    return source[start:]


def _tag_body(source, marker):
    """The text of the HTML element containing the marker (attribute
    order agnostic): its opening tag, all children, and its closing tag."""
    position = source.find(marker)
    if position == -1:
        return ""
    # A marker that starts with "<" already points at the opening tag;
    # otherwise the opening "<" sits just before the marker.
    if source[position] == "<":
        start = position
    else:
        start = source.rfind("<", 0, position + 1)
    if start == -1:
        return ""
    # The element's tag name (div, section, ...).
    name_end = start + 1
    while name_end < len(source) and (
        source[name_end].isalnum() or source[name_end] == "-"
    ):
        name_end += 1
    tag_name = source[start + 1:name_end]
    if not tag_name:
        return ""
    open_tag_end = source.find(">", position)
    if open_tag_end == -1:
        return ""
    depth = 1
    cursor = open_tag_end + 1
    while cursor < len(source):
        opening = source.find(f"<{tag_name}", cursor)
        closing = source.find(f"</{tag_name}", cursor)
        if closing == -1:
            return source[start:]
        if opening != -1 and opening < closing:
            depth += 1
            cursor = opening + len(tag_name) + 1
        else:
            depth -= 1
            close_end = closing + len(tag_name) + 3
            if depth == 0:
                return source[start:close_end]
            cursor = close_end
    return source[start:]


def main():
    source = FRONTEND.read_text(encoding="utf-8")
    failed = 0
    for name, verify in CHECKS:
        if verify(source):
            print(f"  ok  {name}")
        else:
            failed += 1
            print(f"FAIL  {name}")
    print()
    print(f"{len(CHECKS) - failed}/{len(CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
