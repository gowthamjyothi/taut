"""The chat window's browser agent lane.

A separate LLM lane for the chat (no agent workspace): it drives the
same shared Chromium daemon the agent window uses, with the same
browser tools, so the user can chat with a real browser — open any
URL, read pages, click, fill, search, and report what it finds.

The tool surface mirrors ``taut_mcp.server.tools.browser`` (same
daemon actions, same validation) but executes straight against
``agents.browser_service`` — no MCP subprocess, no workspace, no
preview-origin lock: the chat lane browses the whole public internet.
"""

import os
import re

from agents.browser_service import BrowserServiceError, browser_service

# Mirrors the QA lane's history cap: the browser agent sees its last
# few exchanges, not the whole chat.
CHAT_BROWSER_AGENT_MAX_HISTORY = 12
CHAT_BROWSER_AGENT_MAX_TOOL_ROUNDS = 24

_CHAT_BROWSER_SCREENSHOT_DIR = os.path.join(
    os.getenv("TEMP", "/tmp"), "taut-chat-browser"
)


def _is_public_http_url(url) -> bool:
    """Imported lazily from the MCP browser tools so both lanes share
    exactly the same public-URL policy."""
    from taut_mcp.server.tools.browser import _is_public_http_url as check

    return check(url)


def chat_browser_agent_system_prompt(effort: str) -> str:
    return (
        "You are TAUT's browser agent for the chat window. You drive a "
        "real shared Chromium browser — the same session the user sees "
        "in the Browser tab, so every page you open appears live in the "
        "view and logins persist. "
        "Your tools: browser_open opens any public URL in a new tab, "
        "browser_navigate moves the active tab, browser_search runs a "
        "web search in a real tab, browser_read_page reads the visible "
        "text of the active page, browser_read_elements lists the "
        "clickable elements with CSS selectors, browser_click clicks, "
        "browser_fill types into inputs, browser_scroll scrolls, "
        "browser_inspect reads the title/URL/summary, browser_tabs / "
        "browser_switch_tab / browser_close_tab manage tabs, "
        "browser_console_errors reads JavaScript errors, and "
        "browser_screenshot captures the page. "
        "Act like a capable human browser user: when the user gives a "
        "URL or a task, actually open the page and read it before you "
        "answer — never invent page content and never claim a check you "
        "did not run. When asked to find loopholes or break a page, "
        "exercise it: click the controls, fill and submit forms, scroll "
        "the whole page, and check the console errors, then report "
        "concrete issues with evidence. When the user just asks a "
        "question, answer from the pages you opened, citing the URL. "
        "Private addresses (localhost, LAN IPs) cannot be opened; say "
        "so plainly if asked. "
        f"The requested reasoning effort is {effort}; respect it. Keep "
        "the answer concise and user-facing: short verdict or summary "
        "first, then a compact list of findings with the evidence."
    )


# --- OpenAI tool schemas (mirrors of the MCP browser tools) ---------------
# Each entry: function schema + the daemon action it maps to. The executor
# validates arguments exactly like the MCP tools do, then calls the daemon.

_CHAT_BROWSER_TOOL_SCHEMAS = {
    "browser_open": {
        "type": "function",
        "function": {
            "name": "browser_open",
            "description": (
                "Open any public internet URL in a new browser tab (like a "
                "real browser). Use this for pages the user asks to see, "
                "research, and docs — the tab appears live in the view."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public http/https URL"},
                    "label": {"type": "string", "description": "Optional tab label (max 60 chars)"},
                },
                "required": ["url"],
            },
        },
    },
    "browser_navigate": {
        "type": "function",
        "function": {
            "name": "browser_navigate",
            "description": "Navigate the active browser tab to a public http/https URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public http/https URL"},
                },
                "required": ["url"],
            },
        },
    },
    "browser_search": {
        "type": "function",
        "function": {
            "name": "browser_search",
            "description": (
                "Search the web in a real browser tab and return the top "
                "results (title, URL, short snippet)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query (1-400 chars)"},
                    "max_results": {"type": "integer", "description": "1-8 results"},
                },
                "required": ["query"],
            },
        },
    },
    "browser_read_page": {
        "type": "function",
        "function": {
            "name": "browser_read_page",
            "description": (
                "Read the active page's visible text, whitespace collapsed "
                "and capped (500-4000 chars). Optionally scope to a CSS selector."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {"type": "string", "description": "Optional CSS selector"},
                    "max_chars": {"type": "integer", "description": "500-4000"},
                },
                "required": [],
            },
        },
    },
    "browser_read_elements": {
        "type": "function",
        "function": {
            "name": "browser_read_elements",
            "description": (
                "List the active page's visible interactive elements (links, "
                "buttons, inputs, headings, images) with text and short CSS "
                "selectors — capped at 40 elements."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {"type": "string", "description": "Optional container selector"},
                },
                "required": [],
            },
        },
    },
    "browser_click": {
        "type": "function",
        "function": {
            "name": "browser_click",
            "description": "Click a visible element in the active tab using its CSS selector.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {"type": "string", "description": "CSS selector"},
                },
                "required": ["selector"],
            },
        },
    },
    "browser_fill": {
        "type": "function",
        "function": {
            "name": "browser_fill",
            "description": "Type text into an input, textarea, or select by CSS selector.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {"type": "string", "description": "CSS selector"},
                    "value": {"type": "string", "description": "Text to type (max 2000 chars)"},
                },
                "required": ["selector", "value"],
            },
        },
    },
    "browser_scroll": {
        "type": "function",
        "function": {
            "name": "browser_scroll",
            "description": "Scroll the active tab by dx/dy pixels, or to 'top'/'bottom'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dx": {"type": "integer", "description": "Horizontal pixels"},
                    "dy": {"type": "integer", "description": "Vertical pixels"},
                    "to": {"type": "string", "enum": ["", "top", "bottom"]},
                },
                "required": [],
            },
        },
    },
    "browser_inspect": {
        "type": "function",
        "function": {
            "name": "browser_inspect",
            "description": "Read the active tab's title, URL, and a short text summary.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "browser_tabs": {
        "type": "function",
        "function": {
            "name": "browser_tabs",
            "description": "List the open browser tabs (id, label, URL, title, active).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "browser_switch_tab": {
        "type": "function",
        "function": {
            "name": "browser_switch_tab",
            "description": "Switch the active browser tab (and the live view) to tab_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tab_id": {"type": "string", "description": "Tab id like 'tab-3'"},
                },
                "required": ["tab_id"],
            },
        },
    },
    "browser_close_tab": {
        "type": "function",
        "function": {
            "name": "browser_close_tab",
            "description": "Close a browser tab by id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tab_id": {"type": "string", "description": "Tab id like 'tab-3'"},
                },
                "required": ["tab_id"],
            },
        },
    },
    "browser_console_errors": {
        "type": "function",
        "function": {
            "name": "browser_console_errors",
            "description": "Return JavaScript console errors and page load failures (last 20).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "browser_screenshot": {
        "type": "function",
        "function": {
            "name": "browser_screenshot",
            "description": (
                "Capture a JPEG screenshot of the active tab; the file path "
                "is returned, not the image, to keep tokens low."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
}

CHAT_BROWSER_TOOLS: list[dict] = list(_CHAT_BROWSER_TOOL_SCHEMAS.values())

_TAB_ID_RE = re.compile(r"tab-\d+")


def _error(message: str) -> dict:
    return {"error": message}


async def execute_chat_browser_tool(name: str, arguments: dict) -> dict:
    """Validate and run one browser tool call on the shared daemon.

    Mirrors the argument validation of ``taut_mcp.server.tools.browser``
    so both lanes reject the same bad input, then dispatches to
    ``browser_service`` (the daemon's HTTP API). Validation problems and
    daemon failures both come back as ``{"error": ...}`` so the LLM can
    correct itself on the next round.
    """
    if name not in _CHAT_BROWSER_TOOL_SCHEMAS:
        return _error(f"Unknown browser tool: {name}")
    if not isinstance(arguments, dict):
        return _error("Browser tool arguments must be a JSON object")

    try:
        if name in {"browser_open", "browser_navigate"}:
            url = arguments.get("url")
            if not isinstance(url, str) or not url.strip() or len(url) > 2048:
                return _error("A URL of at most 2048 characters is required")
            if not _is_public_http_url(url):
                return _error("Only public internet URLs can be opened")
            if name == "browser_open":
                label = arguments.get("label", "")
                if not isinstance(label, str) or len(label) > 60:
                    return _error("The optional label must be at most 60 characters")
                return await browser_service.call(
                    "open_tab", url=url, label=label or "browse"
                )
            return await browser_service.call("navigate", url=url)

        if name == "browser_search":
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip() or len(query) > 400:
                return _error("A search query of 1-400 characters is required")
            max_results = arguments.get("max_results", 8)
            if not isinstance(max_results, int) or not 1 <= max_results <= 8:
                return _error("max_results must be between 1 and 8")
            return await browser_service.call(
                "search", query=query, max_results=max_results
            )

        if name == "browser_read_page":
            selector = arguments.get("selector", "")
            if not isinstance(selector, str) or len(selector) > 512:
                return _error("The optional selector must be at most 512 characters")
            max_chars = arguments.get("max_chars", 4000)
            if not isinstance(max_chars, int) or not 500 <= max_chars <= 4000:
                return _error("max_chars must be between 500 and 4000")
            return await browser_service.call(
                "read_page", selector=selector, max_chars=max_chars
            )

        if name in {"browser_read_elements", "browser_click", "browser_fill"}:
            selector = arguments.get("selector", "")
            if not isinstance(selector, str) or not selector.strip() or len(selector) > 512:
                return _error(
                    "A non-empty CSS selector of at most 512 characters is required"
                )
            if name == "browser_read_elements":
                return await browser_service.call("read_elements", selector=selector)
            if name == "browser_click":
                return await browser_service.call("click", selector=selector)
            value = arguments.get("value")
            if not isinstance(value, str) or len(value) > 2000:
                return _error("The value to type must be at most 2000 characters")
            return await browser_service.call("fill", selector=selector, value=value)

        if name == "browser_scroll":
            dx = arguments.get("dx", 0)
            dy = arguments.get("dy", 0)
            to = arguments.get("to", "")
            if to not in {"", "top", "bottom"}:
                return _error("The scroll target must be 'top' or 'bottom'")
            if not isinstance(dx, int) or not isinstance(dy, int):
                return _error("Scroll offsets must be integers")
            if abs(dx) > 100_000 or abs(dy) > 100_000:
                return _error("Scroll offsets are too large")
            return await browser_service.call("scroll", dx=dx, dy=dy, to=to)

        if name in {"browser_switch_tab", "browser_close_tab"}:
            tab_id = arguments.get("tab_id")
            if not isinstance(tab_id, str) or not _TAB_ID_RE.fullmatch(tab_id):
                return _error("A tab id like 'tab-3' is required")
            action = "switch_tab" if name == "browser_switch_tab" else "close_tab"
            return await browser_service.call(action, tab_id=tab_id)

        if name in {"browser_inspect", "browser_console_errors", "browser_tabs"}:
            action = {
                "browser_inspect": "inspect",
                "browser_console_errors": "console_errors",
                "browser_tabs": "list_tabs",
            }[name]
            return await browser_service.call(action)

        if name == "browser_screenshot":
            os.makedirs(_CHAT_BROWSER_SCREENSHOT_DIR, exist_ok=True)
            path = os.path.join(
                _CHAT_BROWSER_SCREENSHOT_DIR,
                f"browser-{int(__import__('time').time() * 1000)}.jpg",
            )
            return await browser_service.call("screenshot", path=path)

        return _error(f"Unhandled browser tool: {name}")
    except BrowserServiceError as exc:
        return _error(str(exc))
    except ValueError as exc:
        return _error(str(exc))
