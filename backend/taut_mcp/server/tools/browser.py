"""Browser tools for the TAUT MCP server.

The tools talk to the long-lived Chromium daemon that the backend owns
(``TAUT_BROWSER_DAEMON_URL`` + ``TAUT_BROWSER_DAEMON_TOKEN``). This
replaces the old desktop-only PyQt6 companion: the same Chromium
instance is shared between the agent (these MCP tools), the QA browser
lane, and the user (the live Browser view in the UI), so logins and tabs
persist across runs.

Token discipline: every tool returns a compact, capped payload — element
lists, page text, snippets, and console errors are truncated, and
screenshots are saved as files inside the workspace instead of inlining
base64 into the model context.
"""

import os
import re
import time
from urllib.parse import urlsplit

import httpx
from mcp.server.fastmcp import FastMCP

SCREENSHOT_DIR = "__browser_screenshots"


class BrowserToolError(RuntimeError):
    pass


class BrowserDaemonClient:
    """HTTP client for the backend-owned Chromium daemon."""

    def __init__(self, base_url: str, token: str):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(90.0, connect=3.0),
        )

    @classmethod
    def from_env(cls) -> "BrowserDaemonClient | None":
        base_url = os.getenv("TAUT_BROWSER_DAEMON_URL", "")
        token = os.getenv("TAUT_BROWSER_DAEMON_TOKEN", "")
        if not base_url or not token:
            return None
        return cls(base_url, token)

    async def health(self) -> bool:
        try:
            response = await self.client.get("/health")
        except httpx.HTTPError:
            return False
        return response.status_code == 200 and response.json().get("ok")

    async def call(self, action: str, **arguments):
        tab_id = arguments.pop("tab_id", None)
        payload = {"action": action, "arguments": arguments}
        if tab_id is not None:
            payload["tab_id"] = tab_id
        try:
            response = await self.client.post("/action", json=payload)
        except httpx.HTTPError as exc:
            raise BrowserToolError(f"Browser daemon request failed: {exc}") from exc
        if response.status_code != 200:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise BrowserToolError(f"Browser action failed: {detail}")
        return response.json()

    async def close(self):
        await self.client.aclose()


def _is_public_http_url(url: str) -> bool:
    parsed = urlsplit(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    import ipaddress

    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
    )


def _same_origin(url: str, preview_url: str):
    target = urlsplit(url)
    preview = urlsplit(preview_url)
    if target.scheme not in {"http", "https"} or not target.netloc:
        return False
    return (target.scheme, target.netloc) == (preview.scheme, preview.netloc)


def register_browser_tools(
    mcp: FastMCP,
    daemon: BrowserDaemonClient,
    preview_url: str = "",
    workspace_root=None,
):
    """Register the browser tool set.

    ``preview_url`` (the QA lane) keeps ``browser_navigate`` locked to the
    project preview origin; without it the tools still expose full
    internet browsing. ``workspace_root`` makes screenshots land inside
    the agent workspace so the chat preview can serve them.
    """

    def _screenshot_path() -> str:
        if workspace_root is not None:
            directory = workspace_root / SCREENSHOT_DIR
            directory.mkdir(parents=True, exist_ok=True)
            return str(directory / f"browser-{int(time.time() * 1000)}.jpg")
        return os.path.join(os.getenv("TEMP", "/tmp"), "taut-browser.jpg")

    @mcp.tool()
    async def browser_navigate(url: str) -> dict:
        """Navigate the active browser tab.

        While a project preview is running this stays inside the preview
        origin; otherwise any public http/https URL is allowed.
        """

        if not isinstance(url, str) or not url.strip() or len(url) > 2048:
            raise ValueError("A URL of at most 2048 characters is required")
        if preview_url:
            if not _same_origin(url, preview_url):
                raise ValueError(
                    "Browser navigation is restricted to this project's preview origin"
                )
        elif not _is_public_http_url(url):
            raise ValueError("Only public internet URLs can be opened")
        return await daemon.call("navigate", url=url)

    @mcp.tool()
    async def browser_open(url: str, label: str = "") -> dict:
        """Open any public internet URL in a new browser tab (like a real
        browser). Use this for research, documentation, and web apps the
        user is logged into — the tab shares the persistent profile."""

        if not isinstance(url, str) or not _is_public_http_url(url):
            raise ValueError("A public http/https URL is required")
        if not isinstance(label, str) or len(label) > 60:
            raise ValueError("The optional label must be at most 60 characters")
        return await daemon.call("open_tab", url=url, label=label or "browse")

    @mcp.tool()
    async def browser_search(query: str, max_results: int = 8) -> dict:
        """Search the web in a real browser tab and return the top results
        (title, URL, short snippet) — compact by design."""

        if not isinstance(query, str) or not query.strip() or len(query) > 400:
            raise ValueError("A search query of 1-400 characters is required")
        if not isinstance(max_results, int) or not 1 <= max_results <= 8:
            raise ValueError("max_results must be between 1 and 8")
        return await daemon.call("search", query=query, max_results=max_results)

    @mcp.tool()
    async def browser_read_page(selector: str = "", max_chars: int = 4000) -> dict:
        """Read the active page's visible text, condensed: whitespace
        collapsed and capped at max_chars (500-4000). Far cheaper than
        reading raw HTML. Optionally scope to a CSS selector."""

        if not isinstance(selector, str) or len(selector) > 512:
            raise ValueError("The optional selector must be at most 512 characters")
        if not isinstance(max_chars, int) or not 500 <= max_chars <= 4000:
            raise ValueError("max_chars must be between 500 and 4000")
        return await daemon.call("read_page", selector=selector, max_chars=max_chars)

    @mcp.tool()
    async def browser_tabs() -> dict:
        """List the open browser tabs (id, label, URL, title, active)."""

        return await daemon.call("list_tabs")

    @mcp.tool()
    async def browser_switch_tab(tab_id: str) -> dict:
        """Switch the active browser tab (and the live screencast) to tab_id."""

        if not isinstance(tab_id, str) or not re.fullmatch(r"tab-\d+", tab_id):
            raise ValueError("A tab id like 'tab-3' is required")
        return await daemon.call("switch_tab", tab_id=tab_id)

    @mcp.tool()
    async def browser_close_tab(tab_id: str) -> dict:
        """Close a browser tab by id."""

        if not isinstance(tab_id, str) or not re.fullmatch(r"tab-\d+", tab_id):
            raise ValueError("A tab id like 'tab-3' is required")
        return await daemon.call("close_tab", tab_id=tab_id)

    @mcp.tool()
    async def browser_click(selector: str) -> dict:
        """Click a visible element in the active tab using its CSS selector."""

        if not isinstance(selector, str) or not selector.strip() or len(selector) > 512:
            raise ValueError("A non-empty CSS selector of at most 512 characters is required")
        return await daemon.call("click", selector=selector)

    @mcp.tool()
    async def browser_fill(selector: str, value: str) -> dict:
        """Type text into an input, textarea, or select by CSS selector."""

        if not isinstance(selector, str) or not selector.strip() or len(selector) > 512:
            raise ValueError("A non-empty CSS selector of at most 512 characters is required")
        if not isinstance(value, str) or len(value) > 2000:
            raise ValueError("The value to type must be at most 2000 characters")
        return await daemon.call("fill", selector=selector, value=value)

    @mcp.tool()
    async def browser_read_elements(selector: str = "") -> dict:
        """List the active page's visible interactive elements (links,
        buttons, inputs, headings, images) with their text and short CSS
        selectors — capped at 40 elements."""

        if not isinstance(selector, str) or len(selector) > 512:
            raise ValueError("The optional container selector must be at most 512 characters")
        return await daemon.call("read_elements", selector=selector)

    @mcp.tool()
    async def browser_scroll(dx: int = 0, dy: int = 0, to: str = "") -> dict:
        """Scroll the active tab: by dx/dy pixels, or to 'top'/'bottom'."""

        if to not in {"", "top", "bottom"}:
            raise ValueError("The scroll target must be 'top' or 'bottom'")
        if not isinstance(dx, int) or not isinstance(dy, int):
            raise ValueError("Scroll offsets must be integers")
        if abs(dx) > 100_000 or abs(dy) > 100_000:
            raise ValueError("Scroll offsets are too large")
        return await daemon.call("scroll", dx=dx, dy=dy, to=to)

    @mcp.tool()
    async def browser_inspect() -> dict:
        """Read the active tab's title, URL, and a short text summary."""

        return await daemon.call("inspect")

    @mcp.tool()
    async def browser_console_errors() -> dict:
        """Return JavaScript console errors and page load failures (last 20)."""

        return await daemon.call("console_errors")

    @mcp.tool()
    async def browser_screenshot() -> dict:
        """Capture a JPEG screenshot of the active tab. The image is saved
        into the workspace (not returned inline) to keep tokens low."""

        return await daemon.call("screenshot", path=_screenshot_path())

    @mcp.tool()
    async def browser_gmail_status() -> dict:
        """Check whether a Gmail session is signed in inside the browser
        profile. If not, the user can sign in once through the live
        Browser view in the TAUT UI — it persists for later use."""

        return await daemon.call("gmail_status")

    @mcp.tool()
    async def browser_gmail_send(to: str, subject: str, body: str) -> dict:
        """Send an email through the browser's Gmail session (the user
        must have signed in once). Requires a valid recipient address."""

        if not isinstance(to, str) or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", to or ""):
            raise ValueError("A valid recipient email address is required")
        for label, value in (("subject", subject), ("body", body)):
            if not isinstance(value, str) or len(value) > 8000:
                raise ValueError(f"The {label} must be at most 8000 characters")
        return await daemon.call(
            "gmail_send", to=to, subject=subject or "", body=body or ""
        )
