"""Playwright Chromium engine behind the TAUT browser daemon.

Design goals:

* **Persistent identity** — one ``launch_persistent_context`` user-data
  directory so cookies and Gmail logins survive daemon restarts.
* **Live visibility** — every tab is driven through CDP screencast frames
  that are broadcast to SSE subscribers, so the user watches the agent
  browse in real time and can take over by injecting input events.
* **Token efficiency** — nothing that goes back to an LLM is unbounded:
  element lists, page text, search results, and console errors are all
  capped, and screenshots are saved as files instead of being inlined as
  base64 into the model context.
* **Internet browsing** — the engine can open any public URL, run a web
  search inside a real tab, and read pages back as condensed text.
"""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import os
import re
import sys
import time
from collections import deque
from pathlib import Path
from urllib.parse import quote_plus, urlsplit

from playwright.async_api import async_playwright, Error as PlaywrightError

# A wider, taller Chromium window: pages render with more of their
# real layout visible in the live view (was 1280x800).
DEFAULT_VIEWPORT = (1440, 900)
SCREENCEAST_QUALITY = 60

# --- Token optimization caps (everything an LLM can see) --------------------
MAX_ELEMENTS = 40
MAX_ELEMENT_TEXT = 80
MAX_PAGE_CHARS = 4000
MIN_PAGE_CHARS = 500
MAX_SEARCH_RESULTS = 8
MAX_SEARCH_SNIPPET = 200
MAX_INSPECT_TEXT = 500
MAX_CONSOLE_ERRORS = 20
MAX_CONSOLE_LINE = 300
MAX_TABS = 12

SEARCH_URL = "https://lite.duckduckgo.com/lite/"
GMAIL_URL = "https://mail.google.com/mail/"
GMAIL_COMPOSE_URL = "https://mail.google.com/mail/?view=cm&fs=1&tf=1"


def _log(message: str):
    """Phase diagnostics on stderr: the backend's fail-soft error message
    (and the Render log tail) shows exactly where a boot went wrong."""
    print(f"[browser-daemon] {message}", file=sys.stderr, flush=True)


def _browsers_path_hint() -> str:
    """Where Playwright looks for its downloaded browsers on this host."""
    override = os.getenv("PLAYWRIGHT_BROWSERS_PATH")
    if override:
        return override
    if sys.platform == "win32":
        return os.path.join(
            os.getenv("LOCALAPPDATA", ""), "ms-playwright"
        )
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Caches/ms-playwright")
    return os.path.expanduser("~/.cache/ms-playwright")


class BrowserError(RuntimeError):
    pass


def _is_http_url(url: str) -> bool:
    parsed = urlsplit(url.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _is_public_http_url(url: str) -> bool:
    """Public http/https only: no localhost, private, or link-local hosts."""
    if not _is_http_url(url):
        return False
    host = urlsplit(url.strip()).hostname or ""
    host = host.lower()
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


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


class _Tab:
    def __init__(self, tab_id: str, page, label: str):
        self.id = tab_id
        self.page = page
        self.label = label
        self.title = ""
        self.cdp = None
        self.screencasting = False
        self.console: deque[str] = deque(maxlen=50)
        # The newest screencast frame event for this tab. New subscribers
        # (and viewers switching back to the tab) get it replayed instead
        # of staring at a blank view until the page happens to change.
        self.last_frame = None


_READ_ELEMENTS_JS = """
(scope) => {
  const selectorFor = (el) => {
    const tag = el.tagName.toLowerCase();
    const parts = [tag];
    if (el.id) { parts.push('#' + el.id); return parts.join(''); }
    if (el.classList && el.classList.length) {
      const cls = [...el.classList].slice(0, 2).map(c => '.' + c).join('');
      parts.push(cls);
    }
    const parent = el.parentElement;
    if (parent) {
      const same = [...parent.children].filter(
        (c) => c.tagName === el.tagName
      );
      const index = same.indexOf(el) + 1;
      if (same.length > 1 || (!el.classList.length && !el.id)) {
        parts.push(':nth-of-type(' + index + ')');
      }
    }
    return parts.join('');
  };
  const visible = (el) => {
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;
    const style = window.getComputedStyle(el);
    return style.visibility !== 'hidden' && style.display !== 'none';
  };
  const root = scope && document.querySelector(scope) ? document.querySelector(scope) : document;
  const nodes = root.querySelectorAll(
    'a[href], button, input, textarea, select, h1, h2, h3, img[alt]'
  );
  const out = [];
  for (const el of nodes) {
    if (!visible(el)) continue;
    if (el.closest('script, style, noscript')) continue;
    const text = (el.value !== undefined && el.value !== ''
      ? el.value
      : el.innerText || el.alt || ''
    ).trim().replace(/\\s+/g, ' ');
    const attrs = {};
    if (el.tagName === 'INPUT') {
      attrs.type = el.type || 'text';
      attrs.name = el.name || '';
      attrs.placeholder = el.placeholder || '';
    }
    if (el.tagName === 'A') attrs.href = el.href;
    if (el.tagName === 'IMG') attrs.src = el.src;
    out.push({
      tag: el.tagName.toLowerCase(),
      selector: selectorFor(el),
      text: text.slice(0, 120),
      attrs,
    });
    if (out.length >= 120) break;
  }
  return out;
}
"""


class BrowserEngine:
    """Owns the Chromium instance, its tabs, and the screencast bus."""

    # Engine lifecycle states surfaced through /health so the backend
    # can tell "still booting" (a slow first-run Chromium download) apart
    # from "failed with this reason" without scraping stderr.
    STATE_IDLE = "idle"
    STATE_STARTING = "starting"
    STATE_READY = "ready"
    STATE_FAILED = "failed"

    def __init__(self, profile_dir: str | Path, viewport=DEFAULT_VIEWPORT):
        self.profile_dir = Path(profile_dir)
        self.viewport = viewport
        self._state = self.STATE_IDLE
        self._start_error = ""
        self._playwright = None
        self._context = None
        self._tabs: dict[str, _Tab] = {}
        self._order: list[str] = []
        self._active: str | None = None
        self._lock = asyncio.Lock()
        self._subscribers: list[asyncio.Queue] = []
        self._seq = 0
        self._started_at = time.monotonic()
        self._next_id = 1

    # --- lifecycle ---------------------------------------------------------

    async def start(self):
        if self._context is not None:
            return
        self._state = self.STATE_STARTING
        self._start_error = ""
        try:
            self.profile_dir.mkdir(parents=True, exist_ok=True)
            _log(
                f"engine booting: browsers_path={_browsers_path_hint()} "
                f"profile={self.profile_dir}"
            )
            self._playwright = await async_playwright().start()
            try:
                await self._launch()
            except PlaywrightError as exc:
                if "Executable doesn't exist" not in str(exc):
                    raise
                # First boot on a host whose build never downloaded
                # Chromium (for example a Render service whose dashboard
                # build command predates the browser, or a browser cache
                # that did not carry over). Download it now, then retry
                # the launch once. The app server starts this daemon in
                # the background, so a slow download delays only browser
                # features, never the port.
                _log(f"chromium executable missing: {exc}")
                await self._install_chromium()
                await self._launch()
        except Exception as exc:
            self._mark_failed(exc)
            raise
        self._state = self.STATE_READY
        _log("engine ready")

    def _mark_failed(self, exc: Exception):
        self._state = self.STATE_FAILED
        self._start_error = str(exc)
        _log(f"engine failed to start: {exc}")

    async def _launch(self):
        # Lean-headless set: none of these change what pages render, they
        # only drop background work Chromium would otherwise keep doing
        # (component update pings, service-worker networking, sync, the
        # first-run flow, audio threads). The renderer cap matters most
        # on a memory-capped host (Render's 512MB starter): page memory
        # lives in renderer processes, and a shared tab strip does not
        # need one process per site instance.
        args = [
            "--disable-dev-shm-usage",
            "--disable-gpu",
            "--disable-component-update",
            "--disable-background-networking",
            "--disable-sync",
            "--disable-default-apps",
            "--mute-audio",
            "--no-first-run",
            "--renderer-process-limit=4",
        ]
        if os.name == "posix":
            args.append("--no-sandbox")
        self._context = await self._playwright.chromium.launch_persistent_context(
            str(self.profile_dir),
            headless=True,
            viewport={"width": self.viewport[0], "height": self.viewport[1]},
            args=args,
        )
        self._context.on("page", self._on_page_added)
        for page in self._context.pages:
            await self._register_page(page, "restored")

    async def _install_chromium(self):
        print(
            "[browser-daemon] chromium executable missing; "
            "downloading it now (first boot only)",
            file=sys.stderr,
            flush=True,
        )
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "playwright",
            "install",
            "chromium",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            exit_code = await asyncio.wait_for(process.wait(), timeout=600)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise PlaywrightError(
                "Chromium download timed out after 600 seconds"
            ) from None
        if exit_code != 0:
            raise PlaywrightError(
                f"'playwright install chromium' failed with exit code {exit_code}"
            )

    async def stop(self):
        context, playwright = self._context, self._playwright
        self._context, self._playwright = None, None
        self._state = self.STATE_IDLE
        self._start_error = ""
        for tab_id in list(self._tabs):
            await self._detach_tab(tab_id)
        if context is not None:
            try:
                await context.close()
            except PlaywrightError:
                pass
        if playwright is not None:
            try:
                await playwright.stop()
            except PlaywrightError:
                pass
        await self._broadcast({"type": "closed"})

    @property
    def running(self) -> bool:
        return self._context is not None

    # --- tab bookkeeping ---------------------------------------------------

    def _on_page_added(self, page):
        asyncio.ensure_future(self._register_page(page, "page"))

    async def _register_page(self, page, label: str) -> _Tab:
        async with self._lock:
            existing = next(
                (tab for tab in self._tabs.values() if tab.page is page), None
            )
            if existing is not None:
                if label and label not in {"page", "restored"} and existing.label != label:
                    existing.label = label
                return existing
            tab_id = f"tab-{self._next_id}"
            self._next_id += 1
            tab = _Tab(tab_id, page, label)
            self._tabs[tab_id] = tab
            self._order.append(tab_id)
            if self._active is None:
                self._active = tab_id
        page.on("console", lambda msg: self._on_console(tab, msg))
        page.on("pageerror", lambda exc: self._on_pageerror(tab, exc))
        page.on(
            "requestfailed",
            lambda request: self._on_request_failed(tab, request),
        )
        page.on("framenavigated", lambda frame: self._on_navigated(tab, frame))
        asyncio.ensure_future(self._refresh_title(tab))
        await self._broadcast({"type": "tabs", "tabs": self._tab_summaries()})
        return tab

    async def _refresh_title(self, tab: _Tab):
        try:
            title = _collapse(await tab.page.title())[:120]
        except PlaywrightError:
            return
        if title != tab.title:
            tab.title = title
            await self._broadcast({"type": "tabs", "tabs": self._tab_summaries()})

    async def _detach_tab(self, tab_id: str):
        tab = self._tabs.pop(tab_id, None)
        if tab is None:
            return
        if tab_id in self._order:
            self._order.remove(tab_id)
        try:
            if tab.cdp is not None:
                await tab.cdp.send("Page.stopScreencast")
                await tab.cdp.detach()
        except PlaywrightError:
            pass
        if self._active == tab_id:
            self._active = self._order[0] if self._order else None
            if self._active is not None:
                await self._start_screencast(self._tabs[self._active])
                await self._replay_last_frame(self._tabs[self._active])

    def _on_console(self, tab: _Tab, msg):
        if msg.type == "error":
            line = _collapse(msg.text)[:MAX_CONSOLE_LINE]
            if line:
                tab.console.append(line)

    def _on_pageerror(self, tab: _Tab, exc):
        line = _collapse(str(exc))[:MAX_CONSOLE_LINE]
        if line:
            tab.console.append(line)

    def _on_request_failed(self, tab: _Tab, request):
        failure = request.failure
        if failure:
            line = _collapse(f"{request.url} {failure}")[:MAX_CONSOLE_LINE]
            if line:
                tab.console.append(line)

    def _on_navigated(self, tab: _Tab, frame):
        if frame != tab.page.main_frame:
            return
        url = frame.url or "about:blank"
        if url.startswith("data:"):
            return
        asyncio.ensure_future(
            self._broadcast(
                {"type": "navigation", "tab_id": tab.id, "url": url[:300]}
            )
        )
        asyncio.ensure_future(self._refresh_title(tab))

    def _tab(self, tab_id: str | None) -> _Tab:
        if not self._tabs:
            raise BrowserError("No browser tab is open")
        if tab_id is None:
            tab_id = self._active
        tab = self._tabs.get(tab_id) if tab_id else None
        if tab is None:
            raise BrowserError(f"Unknown browser tab: {tab_id!r}")
        return tab

    def _tab_summaries(self):
        return [
            {
                "tab_id": tab.id,
                "label": tab.label,
                "url": (tab.page.url or "about:blank")[:300],
                "title": tab.title,
                "active": tab.id == self._active,
            }
            for tab_id in self._order
            if (tab := self._tabs.get(tab_id))
        ]

    async def open_tab(self, url: str, *, label: str = "", allow_private: bool = False):
        if not _is_http_url(url):
            raise BrowserError("Only http and https URLs can be opened")
        if not allow_private and not _is_public_http_url(url):
            raise BrowserError(
                "Only public internet URLs can be opened in the browser"
            )
        if len(self._tabs) >= MAX_TABS:
            raise BrowserError(f"The browser is limited to {MAX_TABS} tabs")
        page = await self._context.new_page()
        tab = await self._register_page(page, label or "browse")
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=45000)
        except PlaywrightError as exc:
            raise BrowserError(f"Navigation failed: {exc}") from exc
        await self._refresh_title(tab)
        await self.switch_tab(tab.id)
        return self._tab_summaries()[self._order.index(tab.id)]

    async def switch_tab(self, tab_id: str):
        tab = self._tab(tab_id)
        previous_id = self._active
        async with self._lock:
            self._active = tab.id
        if previous_id is not None and previous_id != tab.id:
            previous = self._tabs.get(previous_id)
            if previous is not None:
                # Background tabs stop streaming: subscribers only ever see
                # the active tab, and idle pages cost nothing.
                await self._stop_screencast(previous)
        await self._start_screencast(tab)
        # The view must show the newly active page immediately, even when
        # the page is static and CDP would emit no new frame for it.
        await self._replay_last_frame(tab)
        await self._broadcast({"type": "tabs", "tabs": self._tab_summaries()})
        return {"active": tab.id}

    async def close_tab(self, tab_id: str):
        tab = self._tab(tab_id)
        try:
            await tab.page.close()
        except PlaywrightError:
            pass
        await self._detach_tab(tab_id)
        await self._broadcast({"type": "tabs", "tabs": self._tab_summaries()})
        return {"closed": tab_id}

    async def clear_session(self):
        """Log the browser out of everything: close every tab and wipe the
        profile's cookies and permissions.

        Used by TAUT's logout endpoint so site logins made in the live
        Browser tab (Gmail, GitHub, ...) do not survive a logout. Site
        data that is not cookie-based (localStorage) is scoped per origin
        and unreachable from a closed page, so the durable reset is the
        logout's profile-directory removal when the daemon is stopped.
        """
        if self._context is None:
            return {"cleared": False, "running": False}
        closed = []
        for tab_id in list(self._order):
            tab = self._tabs.get(tab_id)
            if tab is None:
                continue
            try:
                await tab.page.close()
            except PlaywrightError:
                pass
            await self._detach_tab(tab_id)
            closed.append(tab_id)
        try:
            await self._context.clear_cookies()
        except PlaywrightError:
            pass
        try:
            await self._context.clear_permissions()
        except (PlaywrightError, AttributeError):
            # Older Playwright builds without clear_permissions simply
            # keep the (harmless) geolocation grants.
            pass
        await self._broadcast({"type": "tabs", "tabs": self._tab_summaries()})
        await self._broadcast({"type": "session_cleared"})
        return {"cleared": True, "closed_tabs": len(closed)}

    async def list_tabs(self):
        return {"tabs": self._tab_summaries()}

    # --- screencast bus ------------------------------------------------------

    async def _start_screencast(self, tab: _Tab):
        if not self.running:
            return
        try:
            if tab.cdp is None:
                tab.cdp = await self._context.new_cdp_session(tab.page)
                tab.cdp.on(
                    "Page.screencastFrame",
                    lambda params: asyncio.ensure_future(self._on_frame(tab, params)),
                )
            if not tab.screencasting:
                # Idempotent: a tab whose screencast was stopped when it
                # went to the background simply restarts it here.
                await tab.cdp.send(
                    "Page.startScreencast",
                    {
                        "format": "jpeg",
                        "quality": SCREENCEAST_QUALITY,
                        "maxWidth": self.viewport[0],
                        "maxHeight": self.viewport[1],
                    },
                )
                tab.screencasting = True
        except PlaywrightError:
            if not tab.screencasting and tab.cdp is not None:
                # A dead CDP session is as good as none: drop it so a later
                # switch can rebuild it instead of skipping the restart.
                try:
                    await tab.cdp.detach()
                except PlaywrightError:
                    pass
                tab.cdp = None

    async def _stop_screencast(self, tab: _Tab):
        if tab.cdp is None or not tab.screencasting:
            return
        try:
            await tab.cdp.send("Page.stopScreencast")
        except PlaywrightError:
            pass
        tab.screencasting = False

    async def _replay_last_frame(self, tab: _Tab):
        """Show this tab's current page on every subscriber's view now.

        Replays the cached frame when there is one; otherwise captures a
        fresh one, so opening the Browser tab, switching tabs, or an SSE
        reconnect can never leave the live view blank.
        """
        if tab.last_frame is not None:
            event = dict(tab.last_frame)
            event["active"] = tab.id == self._active
            await self._broadcast(event)
            return
        await self._force_frame(tab)

    async def _force_frame(self, tab: _Tab):
        if not self.running:
            return
        try:
            data = await tab.page.screenshot(
                type="jpeg", quality=SCREENCEAST_QUALITY
            )
        except Exception:
            return
        self._seq += 1
        event = {
            "type": "frame",
            "tab_id": tab.id,
            "active": tab.id == self._active,
            "seq": self._seq,
            "width": self.viewport[0],
            "height": self.viewport[1],
            "jpeg": base64.b64encode(data).decode("ascii"),
        }
        tab.last_frame = event
        await self._broadcast(event)

    async def _on_frame(self, tab: _Tab, params: dict):
        if tab.cdp is not None:
            try:
                await tab.cdp.send(
                    "Page.screencastFrameAck", {"sessionId": params["sessionId"]}
                )
            except PlaywrightError:
                return
        self._seq += 1
        event = {
            "type": "frame",
            "tab_id": tab.id,
            "active": tab.id == self._active,
            "seq": self._seq,
            "width": params.get("metadata", {}).get(
                "deviceWidth", self.viewport[0]
            ),
            "height": params.get("metadata", {}).get(
                "deviceHeight", self.viewport[1]
            ),
            # CDP already delivers the JPEG payload base64-encoded.
            "jpeg": params["data"],
        }
        # Every tab keeps its newest frame so a later switch can replay
        # it, but only the active tab's frames are broadcast — the live
        # view always mirrors exactly what the user (or the agent) sees.
        tab.last_frame = event
        if tab.id == self._active:
            await self._broadcast(event)

    async def _broadcast(self, event: dict):
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass

    def subscribe(self) -> asyncio.Queue:
        queue = asyncio.Queue(maxsize=8)
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue):
        if queue in self._subscribers:
            self._subscribers.remove(queue)

    def snapshot_event(self) -> dict:
        event = {
            "type": "tabs",
            "tabs": self._tab_summaries(),
            "viewport": list(self.viewport),
        }
        # Late subscribers immediately see the page that is already open
        # instead of waiting for it to change: the active tab's newest
        # frame rides along with the tabs snapshot.
        active = self._tabs.get(self._active) if self._active else None
        if active is not None and active.last_frame is not None:
            event["frame"] = dict(active.last_frame, active=True)
        return event

    # --- navigation and interaction ------------------------------------------

    async def navigate(self, url: str, tab_id: str | None = None):
        if not _is_http_url(url):
            raise BrowserError("Only http and https URLs can be opened")
        tab = self._tab(tab_id)
        try:
            await tab.page.goto(url, wait_until="domcontentloaded", timeout=45000)
        except PlaywrightError as exc:
            raise BrowserError(f"Navigation failed: {exc}") from exc
        await self._refresh_title(tab)
        return {"url": tab.page.url, "title": tab.title}

    async def click(self, selector: str, tab_id: str | None = None):
        tab = self._tab(tab_id)
        try:
            await tab.page.click(selector, timeout=8000)
        except PlaywrightError as exc:
            raise BrowserError(f"Click failed: {exc}") from exc
        return {"clicked": selector}

    async def fill(self, selector: str, value: str, tab_id: str | None = None):
        tab = self._tab(tab_id)
        try:
            await tab.page.fill(selector, value, timeout=8000)
        except PlaywrightError as exc:
            raise BrowserError(f"Fill failed: {exc}") from exc
        return {"filled": selector}

    async def scroll(
        self,
        dx: int = 0,
        dy: int = 0,
        to: str = "",
        tab_id: str | None = None,
    ):
        tab = self._tab(tab_id)
        if to == "top":
            await tab.page.evaluate("window.scrollTo(0, 0)")
        elif to == "bottom":
            await tab.page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        else:
            await tab.page.mouse.wheel(dx, dy)
        return {"scrolled": to or (dx, dy)}

    async def read_elements(self, selector: str = "", tab_id: str | None = None):
        tab = self._tab(tab_id)
        try:
            elements = await tab.page.evaluate(_READ_ELEMENTS_JS, selector or None)
        except PlaywrightError as exc:
            raise BrowserError(f"Element read failed: {exc}") from exc
        trimmed = []
        for element in elements[:MAX_ELEMENTS]:
            trimmed.append(
                {
                    "tag": element.get("tag", ""),
                    "selector": element.get("selector", "")[:120],
                    "text": _collapse(element.get("text", ""))[:MAX_ELEMENT_TEXT],
                    **(
                        {k: v[:160] for k, v in element.get("attrs", {}).items() if v}
                        if isinstance(element.get("attrs"), dict)
                        else {}
                    ),
                }
            )
        return {"elements": trimmed, "total": len(trimmed), "truncated": len(elements) > MAX_ELEMENTS}

    async def inspect(self, tab_id: str | None = None):
        tab = self._tab(tab_id)
        text = await tab.page.evaluate("() => document.body ? document.body.innerText : ''")
        await self._refresh_title(tab)
        return {
            "url": (tab.page.url or "about:blank")[:300],
            "title": tab.title,
            "text": _collapse(text)[:MAX_INSPECT_TEXT],
        }

    async def read_page(
        self,
        selector: str = "",
        max_chars: int = MAX_PAGE_CHARS,
        tab_id: str | None = None,
    ):
        max_chars = max(MIN_PAGE_CHARS, min(int(max_chars), MAX_PAGE_CHARS))
        tab = self._tab(tab_id)
        script = """
(scope) => {
  const el = scope ? document.querySelector(scope)
    : (document.querySelector('main') || document.querySelector('#content')
       || document.body);
  return el ? el.innerText : '';
}
"""
        try:
            text = await tab.page.evaluate(script, selector or None)
        except PlaywrightError as exc:
            raise BrowserError(f"Page read failed: {exc}") from exc
        text = _collapse(text)
        truncated = len(text) > max_chars
        await self._refresh_title(tab)
        return {
            "url": (tab.page.url or "about:blank")[:300],
            "title": tab.title,
            "text": text[:max_chars],
            "truncated": truncated,
            "length": len(text),
        }

    async def console_errors(self, tab_id: str | None = None):
        tab = self._tab(tab_id)
        errors = list(tab.console)[-MAX_CONSOLE_ERRORS:]
        return {"errors": errors, "count": len(tab.console)}

    async def screenshot(self, path: str, tab_id: str | None = None):
        tab = self._tab(tab_id)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = await tab.page.screenshot(type="jpeg", quality=70)
        target.write_bytes(data)
        return {
            "path": str(target),
            "bytes": len(data),
            "width": self.viewport[0],
            "height": self.viewport[1],
        }

    # --- web search ------------------------------------------------------------

    async def search(self, query: str, max_results: int = MAX_SEARCH_RESULTS):
        query = _collapse(query)
        if not query or len(query) > 400:
            raise BrowserError("A search query of 1-400 characters is required")
        max_results = max(1, min(int(max_results), MAX_SEARCH_RESULTS))
        url = f"{SEARCH_URL}?q={quote_plus(query)}"
        tab = await self._search_tab()
        html = ""
        errors = []
        for engine, target in (
            ("duckduckgo", url),
            ("bing", f"https://www.bing.com/search?q={quote_plus(query)}"),
        ):
            try:
                await tab.page.goto(
                    target, wait_until="domcontentloaded", timeout=20000
                )
                html = await tab.page.content()
            except PlaywrightError as exc:
                errors.append(f"{engine}: {exc}")
                continue
            if engine == "duckduckgo":
                results = self._parse_ddg_lite(html)
            else:
                results = self._parse_bing(html)
            if results:
                return {
                    "query": query,
                    "engine": engine,
                    "results": [
                        {
                            "title": _collapse(r["title"])[:120],
                            "url": r["url"][:300],
                            "snippet": _collapse(r.get("snippet", ""))[
                                :MAX_SEARCH_SNIPPET
                            ],
                        }
                        for r in results[:max_results]
                    ],
                }
        raise BrowserError(
            "Search failed — no search engine was reachable ("
            + "; ".join(errors[:2])
            + ")"
        )

    async def _search_tab(self) -> _Tab:
        for tab_id in self._order:
            tab = self._tabs.get(tab_id)
            if tab is not None and tab.label == "search":
                await self.switch_tab(tab.id)
                return tab
        page = await self._context.new_page()
        tab = await self._register_page(page, "search")
        await self.switch_tab(tab.id)
        return tab

    @staticmethod
    def _bing_unwrap(url: str) -> str:
        """Unwrap Bing's ``/ck/a?...&u=<base64>`` redirect to the target URL."""
        from html import unescape
        from urllib.parse import parse_qs, urlsplit

        url = unescape(url)
        if "/ck/" not in url:
            return url
        try:
            encoded = parse_qs(urlsplit(url).query).get("u", [""])[0]
            if not encoded:
                return url
            payload = encoded.replace("-", "+").replace("_", "/")
            for skip in range(0, 4):
                candidate = payload[skip:]
                candidate += "=" * (-len(candidate) % 4)
                try:
                    decoded = base64.b64decode(candidate).decode(
                        "utf-8", errors="replace"
                    )
                except Exception:
                    continue
                if decoded.startswith("http"):
                    return decoded
        except Exception:
            pass
        return url

    @staticmethod
    def _parse_bing(html: str) -> list[dict]:
        """Parse a Bing results page (`li.b_algo` blocks)."""
        from html import unescape

        results = []
        blocks = re.findall(
            r'<li class="b_algo"[^>]*>(.*?)</li>', html, re.DOTALL
        )
        for block in blocks:
            link = re.search(
                r'<h2[^>]*>\s*<a[^>]+href="(https?://[^"]+)"[^>]*>(.*?)</a>',
                block,
                re.DOTALL,
            )
            if link is None:
                continue
            url = BrowserEngine._bing_unwrap(link.group(1))
            title = unescape(re.sub(r"<[^>]+>", "", link.group(2)))
            snippet = ""
            paragraph = re.search(r"<p[^>]*>(.*?)</p>", block, re.DOTALL)
            if paragraph:
                snippet = unescape(re.sub(r"<[^>]+>", "", paragraph.group(1)))
            if not url.startswith("https://www.bing.com/aclick"):
                results.append(
                    {"url": url, "title": title, "snippet": snippet}
                )
        return results

    @staticmethod
    def _parse_ddg_lite(html: str) -> list[dict]:
        results = []
        link_re = re.compile(
            r'<a[^>]+class="result-link"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
            re.DOTALL,
        )
        snippet_re = re.compile(
            r'<td[^>]+class="result-snippet"[^>]*>(.*?)</td>', re.DOTALL
        )
        links = link_re.findall(html)
        snippets = snippet_re.findall(html)
        for (href, title), snippet in zip(links, snippets + [""] * len(links)):
            clean_href = href
            if href.startswith("//duckduckgo.com/l/?uddg="):
                from urllib.parse import parse_qs, unquote

                query = parse_qs(href.split("?", 1)[1]).get("uddg", [""])[0]
                clean_href = unquote(query)
            title_text = re.sub(r"<[^>]+>", "", title)
            snippet_text = re.sub(r"<[^>]+>", "", snippet)
            if clean_href.startswith("http"):
                results.append(
                    {"url": clean_href, "title": title_text, "snippet": snippet_text}
                )
        return results

    # --- Gmail -----------------------------------------------------------------

    async def gmail_status(self):
        tab = await self._gmail_tab()
        try:
            await tab.page.goto(GMAIL_URL, wait_until="domcontentloaded", timeout=45000)
            await tab.page.wait_for_timeout(1500)
        except PlaywrightError as exc:
            raise BrowserError(f"Gmail could not be opened: {exc}") from exc
        url = tab.page.url or ""
        logged_in = "accounts.google.com" not in url and (
            "mail.google.com" in url
        )
        status = {"logged_in": logged_in, "url": url[:300]}
        if logged_in:
            status["hint"] = "The Gmail session is active in the browser profile."
        else:
            status["hint"] = (
                "Nobody is signed in. Open the Browser tab in the TAUT UI, "
                "take control, sign into Google once — the session persists in "
                "the browser profile for later agent use."
            )
        return status

    async def gmail_send(self, to: str, subject: str, body: str):
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", to or ""):
            raise BrowserError("A valid recipient email address is required")
        tab = await self._gmail_tab()
        compose = (
            f"{GMAIL_COMPOSE_URL}&to={quote_plus(to)}"
            f"&su={quote_plus(subject or '')}&body={quote_plus(body or '')}"
        )
        try:
            await tab.page.goto(compose, wait_until="domcontentloaded", timeout=45000)
            await tab.page.wait_for_timeout(1200)
        except PlaywrightError as exc:
            raise BrowserError(f"Gmail compose could not be opened: {exc}") from exc
        url = tab.page.url or ""
        if "accounts.google.com" in url:
            return {
                "sent": False,
                "logged_in": False,
                "hint": (
                    "Gmail is not signed in. Sign in once through the live "
                    "Browser view in the TAUT UI; the session persists."
                ),
            }
        sent = False
        for selector in (
            'input[type="submit"][value*="Send"]',
            'input[type="submit"][aria-label*="Send"]',
            'form table input[type="submit"]',
        ):
            try:
                await tab.page.click(selector, timeout=4000)
                await tab.page.wait_for_timeout(2500)
                sent = True
                break
            except PlaywrightError:
                continue
        if not sent:
            return {
                "sent": False,
                "logged_in": True,
                "hint": (
                    "The compose form opened but the send button could not "
                    "be located; open the live Browser view to finish by hand."
                ),
            }
        return {"sent": True, "logged_in": True, "to": to}

    async def _gmail_tab(self) -> _Tab:
        for tab_id in self._order:
            tab = self._tabs.get(tab_id)
            if tab is not None and tab.label == "gmail":
                await self.switch_tab(tab.id)
                return tab
        page = await self._context.new_page()
        tab = await self._register_page(page, "gmail")
        await self.switch_tab(tab.id)
        return tab

    # --- user input injection ---------------------------------------------------

    async def input_mouse(
        self, kind: str = "click", x: int = 0, y: int = 0, button: str = "left"
    ):
        tab = self._tab(None)
        if kind == "click":
            await tab.page.mouse.click(x, y, button=button)
        elif kind == "double":
            await tab.page.mouse.dblclick(x, y, button=button)
        elif kind == "down":
            await tab.page.mouse.down()
        elif kind == "up":
            await tab.page.mouse.up()
        elif kind == "move":
            await tab.page.mouse.move(x, y)
        else:
            raise BrowserError(f"Unsupported mouse action: {kind}")
        return {"ok": True}

    async def input_key(self, key: str = "", text: str = ""):
        tab = self._tab(None)
        if key:
            await tab.page.keyboard.press(key)
        elif text:
            await tab.page.keyboard.insert_text(text)
        else:
            raise BrowserError("A key name or text is required")
        return {"ok": True}

    async def health(self):
        report = {
            "ok": self.running,
            "phase": self._state,
            "uptime": round(time.monotonic() - self._started_at, 1),
            "tabs": len(self._tabs),
            "viewport": list(self.viewport),
        }
        if self._state == self.STATE_FAILED:
            report["detail"] = self._start_error[-1000:]
        return report
