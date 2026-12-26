"""Backend owner of the browser daemon process.

The FastAPI app starts one daemon at boot (fail-soft: taut keeps working
without the browser if Chromium cannot launch). The service exposes:

* ``call(action, **arguments)`` — control the browser (used by routes and
  by the manager to auto-open previews),
* ``stream_events()`` — an async generator of SSE events proxied from the
  daemon (used by the live view route),
* ``connection_env()`` — env vars handed to the per-run MCP subprocess so
  agent browser tools talk to this same long-lived browser.
"""

from __future__ import annotations

import asyncio
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

BACKEND_DIR = Path(__file__).resolve().parents[1]

# --- Idle shutdown --------------------------------------------------------
# The shared Chromium is the single biggest allocation on the host (its
# RSS alone rivals everything else in the service combined). On a
# memory-capped instance (Render's 512MB starter OOMs with the browser
# booted), the daemon must not pin that memory forever:
#
# * LAZY START — the daemon boots on the FIRST browser request (the
#   routes call ensure_started), not with the app.
# * IDLE SHUTDOWN — after this long with no open live view and no
#   calls/control traffic, the reaper tears the daemon down and frees
#   the memory; the next browser request boots it again (a few
#   seconds, shown as "Connecting…" by the live view's status pill).
DEFAULT_IDLE_SHUTDOWN_SECONDS = 900.0
REAPER_POLL_SECONDS = 30.0


class BrowserServiceError(RuntimeError):
    pass


class BrowserService:
    def __init__(self):
        self._process: subprocess.Popen | None = None
        self._client: httpx.AsyncClient | None = None
        self.port: int | None = None
        self.token: str | None = None
        self.last_start_error: str = ""
        self._ready = asyncio.Event()
        self._starting: asyncio.Lock = asyncio.Lock()
        self._last_activity = time.monotonic()
        self._stream_count = 0
        self._reaper: asyncio.Task | None = None

    @staticmethod
    def _idle_shutdown_seconds() -> float:
        """Idle window before the daemon is torn down (0 disables)."""
        try:
            return float(
                os.getenv(
                    "TAUT_BROWSER_IDLE_SHUTDOWN_SECONDS",
                    str(DEFAULT_IDLE_SHUTDOWN_SECONDS),
                )
            )
        except ValueError:
            return DEFAULT_IDLE_SHUTDOWN_SECONDS

    def _touch(self):
        """Record browser activity for the idle reaper."""
        self._last_activity = time.monotonic()

    @staticmethod
    def _start_timeout() -> float:
        """How long to wait for the daemon (Chromium may download on
        the first boot of a host whose build skipped it)."""
        try:
            return float(os.getenv("TAUT_BROWSER_START_TIMEOUT", "150"))
        except ValueError:
            return 150.0

    # --- lifecycle ---------------------------------------------------------

    async def start(self):
        async with self._starting:
            if self.is_running:
                return True
            await self._stop_process()
            self.port = self._free_port()
            self.token = secrets.token_urlsafe(32)
            profile_dir = os.getenv(
                "TAUT_BROWSER_PROFILE_DIR", str(BACKEND_DIR / "browser_profile")
            )
            env = {
                key: value
                for key, value in os.environ.items()
                if key.casefold()
                in {
                    "appdata",
                    "home",
                    "localappdata",
                    "path",
                    "playwright_browsers_path",
                    "systemroot",
                    "temp",
                    "tmp",
                    "userprofile",
                }
            }
            env.update(
                {
                    "TAUT_BROWSER_CONTROL_PORT": str(self.port),
                    "TAUT_BROWSER_CONTROL_TOKEN": self.token,
                    "TAUT_BROWSER_PROFILE_DIR": profile_dir,
                    "TAUT_BROWSER_VIEWPORT_W": os.getenv(
                        "TAUT_BROWSER_VIEWPORT_W", "1440"
                    ),
                    "TAUT_BROWSER_VIEWPORT_H": os.getenv(
                        "TAUT_BROWSER_VIEWPORT_H", "900"
                    ),
                }
            )
            self._process = subprocess.Popen(
                [sys.executable, "-m", "browser_daemon"],
                cwd=str(BACKEND_DIR),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self._client = httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{self.port}",
                headers={"Authorization": f"Bearer {self.token}"},
                timeout=httpx.Timeout(60.0, connect=3.0),
            )
            self.last_start_error = ""
            self._ready.clear()
            try:
                await self._wait_until_ready()
            except (BrowserServiceError, OSError, httpx.HTTPError) as exc:
                # Never call self.stop() here: it re-acquires the
                # _starting lock this coroutine already holds, and
                # asyncio.Lock is not reentrant — that deadlock is what
                # stalls uvicorn's "Waiting for application startup". 
                # Use the lock-free teardown instead.
                self.last_start_error = str(exc)
                await self._teardown()
                return False
            self._ready.set()
            self._ensure_reaper()
            return True

    def _ensure_reaper(self):
        """One reaper task per running daemon (re-created by each start)."""
        if self._reaper is None or self._reaper.done():
            self._reaper = asyncio.create_task(self._reap_when_idle())

    async def _reap_when_idle(self):
        """Stop the daemon once nobody has used it for the idle window.

        An open live view (stream_events) always blocks the reap: the
        browser is in use while someone watches it, even with no
        clicks. The task exits as soon as the daemon is down; a later
        start launches a fresh reaper.
        """
        timeout = self._idle_shutdown_seconds()
        if timeout <= 0:
            return
        while True:
            await asyncio.sleep(REAPER_POLL_SECONDS)
            if not self.is_running:
                return
            if self._stream_count > 0:
                continue
            if time.monotonic() - self._last_activity < timeout:
                continue
            # stop() -> _teardown() sees this task is the caller and
            # does not cancel it; the _starting lock serializes against
            # concurrent starts, so an incoming request either already
            # re-touched the activity stamp or restarts afterwards.
            await self.stop()
            return

    async def ensure_started(self):
        if self._process is not None and self._process.poll() is None:
            if self._ready.is_set():
                return True
            # The process being alive is not the same as the daemon
            # being ready: on first boot the daemon stays unbound for
            # as long as Chromium takes to download and launch. Let the
            # in-flight start conclude (success or failure) instead of
            # racing its port.
            if self._starting.locked():
                async with self._starting:
                    pass
            if self._ready.is_set():
                return True
            # The in-flight start failed; fall through and retry once.
        return await self.start()

    async def _wait_until_ready(self):
        deadline = time.monotonic() + self._start_timeout()
        last_health_detail = ""
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                exit_code = self._process.poll()
                details = b""
                if self._process.stderr:
                    try:
                        # A grandchild (Chromium) can inherit the pipe and
                        # keep it open after the daemon dies; bound the
                        # read so startup can never stall on it.
                        details = await asyncio.wait_for(
                            asyncio.to_thread(self._process.stderr.read),
                            timeout=5,
                        )
                    except asyncio.TimeoutError:
                        details = b""
                message = details.decode("utf-8", errors="replace").strip()
                raise BrowserServiceError(
                    f"Browser daemon exited with code {exit_code}"
                    + (f": {message[-1500:]}" if message else "")
                )
            try:
                response = await self._client.get(
                    "/health", timeout=httpx.Timeout(5.0, connect=2.0)
                )
            except httpx.HTTPError as exc:
                last_health_detail = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(0.3)
                continue
            if response.status_code == 200:
                return
            # The daemon is up but its engine is not ready: ask it why.
            try:
                report = response.json()
            except ValueError:
                report = {}
            if not isinstance(report, dict):
                report = {}
            phase = report.get("phase", "unknown")
            if phase == "failed":
                raise BrowserServiceError(
                    "Chromium failed to launch"
                    + (f": {str(report.get('detail', ''))[-1000:]}" if report.get("detail") else "")
                )
            last_health_detail = f"engine phase={phase}"
            await asyncio.sleep(0.3)
        alive = self._process.poll() is None
        raise BrowserServiceError(
            "Timed out waiting for the browser daemon"
            + f" (process={'alive' if alive else 'dead'}"
            + (f"; {last_health_detail}" if last_health_detail else "")
            + ")"
        )

    @staticmethod
    def _free_port() -> int:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    async def _stop_process(self):
        process = self._process
        self._process = None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(process.wait), timeout=5
                )
            except asyncio.TimeoutError:
                process.kill()
                await asyncio.to_thread(process.wait)
        if process.stderr:
            process.stderr.close()

    async def _teardown(self):
        """Close the control client and stop the daemon process.

        The caller must already hold ``_starting`` (or otherwise
        guarantee no concurrent start/stop), so unlike :meth:`stop`
        this never takes the lock.
        """
        self._ready.clear()
        reaper, self._reaper = self._reaper, None
        # Never cancel the reaper from inside itself (it calls stop()
        # when the daemon went idle): the CancelledError would strike
        # this very teardown's awaits and orphan the daemon process.
        if reaper is not None and reaper is not asyncio.current_task():
            reaper.cancel()
        client, self._client = self._client, None
        if client is not None:
            try:
                await client.aclose()
            except Exception:
                pass
        await self._stop_process()

    async def stop(self):
        async with self._starting:
            await self._teardown()

    # --- API ---------------------------------------------------------------

    async def call(self, action: str, **arguments):
        if self._client is None or not self.is_running:
            raise BrowserServiceError("The browser daemon is not running")
        self._touch()
        tab_id = arguments.pop("tab_id", None)
        payload = {"action": action, "arguments": arguments}
        if tab_id is not None:
            payload["tab_id"] = tab_id
        try:
            response = await self._client.post("/action", json=payload)
        except httpx.HTTPError as exc:
            raise BrowserServiceError(f"Browser daemon request failed: {exc}") from exc
        if response.status_code != 200:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise BrowserServiceError(f"Browser action failed: {detail}")
        return response.json()

    async def open_preview(self, agent_id: str, url: str):
        """Open (or reuse) the tab that mirrors an agent's live preview."""
        label = f"preview:{agent_id}"
        try:
            tabs = (await self.call("list_tabs")).get("tabs", [])
            for tab in tabs:
                if tab.get("label") == label:
                    await self.call("navigate", url=url, tab_id=tab["tab_id"])
                    await self.call("switch_tab", tab_id=tab["tab_id"])
                    return tab
            return await self.call(
                "open_tab", url=url, label=label, allow_private=True
            )
        except BrowserServiceError as exc:
            raise BrowserServiceError(str(exc)) from exc

    async def control(self, payload: dict):
        if self._client is None or not self.is_running:
            raise BrowserServiceError("The browser daemon is not running")
        self._touch()
        try:
            response = await self._client.post("/control", json=payload)
        except httpx.HTTPError as exc:
            raise BrowserServiceError(f"Browser control failed: {exc}") from exc
        if response.status_code != 200:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise BrowserServiceError(f"Browser control failed: {detail}")
        return response.json()

    async def stream_events(self):
        """Yield daemon SSE events as parsed dicts (heartbeats skipped).

        While the generator is alive the daemon counts as in use: the
        idle reaper never tears down a browser someone is watching.
        """
        if self._client is None or not self.is_running:
            raise BrowserServiceError("The browser daemon is not running")
        self._touch()
        self._stream_count += 1
        try:
            try:
                async with self._client.stream(
                    "GET", "/screencast", timeout=None
                ) as response:
                    if response.status_code != 200:
                        raise BrowserServiceError(
                            "The browser screencast is unavailable"
                        )
                    event = ""
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            event = line[6:]
                        elif not line.strip() and event:
                            import json

                            yield json.loads(event)
                            event = ""
            except httpx.HTTPError as exc:
                # Surface connect/read failures as the service's own error
                # type so routes emit a graceful SSE error event instead of
                # an unhandled ASGI traceback (seen on Render when a request
                # raced the daemon's first-boot Chromium download).
                raise BrowserServiceError(
                    f"The browser screencast is unavailable: {exc}"
                ) from exc
        finally:
            self._stream_count -= 1

    def connection_env(self) -> dict:
        """Env vars for the per-run MCP subprocess browser tools."""
        if not self.is_running or not self.port or not self.token:
            return {}
        # An agent run that can reach the browser counts as activity.
        self._touch()
        return {
            "TAUT_BROWSER_DAEMON_URL": f"http://127.0.0.1:{self.port}",
            "TAUT_BROWSER_DAEMON_TOKEN": self.token,
        }


browser_service = BrowserService()
