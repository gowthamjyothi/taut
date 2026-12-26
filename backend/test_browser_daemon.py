"""Tests for the shared Chromium browser daemon.

Three layers:

* Engine units that need no browser: URL guards, the Bing/DDG result
  parsers (including Bing redirect unwrapping), and read/inspect caps.
* Control API behavior against a fake engine: bearer-token auth,
  action dispatch, unknown actions, and screencast snapshot events.
* Preview-proxy routing through the FastAPI app with a patched agent
  manager: header hygiene, redirect and Set-Cookie rewriting.

The real Chromium launch is covered by the live smoke test
(scripts/test_daemon_live.py), not by this suite.
"""

import asyncio
import base64
import io
import json
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import httpx  # noqa: E402

from browser_daemon.engine import (  # noqa: E402
    BrowserEngine,
    DEFAULT_VIEWPORT,
    _collapse,
    _is_http_url,
    _is_public_http_url,
    _Tab,
    MAX_PAGE_CHARS,
)
from browser_daemon.api import create_app  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

TOKEN = "test-daemon-token"


class _FakeCDPSession:
    def __init__(self):
        self.sent = []
        self.handlers = {}

    def on(self, event, handler):
        self.handlers[event] = handler

    async def send(self, method, params=None):
        self.sent.append((method, params))

    async def detach(self):
        pass


class UrlGuardTests(unittest.TestCase):
    def test_public_urls(self):
        self.assertTrue(_is_public_http_url("https://example.com/page"))
        self.assertTrue(_is_public_http_url("http://example.com"))
        self.assertFalse(_is_public_http_url("http://127.0.0.1:8000"))
        self.assertFalse(_is_public_http_url("http://localhost:3000"))
        self.assertFalse(_is_public_http_url("http://192.168.1.4/admin"))
        self.assertFalse(_is_public_http_url("http://10.0.0.1"))
        self.assertFalse(_is_public_http_url("file:///etc/passwd"))
        self.assertFalse(_is_public_http_url("javascript:alert(1)"))
        self.assertFalse(_is_public_http_url("ftp://example.com"))
        self.assertFalse(_is_public_http_url("not a url"))

    def test_any_http_url_allows_loopback(self):
        self.assertTrue(_is_http_url("http://127.0.0.1:8000"))
        self.assertFalse(_is_http_url("file:///etc/passwd"))


class ParserTests(unittest.TestCase):
    def test_bing_unwrap_decodes_redirect_target(self):
        encoded = base64.b64encode(b"https://example.com/path").decode()
        url = f"https://www.bing.com/ck/a?!&&p=abc&u=a1{encoded}&ptn=3"
        self.assertEqual(
            BrowserEngine._bing_unwrap(url), "https://example.com/path"
        )

    def test_bing_unwrap_keeps_plain_urls(self):
        self.assertEqual(
            BrowserEngine._bing_unwrap("https://example.com/x"),
            "https://example.com/x",
        )

    def test_parse_bing_extracts_results(self):
        target = base64.b64encode(b"https://example.com/path").decode()
        html = f"""
        <li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;u=a1{target}">Example &amp; Title</a></h2><p>a &amp; snippet</p></li>
        <li class="b_algo"><h2><a href="https://docs.python.org/3/library/asyncio.html">asyncio docs</a></h2><p>event loop</p></li>
        """
        results = BrowserEngine._parse_bing(html)
        self.assertEqual(results[0]["url"], "https://example.com/path")
        self.assertEqual(results[0]["title"], "Example & Title")
        self.assertEqual(results[0]["snippet"], "a & snippet")
        self.assertEqual(
            results[1]["url"], "https://docs.python.org/3/library/asyncio.html"
        )

    def test_parse_ddg_lite_extracts_results(self):
        html = """
        <a class="result-link" href="https://example.com/a">Result A</a>
        <td class="result-snippet">Snippet A</td>
        <a class="result-link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fb&amp;rut=x">Result B</a>
        <td class="result-snippet">Snippet B</td>
        """
        results = BrowserEngine._parse_ddg_lite(html)
        self.assertEqual(results[0]["url"], "https://example.com/a")
        self.assertEqual(results[1]["url"], "https://example.com/b")
        self.assertEqual(results[1]["snippet"], "Snippet B")

    def test_read_page_caps_text(self):
        engine = BrowserEngine("/tmp/nonexistent-profile-test")
        long_text = "word " * 10_000
        page = SimpleNamespace(
            url="https://example.com/long",
            title=AsyncMock(return_value="Long"),
        )
        page.evaluate = AsyncMock(return_value=long_text)

        async def run():
            engine._tabs["tab-1"] = SimpleNamespace(
                id="tab-1", page=page, label="browse", title="",
                cdp=None, console=[], screencasting=False,
            )
            engine._order = ["tab-1"]
            engine._active = "tab-1"
            engine._refresh_title = AsyncMock()
            return await engine.read_page()

        result = asyncio.run(run())
        self.assertLessEqual(len(result["text"]), MAX_PAGE_CHARS)
        self.assertTrue(result["truncated"])
        self.assertGreater(result["length"], MAX_PAGE_CHARS)

    def test_read_page_caps_max_chars_bounds(self):
        engine = BrowserEngine("/tmp/nonexistent-profile-test")
        page = SimpleNamespace(
            url="https://example.com", title=AsyncMock(return_value="x")
        )
        page.evaluate = AsyncMock(return_value="word " * 1200)

        async def run(max_chars):
            engine._tabs["tab-1"] = SimpleNamespace(
                id="tab-1", page=page, label="browse", title="",
                cdp=None, console=[], screencasting=False,
            )
            engine._order = ["tab-1"]
            engine._active = "tab-1"
            engine._refresh_title = AsyncMock()
            return await engine.read_page(max_chars=max_chars)

        # Asking for a huge budget clamps at MAX_PAGE_CHARS.
        result = asyncio.run(run(999_999))
        self.assertEqual(len(result["text"]), MAX_PAGE_CHARS)
        # Asking for a tiny budget clamps at the 500-character floor.
        result = asyncio.run(run(1))
        self.assertEqual(len(result["text"]), 500)


class EngineFrameBusTests(unittest.IsolatedAsyncioTestCase):
    """The screencast bus contract that keeps the live view reliable:

    only the active tab's frames are broadcast, every tab caches its
    newest frame, and both the subscribe-time snapshot and every tab
    switch replay it — so a page opened before the view connected (or
    while it reconnected) is still shown immediately."""

    def _engine(self):
        engine = BrowserEngine("/tmp/nonexistent-profile-test")
        engine._context = SimpleNamespace(
            new_cdp_session=AsyncMock(return_value=_FakeCDPSession())
        )
        return engine

    def _tab(self, engine, tab_id, label="browse", jpeg=b"\xff\xd8\xffpic"):
        page = SimpleNamespace(
            url="https://example.test/",
            title=AsyncMock(return_value="Example"),
            screenshot=AsyncMock(return_value=jpeg),
        )
        tab = _Tab(tab_id, page, label)
        engine._tabs[tab_id] = tab
        engine._order.append(tab_id)
        if engine._active is None:
            engine._active = tab_id
        return tab

    async def test_frames_from_background_tabs_are_cached_not_broadcast(self):
        engine = self._engine()
        active = self._tab(engine, "tab-1")
        background = self._tab(engine, "tab-2")
        queue = engine.subscribe()
        await engine._on_frame(background, {"sessionId": "s2", "data": "bg=="})
        self.assertTrue(queue.empty())
        self.assertIsNotNone(background.last_frame)
        await engine._on_frame(active, {"sessionId": "s1", "data": "fg=="})
        event = queue.get_nowait()
        self.assertEqual(event["type"], "frame")
        self.assertEqual(event["tab_id"], "tab-1")
        self.assertTrue(event["active"])

    async def test_snapshot_event_carries_the_active_tab_frame(self):
        engine = self._engine()
        tab = self._tab(engine, "tab-1")
        await engine._on_frame(tab, {"sessionId": "s", "data": "abc=="})
        snapshot = engine.snapshot_event()
        self.assertEqual(snapshot["type"], "tabs")
        self.assertEqual(snapshot["frame"]["tab_id"], "tab-1")
        self.assertTrue(snapshot["frame"]["active"])
        self.assertEqual(snapshot["frame"]["jpeg"], "abc==")

    async def test_switch_tab_replays_the_cached_frame_and_stops_the_old_tab(self):
        engine = self._engine()
        first = self._tab(engine, "tab-1")
        second = self._tab(engine, "tab-2")
        first.cdp = _FakeCDPSession()
        first.screencasting = True
        second.cdp = _FakeCDPSession()
        second.screencasting = True
        await engine._on_frame(second, {"sessionId": "s", "data": "two=="})
        queue = engine.subscribe()
        result = await engine.switch_tab("tab-2")
        self.assertEqual(result, {"active": "tab-2"})
        frame = queue.get_nowait()
        self.assertEqual(frame["type"], "frame")
        self.assertEqual(frame["tab_id"], "tab-2")
        self.assertTrue(frame["active"])
        tabs_event = queue.get_nowait()
        self.assertEqual(tabs_event["type"], "tabs")
        sent_first = [method for method, _ in first.cdp.sent]
        sent_second = [method for method, _ in second.cdp.sent]
        self.assertIn("Page.stopScreencast", sent_first)
        self.assertNotIn("Page.stopScreencast", sent_second)

    async def test_switch_tab_forces_a_fresh_frame_when_none_is_cached(self):
        engine = self._engine()
        self._tab(engine, "tab-1")
        second = self._tab(engine, "tab-2", jpeg=b"\xff\xd8\xfffresh")
        queue = engine.subscribe()
        await engine.switch_tab("tab-2")
        frame = queue.get_nowait()
        self.assertEqual(frame["type"], "frame")
        self.assertEqual(frame["tab_id"], "tab-2")
        self.assertEqual(
            frame["jpeg"],
            base64.b64encode(b"\xff\xd8\xfffresh").decode("ascii"),
        )
        # The fresh capture is cached too, so a later reconnect replays it.
        self.assertIsNotNone(second.last_frame)

    def test_viewport_is_wider_and_taller(self):
        self.assertEqual(DEFAULT_VIEWPORT, (1440, 900))


class DaemonApiTests(unittest.IsolatedAsyncioTestCase):
    def _client(self, engine):
        import browser_daemon.api as api_module

        api_module.TOKEN = TOKEN
        if not hasattr(engine, "start"):
            engine.start = AsyncMock()
        if not hasattr(engine, "stop"):
            engine.stop = AsyncMock()
        if not hasattr(engine, "profile_dir"):
            engine.profile_dir = "/tmp/taut-daemon-test-profile"
        app = create_app(engine)
        return TestClient(app)

    def test_health_and_auth(self):
        engine = SimpleNamespace(
            health=AsyncMock(
                return_value={"ok": True, "uptime": 1.0, "tabs": 0, "viewport": [1280, 800]}
            ),
            list_tabs=AsyncMock(return_value={"tabs": []}),
        )
        with self._client(engine) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(
                client.post(
                    "/action", json={"action": "list_tabs"}
                ).status_code,
                401,
            )
            self.assertEqual(
                client.post(
                    "/action",
                    json={"action": "list_tabs"},
                    headers={"Authorization": f"Bearer {TOKEN}"},
                ).status_code,
                200,
            )

    def test_action_dispatch_and_unknown_action(self):
        engine = SimpleNamespace(
            health=AsyncMock(return_value={"ok": True}),
            list_tabs=AsyncMock(return_value={"tabs": []}),
        )
        with self._client(engine) as client:
            response = client.post(
                "/action",
                json={"action": "list_tabs"},
                headers={"Authorization": f"Bearer {TOKEN}"},
            )
            self.assertEqual(response.json(), {"tabs": []})
            engine.list_tabs.assert_awaited_once_with()

            missing = client.post(
                "/action",
                json={"action": "does_not_exist"},
                headers={"Authorization": f"Bearer {TOKEN}"},
            )
            self.assertEqual(missing.status_code, 400)

            private = client.post(
                "/action",
                json={"action": "_secret"},
                headers={"Authorization": f"Bearer {TOKEN}"},
            )
            self.assertEqual(private.status_code, 400)

    def test_action_forwards_tab_id(self):
        engine = SimpleNamespace(
            health=AsyncMock(return_value={"ok": True}),
            inspect=AsyncMock(return_value={"url": "https://example.com"}),
        )
        with self._client(engine) as client:
            client.post(
                "/action",
                json={"action": "inspect", "tab_id": "tab-3"},
                headers={"Authorization": f"Bearer {TOKEN}"},
            )
            engine.inspect.assert_awaited_once_with(tab_id="tab-3")

    def test_control_routes_to_engine_input(self):
        engine = SimpleNamespace(
            health=AsyncMock(return_value={"ok": True}),
            input_mouse=AsyncMock(return_value={"ok": True}),
            scroll=AsyncMock(return_value={"scrolled": (0, 100)}),
            input_key=AsyncMock(return_value={"ok": True}),
        )
        with self._client(engine) as client:
            headers = {"Authorization": f"Bearer {TOKEN}"}
            client.post(
                "/control", json={"kind": "click", "x": 10, "y": 20}, headers=headers
            )
            engine.input_mouse.assert_awaited_once_with(
                kind="click", x=10, y=20, button="left"
            )
            client.post("/control", json={"kind": "scroll", "dy": 100}, headers=headers)
            engine.scroll.assert_awaited_once_with(dx=0, dy=100)
            client.post(
                "/control", json={"kind": "type", "text": "hello"}, headers=headers
            )
            engine.input_key.assert_awaited_once_with(text="hello")
            self.assertEqual(
                client.post(
                    "/control", json={"kind": "explode"}, headers=headers
                ).status_code,
                400,
            )

    def test_health_returns_503_with_reason_while_engine_not_ready(self):
        """The daemon must bind and answer /health immediately: 200 only
        when the engine is truly ready, 503 plus phase/detail otherwise, so
        the backend can tell a slow boot from a failed one."""
        engine = SimpleNamespace(
            health=AsyncMock(
                return_value={
                    "ok": False,
                    "phase": "starting",
                    "uptime": 0.5,
                    "tabs": 0,
                    "viewport": [1280, 800],
                }
            ),
        )
        with self._client(engine) as client:
            response = client.get("/health")
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json().get("phase"), "starting")

    def test_health_returns_503_with_failure_detail(self):
        engine = SimpleNamespace(
            health=AsyncMock(
                return_value={
                    "ok": False,
                    "phase": "failed",
                    "detail": "Host system is missing dependencies: libnss3.so",
                }
            ),
        )
        with self._client(engine) as client:
            response = client.get("/health")
            self.assertEqual(response.status_code, 503)
            self.assertIn("libnss3.so", response.json().get("detail", ""))

    def test_startup_does_not_block_on_a_slow_engine_start(self):
        """Regression (Render): engine.start() used to be awaited inside
        the FastAPI startup handler, so the daemon refused /health for the
        whole Chromium launch (uvicorn only accepts connections after
        startup handlers return) and exited with the reason buried when it
        raised. The engine bootstrap must run in the background."""
        engine_started = threading.Event()
        release = threading.Event()

        async def slow_start():
            engine_started.set()
            deadline = time.monotonic() + 5
            while not release.is_set() and time.monotonic() < deadline:
                await asyncio.sleep(0.05)

        engine = SimpleNamespace(
            start=slow_start,
            stop=AsyncMock(),
            health=AsyncMock(
                return_value={"ok": False, "phase": "starting"}
            ),
            profile_dir="/tmp/taut-daemon-test-profile",
        )
        app = create_app(engine)
        entered_at = time.monotonic()
        try:
            with TestClient(app) as client:
                # Startup returned while engine.start is still running.
                self.assertLess(time.monotonic() - entered_at, 2)
                self.assertTrue(engine_started.is_set())
                response = client.get("/health")
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json().get("phase"), "starting")
        finally:
            release.set()


if __name__ == "__main__":
    unittest.main()


class PreviewProxyRouteTests(unittest.IsolatedAsyncioTestCase):
    """The /preview/{agent_id}/{path} reverse proxy: header hygiene,
    redirect rewriting, and cookie scoping — with a real loopback
    upstream and a patched agent manager."""

    @staticmethod
    def _free_port():
        import socket

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    def _start_upstream(self, port):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/redirect":
                    self.send_response(302)
                    self.send_header(
                        "Location", f"http://127.0.0.1:{port}/target"
                    )
                    self.end_headers()
                    return
                body = b"<html><body>preview page</body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Set-Cookie", "preview_session=abc; Path=/")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = self.rfile.read(length)
                body = json.dumps({"echo": payload.decode()}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        return server

    @staticmethod
    def _fake_request(email="user@example.test", method="GET", body=b""):
        class Headers(dict):
            def items(self):
                return super().items()

        return SimpleNamespace(
            session={"email": email} if email else {},
            method=method,
            headers=Headers({"host": "taut.example.test", "x-custom": "1"}),
            query_params={},
            body=AsyncMock(return_value=body),
        )

    async def test_requires_authentication(self):
        from app import server as server_module
        from fastapi import HTTPException

        with self.assertRaises(HTTPException) as error:
            await server_module.proxy_agent_preview(
                "agent-1", "", self._fake_request(email=None)
            )
        self.assertEqual(error.exception.status_code, 401)

    async def test_404_when_preview_not_running(self):
        from app import server as server_module
        from fastapi import HTTPException

        fake_manager = SimpleNamespace(
            get_preview_redirect_url=lambda *_args: "/preview/agent-1/",
            local_previews=SimpleNamespace(get_port=lambda *_args: None),
        )
        with patch.object(server_module, "agent_manager", fake_manager):
            with self.assertRaises(HTTPException) as error:
                await server_module.proxy_agent_preview(
                    "agent-1", "", self._fake_request()
                )
        self.assertEqual(error.exception.status_code, 404)

    async def test_proxies_pages_and_rewrites_security_headers(self):
        from app import server as server_module

        port = self._free_port()
        self._start_upstream(port)
        fake_manager = SimpleNamespace(
            get_preview_redirect_url=lambda *_args: "/preview/agent-1/",
            local_previews=SimpleNamespace(get_port=lambda *_args: port),
        )
        with patch.object(server_module, "agent_manager", fake_manager):
            response = await server_module.proxy_agent_preview(
                "agent-1", "index.html", self._fake_request()
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"preview page", response.body)
        self.assertNotIn("x-frame-options", response.headers)
        self.assertIn("Path=/preview/agent-1", response.headers.get("set-cookie", ""))

    async def test_rewrites_upstream_redirects_to_proxy_prefix(self):
        from app import server as server_module

        port = self._free_port()
        self._start_upstream(port)
        fake_manager = SimpleNamespace(
            get_preview_redirect_url=lambda *_args: "/preview/agent-1/",
            local_previews=SimpleNamespace(get_port=lambda *_args: port),
        )
        with patch.object(server_module, "agent_manager", fake_manager):
            response = await server_module.proxy_agent_preview(
                "agent-1", "redirect", self._fake_request()
            )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(
            response.headers.get("location"), "/preview/agent-1/target"
        )

    async def test_forwards_post_bodies(self):
        from app import server as server_module

        port = self._free_port()
        self._start_upstream(port)
        fake_manager = SimpleNamespace(
            get_preview_redirect_url=lambda *_args: "/preview/agent-1/",
            local_previews=SimpleNamespace(get_port=lambda *_args: port),
        )
        with patch.object(server_module, "agent_manager", fake_manager):
            response = await server_module.proxy_agent_preview(
                "agent-1",
                "api/echo",
                self._fake_request(method="POST", body=b'{"hello": "world"}'),
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            json.loads(response.body), {"echo": '{"hello": "world"}'}
        )


class _DeadDaemonProcess:
    """A daemon subprocess that already exited, like one whose Chromium
    could not launch on the host."""

    def __init__(self):
        self.stderr = io.BytesIO(b"Traceback: chromium is not installed")

    def poll(self):
        return 1

    def terminate(self):
        pass

    def kill(self):
        pass

    def wait(self, timeout=None):
        return 1


class _AliveDaemonProcess:
    """A daemon subprocess that is up but not yet serving HTTP (its
    Chromium may still be downloading on first boot)."""

    def __init__(self):
        self.stderr = io.BytesIO()

    def poll(self):
        return None

    def terminate(self):
        pass

    def kill(self):
        pass

    def wait(self, timeout=None):
        return None


class _FakeHealthResponse:
    def __init__(self, status_code: int, body: dict | None = None):
        self.status_code = status_code
        self._body = body or {}

    def json(self):
        return self._body


class _FakeHealthClient:
    """Stands in for the daemon's httpx.AsyncClient during readiness
    polling: either answers /health with a fixed report or raises."""

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.aclosed = False

    async def get(self, _path, timeout=None):
        if self.error is not None:
            raise self.error
        return self.response

    async def aclose(self):
        self.aclosed = True


class BrowserServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_start_fails_soft_when_daemon_dies_without_deadlock(self):
        """Regression: start()'s failure path used to call stop(), which
        re-acquired the _starting lock start() held and deadlocked the
        FastAPI startup (uvicorn never reached "Application startup
        complete", so $PORT never opened)."""
        from agents.browser_service import BrowserService, BrowserServiceError

        service = BrowserService()
        fake = _DeadDaemonProcess()
        with (
            patch(
                "agents.browser_service.subprocess.Popen",
                return_value=fake,
            ),
            patch.object(
                service,
                "_wait_until_ready",
                new=AsyncMock(side_effect=BrowserServiceError("daemon died")),
            ),
        ):
            result = await asyncio.wait_for(service.start(), timeout=5)
        self.assertIs(result, False)
        self.assertFalse(service.is_running)
        # The failure reason must be surfaced for the fail-soft log line.
        self.assertIn("daemon died", service.last_start_error)

        # The lock must have been released: stop() completes promptly.
        await asyncio.wait_for(service.stop(), timeout=5)
        self.assertFalse(service.is_running)

    async def test_ensure_started_waits_for_in_flight_first_boot(self):
        """Regression (Render): a request arriving while the daemon's
        first boot is still downloading Chromium used to pass the
        process-alive check, then fail connecting to the unbound port.
        It must wait for the in-flight start to conclude instead."""
        from agents.browser_service import BrowserService

        service = BrowserService()
        service._process = _AliveDaemonProcess()
        service._ready.clear()

        async def in_flight_start():
            async with service._starting:
                await asyncio.sleep(0.2)
                service._ready.set()

        task = asyncio.create_task(in_flight_start())
        await asyncio.sleep(0)  # let the in-flight start take the lock
        started_at = time.time()
        result = await asyncio.wait_for(service.ensure_started(), timeout=5)
        elapsed = time.time() - started_at
        await task

        self.assertIs(result, True)
        # It waited for the boot instead of returning instantly.
        self.assertGreaterEqual(elapsed, 0.15)
        await service.stop()

    async def test_start_surfaces_engine_failure_detail_over_health(self):
        """When the daemon reports phase=failed, start() must stop polling
        immediately and carry the daemon's reason (missing system
        libraries, bad profile dir, ...) into last_start_error."""
        from agents.browser_service import BrowserService

        service = BrowserService()
        fake_client = _FakeHealthClient(
            response=_FakeHealthResponse(
                503,
                {
                    "ok": False,
                    "phase": "failed",
                    "detail": "Host system is missing dependencies: libnss3.so",
                },
            )
        )
        with (
            patch(
                "agents.browser_service.subprocess.Popen",
                return_value=_AliveDaemonProcess(),
            ),
            patch(
                "agents.browser_service.httpx.AsyncClient",
                return_value=fake_client,
            ),
        ):
            result = await asyncio.wait_for(service.start(), timeout=5)

        self.assertIs(result, False)
        self.assertFalse(service.is_running)
        self.assertIn("Chromium failed to launch", service.last_start_error)
        self.assertIn("libnss3.so", service.last_start_error)
        self.assertTrue(fake_client.aclosed)

    async def test_timeout_error_reports_engine_phase(self):
        """A timeout while the engine is still booting (slow first-run
        Chromium download) must say so instead of a bare 'timed out'."""
        from agents.browser_service import (
            BrowserService,
            BrowserServiceError,
        )

        service = BrowserService()
        service._process = _AliveDaemonProcess()
        service._client = _FakeHealthClient(
            response=_FakeHealthResponse(
                503, {"ok": False, "phase": "starting"}
            )
        )
        with patch.object(service, "_start_timeout", return_value=0.5):
            with self.assertRaises(BrowserServiceError) as ctx:
                await asyncio.wait_for(service._wait_until_ready(), timeout=5)

        message = str(ctx.exception)
        self.assertIn("Timed out", message)
        self.assertIn("process=alive", message)
        self.assertIn("phase=starting", message)

    async def test_timeout_error_reports_connect_failures(self):
        from agents.browser_service import (
            BrowserService,
            BrowserServiceError,
        )

        service = BrowserService()
        service._process = _AliveDaemonProcess()
        service._client = _FakeHealthClient(
            error=httpx.ConnectError("Connection refused")
        )
        with patch.object(service, "_start_timeout", return_value=0.5):
            with self.assertRaises(BrowserServiceError) as ctx:
                await asyncio.wait_for(service._wait_until_ready(), timeout=5)

        message = str(ctx.exception)
        self.assertIn("Timed out", message)
        self.assertIn("process=alive", message)
        self.assertIn("ConnectError", message)

    async def test_dead_daemon_error_includes_exit_code_and_stderr(self):
        from agents.browser_service import (
            BrowserService,
            BrowserServiceError,
        )

        service = BrowserService()
        service._process = _DeadDaemonProcess()
        with self.assertRaises(BrowserServiceError) as ctx:
            await asyncio.wait_for(service._wait_until_ready(), timeout=5)

        message = str(ctx.exception)
        self.assertIn("exited with code 1", message)
        self.assertIn("chromium is not installed", message)

    async def test_stream_events_wraps_connection_failures(self):
        """A connect failure must surface as BrowserServiceError (the
        routes emit a graceful SSE error event) instead of an unhandled
        httpx traceback in the ASGI app."""
        from agents.browser_service import (
            BrowserService,
            BrowserServiceError,
        )

        service = BrowserService()
        service._process = _AliveDaemonProcess()
        service._ready.set()
        service._client = httpx.AsyncClient(
            base_url="http://127.0.0.1:9",
            timeout=httpx.Timeout(2.0, connect=1.0),
        )
        try:
            with self.assertRaises(BrowserServiceError):
                async for _event in service.stream_events():
                    pass
        finally:
            await service.stop()

    async def test_app_boots_the_daemon_lazily_not_at_startup(self):
        """Render's 512MB starter ran out of memory when Chromium booted
        with the app and then idled forever. The daemon must start on
        FIRST USE (the routes and the manager call ensure_started),
        never as a startup handler."""
        from app import server as server_module

        # The boot-time starter (and its task set) is gone entirely.
        self.assertFalse(
            hasattr(server_module, "start_chromium_browser_daemon")
        )
        self.assertFalse(hasattr(server_module, "_BROWSER_STARTUP_TASKS"))
        # Every remaining startup hook stays unrelated to the browser.
        for handler in server_module.app.router.on_startup:
            name = getattr(handler, "__name__", "")
            self.assertNotIn("browser", name.lower())

    async def test_idle_daemon_is_reaped_to_free_memory(self):
        """After the idle window with no live view and no calls, the
        reaper tears the daemon down; the teardown must complete and
        the failure-free shutdown path must have been taken."""
        from agents import browser_service as browser_service_module
        from agents.browser_service import BrowserService

        service = BrowserService()
        service._process = _AliveDaemonProcess()
        service._ready.set()
        fake_client = _FakeHealthClient()

        with (
            patch.object(
                browser_service_module, "REAPER_POLL_SECONDS", 0.05
            ),
            patch.object(
                BrowserService,
                "_idle_shutdown_seconds",
                return_value=0.15,
            ),
            patch.object(
                service, "_stop_process", new=AsyncMock()
            ) as stop_process,
        ):
            service._client = fake_client
            service._ensure_reaper()
            await asyncio.sleep(0.5)

        stop_process.assert_awaited_once()
        self.assertTrue(fake_client.aclosed)
        self.assertIsNone(service._reaper)

    async def test_an_open_live_view_blocks_the_idle_reap(self):
        """A watched browser is in use: while a live-view stream is
        open the reaper must not stop the daemon, and once the viewer
        disconnects the idle shutdown resumes."""
        from agents import browser_service as browser_service_module
        from agents.browser_service import BrowserService

        service = BrowserService()
        service._process = _AliveDaemonProcess()
        service._ready.set()
        service._client = _FakeHealthClient()

        with (
            patch.object(
                browser_service_module, "REAPER_POLL_SECONDS", 0.05
            ),
            patch.object(
                BrowserService,
                "_idle_shutdown_seconds",
                return_value=0.15,
            ),
            patch.object(
                service, "_stop_process", new=AsyncMock()
            ) as stop_process,
        ):
            service._stream_count = 1  # a live view is connected
            service._ensure_reaper()
            await asyncio.sleep(0.5)
            stop_process.assert_not_awaited()  # still watching

            service._stream_count = 0  # the viewer closed the tab
            await asyncio.sleep(0.5)
            stop_process.assert_awaited_once()

    async def test_recent_activity_resets_the_idle_clock(self):
        """Calls and control traffic keep the daemon alive even without
        an open live view; only real silence reaps it."""
        from agents import browser_service as browser_service_module
        from agents.browser_service import BrowserService

        service = BrowserService()
        service._process = _AliveDaemonProcess()
        service._ready.set()
        service._client = _FakeHealthClient()

        with (
            patch.object(
                browser_service_module, "REAPER_POLL_SECONDS", 0.05
            ),
            patch.object(
                BrowserService,
                "_idle_shutdown_seconds",
                return_value=0.2,
            ),
            patch.object(
                service, "_stop_process", new=AsyncMock()
            ) as stop_process,
        ):
            service._ensure_reaper()
            # Half a second of continuous activity — well past the
            # idle window, but every call re-stamps the clock.
            for _ in range(8):
                await asyncio.sleep(0.05)
                service._touch()
            stop_process.assert_not_awaited()
            # Silence: now it reaps.
            await asyncio.sleep(0.5)
            stop_process.assert_awaited_once()

    async def test_idle_shutdown_can_be_disabled(self):
        """TAUT_BROWSER_IDLE_SHUTDOWN_SECONDS=0 keeps the daemon up for
        hosts with memory to spare."""
        from agents import browser_service as browser_service_module
        from agents.browser_service import BrowserService

        service = BrowserService()
        service._process = _AliveDaemonProcess()
        service._ready.set()
        service._client = _FakeHealthClient()

        with (
            patch.object(
                browser_service_module, "REAPER_POLL_SECONDS", 0.05
            ),
            patch.object(
                BrowserService, "_idle_shutdown_seconds", return_value=0
            ),
            patch.object(
                service, "_stop_process", new=AsyncMock()
            ) as stop_process,
        ):
            service._ensure_reaper()
            await asyncio.sleep(0.2)
            stop_process.assert_not_awaited()
            self.assertTrue(service.is_running)

    async def test_live_view_generator_counts_as_in_use(self):
        """stream_events must register the open stream (so the reaper
        cannot kill a watched browser) and unregister it when the
        viewer disconnects — including on errors."""
        from agents.browser_service import BrowserService

        class _FakeScreencastResponse:
            status_code = 200

            def __init__(self, lines):
                self._lines = lines

            async def aiter_lines(self):
                for line in self._lines:
                    yield line
                await asyncio.sleep(30)  # stay open like a live stream

        class _FakeStreamClient:
            def __init__(self, lines):
                self._lines = lines

            def stream(self, _method, _url, timeout=None):
                response = _FakeScreencastResponse(self._lines)

                class _Context:
                    async def __aenter__(self_inner):
                        return response

                    async def __aexit__(self_inner, *_args):
                        return False

                return _Context()

        service = BrowserService()
        service._process = _AliveDaemonProcess()
        service._ready.set()
        service._client = _FakeStreamClient([
            'data: {"type": "tabs", "tabs": []}',
            "",
        ])
        self.assertEqual(service._stream_count, 0)

        generator = service.stream_events()
        first = await generator.__anext__()
        self.assertEqual(first, {"type": "tabs", "tabs": []})
        self.assertEqual(service._stream_count, 1)  # the view is open

        await generator.aclose()  # the viewer disconnected
        self.assertEqual(service._stream_count, 0)

    async def test_stream_registration_survives_connection_failures(self):
        """A stream that dies with a connection error must still
        unregister itself, or one reconnect loop would pin the daemon
        forever."""
        from agents.browser_service import (
            BrowserService,
            BrowserServiceError,
        )

        service = BrowserService()
        service._process = _AliveDaemonProcess()
        service._ready.set()
        service._client = httpx.AsyncClient(
            base_url="http://127.0.0.1:9",
            timeout=httpx.Timeout(2.0, connect=1.0),
        )
        generator = service.stream_events()
        with self.assertRaises(BrowserServiceError):
            async for _event in generator:
                pass
        self.assertEqual(service._stream_count, 0)
        await service.stop()


class ChromiumAutoInstallTests(unittest.IsolatedAsyncioTestCase):
    """A host whose build never downloaded Chromium (for example a
    manually-configured Render service) must heal itself at runtime."""

    async def test_launch_retries_once_after_downloading_chromium(self):
        import tempfile

        from playwright.async_api import Error as PlaywrightError

        with tempfile.TemporaryDirectory() as temp_dir:
            engine = BrowserEngine(Path(temp_dir) / "profile")
            attempts = []

            async def fake_launch():
                attempts.append(1)
                if len(attempts) == 1:
                    raise PlaywrightError(
                        "Executable doesn't exist at "
                        "/ms-playwright/chromium-1200/chrome-linux/chrome"
                    )

            installed = AsyncMock()

            with (
                patch.object(engine, "_launch", side_effect=fake_launch),
                patch.object(engine, "_install_chromium", side_effect=installed),
            ):
                await engine.start()

            self.assertEqual(len(attempts), 2)
            installed.assert_awaited_once()
            await engine.stop()

    async def test_launch_does_not_retry_other_errors(self):
        import tempfile

        from playwright.async_api import Error as PlaywrightError

        with tempfile.TemporaryDirectory() as temp_dir:
            engine = BrowserEngine(Path(temp_dir) / "profile")
            attempts = []

            async def fake_launch():
                attempts.append(1)
                raise PlaywrightError(
                    "Host system is missing dependencies to run browsers"
                )

            installed = AsyncMock()

            with (
                patch.object(engine, "_launch", side_effect=fake_launch),
                patch.object(engine, "_install_chromium", side_effect=installed),
            ):
                with self.assertRaises(PlaywrightError):
                    await engine.start()

            self.assertEqual(len(attempts), 1)
            installed.assert_not_awaited()
            await engine.stop()

    async def test_failed_launch_is_reported_through_health(self):
        """After a failed launch the engine must answer /health with
        phase=failed plus the reason so the backend can surface it."""
        import tempfile

        from playwright.async_api import Error as PlaywrightError

        with tempfile.TemporaryDirectory() as temp_dir:
            engine = BrowserEngine(Path(temp_dir) / "profile")

            async def fake_launch():
                raise PlaywrightError(
                    "Host system is missing dependencies: libnss3.so"
                )

            with patch.object(engine, "_launch", side_effect=fake_launch):
                with self.assertRaises(PlaywrightError):
                    await engine.start()

            report = await engine.health()
            self.assertFalse(report["ok"])
            self.assertEqual(report["phase"], "failed")
            self.assertIn("libnss3.so", report["detail"])

            # stop() resets the state so a later start can retry.
            await engine.stop()
            report = await engine.health()
            self.assertEqual(report["phase"], "idle")
            self.assertNotIn("detail", report)
