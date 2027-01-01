"""Tests for the Deepgram Voice Agent WebSocket proxy.

The proxy is exercised end to end against a local mock Deepgram server
(a real ``websockets`` server on a loopback port): Welcome forwarding,
the Settings handshake, and the full-duplex audio/event relay — plus the
two guards (a signed-in session and DEEPGRAM_API_KEY) that keep strangers
off the server's Deepgram credit.
"""

import asyncio
import json
import os
import sys
import unittest
from threading import Thread

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi import FastAPI
from fastapi.testclient import TestClient
import websockets

from app import voice_agent as voice_agent_module


class _FakeSessionMiddleware:
    """Pins a signed-in session on every request: the production app
    gets this from the session cookie, which the TestClient handshake
    does not carry."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            scope["session"] = {"email": "tester@example.com"}
        await self.app(scope, receive, send)


def _build_app(with_session=True):
    app = FastAPI()
    app.include_router(voice_agent_module.router)
    if with_session:
        app.add_middleware(_FakeSessionMiddleware)
    return app


class _MockDeepgram:
    """A loopback Deepgram Voice Agent: Welcome -> SettingsApplied, then
    echoes binary frames and text messages back through the proxy."""

    def __init__(self):
        self.server = None
        self.port = None
        self.received_settings = None

    def start(self):
        async def handler(ws):
            await ws.send(json.dumps({"type": "Welcome"}))
            async for message in ws:
                if isinstance(message, bytes):
                    await ws.send(message)  # echo TTS audio back
                    continue
                try:
                    event = json.loads(message)
                except (TypeError, ValueError):
                    continue
                if event.get("type") == "Settings":
                    self.received_settings = event
                    await ws.send(json.dumps({"type": "SettingsApplied"}))
                else:
                    await ws.send(message)  # echo events back

        async def serve():
            async with websockets.serve(handler, "127.0.0.1", 0) as server:
                self.port = server.sockets[0].getsockname()[1]
                await asyncio.Event().wait()

        def run():
            asyncio.new_event_loop().run_until_complete(serve())

        thread = Thread(target=run, daemon=True)
        thread.start()
        while self.port is None:
            import time
            time.sleep(0.02)

    @property
    def url(self):
        return f"ws://127.0.0.1:{self.port}"


class VoiceAgentProxyTests(unittest.TestCase):
    def setUp(self):
        self.mock = _MockDeepgram()
        self.mock.start()
        self._old_url = voice_agent_module.DEEPGRAM_AGENT_URL
        voice_agent_module.DEEPGRAM_AGENT_URL = self.mock.url
        self._old_key = os.environ.pop("DEEPGRAM_API_KEY", None)
        os.environ["DEEPGRAM_API_KEY"] = "test-key"

    def tearDown(self):
        voice_agent_module.DEEPGRAM_AGENT_URL = self._old_url
        if self._old_key is None:
            os.environ.pop("DEEPGRAM_API_KEY", None)
        else:
            os.environ["DEEPGRAM_API_KEY"] = self._old_key

    def test_strangers_without_a_session_are_refused(self):
        client = TestClient(_build_app(with_session=False))
        with client.websocket_connect("/ws/voice-agent") as ws:
            message = json.loads(ws.receive_text())
        self.assertEqual(message["type"], "Error")
        self.assertIn("authenticated", message["description"])

    def test_missing_deepgram_key_reports_configuration(self):
        os.environ.pop("DEEPGRAM_API_KEY", None)
        client = TestClient(_build_app())
        with client.websocket_connect("/ws/voice-agent") as ws:
            message = json.loads(ws.receive_text())
        self.assertEqual(message["type"], "Error")
        self.assertIn("DEEPGRAM_API_KEY", message["description"])

    def test_handshake_and_full_duplex_proxy(self):
        client = TestClient(_build_app())
        with client.websocket_connect(
            "/ws/voice-agent?sample_rate=44100"
        ) as ws:
            # Welcome is forwarded, then SettingsApplied after our
            # Settings reached the (mock) Deepgram server.
            welcome = json.loads(ws.receive_text())
            self.assertEqual(welcome["type"], "Welcome")
            applied = json.loads(ws.receive_text())
            self.assertEqual(applied["type"], "SettingsApplied")

            # The Settings we sent matched the browser's real rate.
            settings = self.mock.received_settings
            self.assertEqual(settings["audio"]["input"]["sample_rate"], 44100)
            self.assertEqual(
                settings["audio"]["output"],
                {"encoding": "linear16", "sample_rate": 24000, "container": "none"},
            )

            # Mic PCM up comes back as spoken audio down.
            frame = b"\x01\x02" * 120
            ws.send_bytes(frame)
            self.assertEqual(ws.receive_bytes(), frame)

            # Events the browser sends (InjectAgentSpeak) pass through.
            event = json.dumps({"type": "InjectAgentSpeak", "text": "hi"})
            ws.send_text(event)
            self.assertEqual(json.loads(ws.receive_text())["type"], "InjectAgentSpeak")

    def test_sample_rate_is_clamped_to_sane_values(self):
        self.assertEqual(voice_agent_module._parse_sample_rate("16000"), 16000)
        self.assertEqual(voice_agent_module._parse_sample_rate("nonsense"), 48000)
        self.assertEqual(voice_agent_module._parse_sample_rate("1"), 48000)
        self.assertEqual(voice_agent_module._parse_sample_rate(None), 48000)

    def test_settings_never_pin_a_language_on_flux_v2(self):
        settings = voice_agent_module.build_settings(48000, "prompt")
        # flux-general-en / flux-kit-en embed the language in the model
        # name: adding one triggers UNPARSABLE_CLIENT_MESSAGE.
        self.assertNotIn("language", json.dumps(settings))


if __name__ == "__main__":
    unittest.main()
