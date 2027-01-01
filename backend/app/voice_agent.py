"""The Deepgram Voice Agent WebSocket proxy for TAUT mobile.

One browser WebSocket (``/ws/voice-agent``) carries the whole hands-free
voice loop — mic audio up, spoken audio + transcripts + events back —
while the Deepgram key stays in the server's ``DEEPGRAM_API_KEY``
environment variable (the browser never sees it).

Flow (Deepgram Voice Agent API, ``agent.deepgram.com/v1/agent/converse``):
connect with the key -> receive ``Welcome`` -> send ``Settings`` (our mic
rate in, 24 kHz linear16 out, the STT/LLM/TTS stack) -> wait for
``SettingsApplied`` -> full-duplex proxy of PCM frames and JSON events.

The browser side (frontend/mobile.html) streams mic PCM through an
AudioWorklet, plays the returned 24 kHz PCM, uses ``ConversationText``
for the wake word ("Taut, ..." -> the command runs in TAUT's own chat /
agent APIs) and ``InjectAgentSpeak`` to have TAUT's replies spoken by
the same Deepgram voice. Barge-in (``UserStartedSpeaking``) clears
buffered playback so the user can interrupt the agent mid-sentence.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import websockets

logger = logging.getLogger(__name__)

# Global endpoint (use wss://api.eu.deepgram.com/v1/agent/converse for EU)
DEEPGRAM_AGENT_URL = "wss://agent.deepgram.com/v1/agent/converse"

# The wake interface prompt for Deepgram's managed LLM: it handles the
# small talk, while wake-word commands are executed by TAUT's own LLM in
# the browser (the reply is injected back for speaking via
# InjectAgentSpeak).
DEFAULT_AGENT_PROMPT = (
    "You are the voice interface of TAUT on the user's phone. The user "
    "may say the wake word 'Taut' followed by a command (for example "
    "'Taut, write a goal to my friend'); a separate system executes "
    "wake-word commands and speaks the result, so when you hear the "
    "wake word just acknowledge in one short sentence. For anything "
    "else, be a brief, helpful assistant. Keep replies under two "
    "sentences."
)

router = APIRouter(tags=["voice-agent"])


def build_settings(sample_rate: int, prompt: str) -> dict:
    """Build Deepgram Voice Agent Settings JSON matching browser PCM rates.

    Note: with ``version: "v2"`` (flux-general-en / flux-kit-en) the
    language is embedded in the model name — adding a ``language`` field
    triggers UNPARSABLE_CLIENT_MESSAGE / INVALID_SETTINGS.
    """
    return {
        "type": "Settings",
        "audio": {
            "input": {
                "encoding": "linear16",
                "sample_rate": sample_rate,
            },
            "output": {
                "encoding": "linear16",
                "sample_rate": 24000,
                "container": "none",
            },
        },
        "agent": {
            "listen": {
                "provider": {
                    "type": "deepgram",
                    "version": "v2",
                    "model": "flux-general-en",
                }
            },
            "think": {
                # Managed LLM — uses your Deepgram credit, no separate
                # OpenAI key needed.
                "provider": {
                    "type": "open_ai",
                    "model": "gpt-4o-mini",
                    "temperature": 0.7,
                },
                "prompt": prompt,
            },
            "speak": {
                "provider": {
                    "type": "deepgram",
                    "version": "v2",
                    "model": "flux-kit-en",
                }
            },
            "greeting": "Hi! I am listening. How can I help?",
        },
    }


def _parse_sample_rate(raw: str | None) -> int:
    """Browsers usually capture at 48000 Hz, but some devices use 44100
    or 16000 — the browser always sends its real rate so audio is never
    chipmunked or slowed."""
    try:
        rate = int(raw or 48000)
    except ValueError:
        return 48000
    return rate if 8000 <= rate <= 96000 else 48000


async def _send_error(websocket: WebSocket, description: str) -> None:
    try:
        await websocket.send_text(
            json.dumps({"type": "Error", "description": description})
        )
        await websocket.close(code=1011)
    except Exception:
        pass


@router.websocket("/ws/voice-agent")
async def voice_agent_ws(websocket: WebSocket):
    await websocket.accept()

    # Same session as every other route: the browser (and the Android
    # WebView) send the session cookie on the WebSocket handshake, so
    # the proxy never spends Deepgram credits on strangers.
    email = None
    try:
        email = websocket.session.get("email")
    except Exception:
        email = None
    if not email:
        await _send_error(websocket, "Not authenticated — sign in first.")
        return

    api_key = os.getenv("DEEPGRAM_API_KEY")
    if not api_key:
        await _send_error(
            websocket,
            "Voice is not configured: set DEEPGRAM_API_KEY on the server.",
        )
        return

    sample_rate = _parse_sample_rate(websocket.query_params.get("sample_rate"))
    prompt = websocket.query_params.get("prompt") or DEFAULT_AGENT_PROMPT
    headers = {"Authorization": f"Token {api_key}"}

    try:
        async with websockets.connect(
            DEEPGRAM_AGENT_URL,
            additional_headers=headers,
            ping_interval=20,
            ping_timeout=20,
        ) as dg_ws:
            # 1. Wait for Deepgram Welcome and forward it — with a
            #    timeout, so a stalled upstream never hangs the phone's
            #    voice session in "Connecting…" forever.
            welcome = await asyncio.wait_for(dg_ws.recv(), timeout=20)
            if isinstance(welcome, str):
                await websocket.send_text(welcome)

            # 2. Send Settings immediately after connection opens
            settings = build_settings(sample_rate=sample_rate, prompt=prompt)
            await dg_ws.send(json.dumps(settings))

            # 3. Wait for SettingsApplied before streaming audio (same
            #    timeout: Deepgram answers this in well under a second).
            while True:
                raw_msg = await asyncio.wait_for(dg_ws.recv(), timeout=20)
                if isinstance(raw_msg, bytes):
                    await websocket.send_bytes(raw_msg)
                    continue
                await websocket.send_text(raw_msg)
                try:
                    event = json.loads(raw_msg)
                except json.JSONDecodeError:
                    continue
                event_type = event.get("type")
                if event_type == "SettingsApplied":
                    break
                if event_type == "Error":
                    await websocket.close(code=1011)
                    return

            # 4. Full-duplex proxy: mic PCM <-> Deepgram TTS audio & events
            async def browser_to_deepgram():
                while True:
                    try:
                        msg = await websocket.receive()
                    except (WebSocketDisconnect, RuntimeError):
                        break
                    if msg["type"] == "websocket.disconnect":
                        break
                    try:
                        if msg.get("bytes") is not None:
                            await dg_ws.send(msg["bytes"])
                        elif msg.get("text") is not None:
                            await dg_ws.send(msg["text"])
                    except websockets.exceptions.ConnectionClosed:
                        break

            async def deepgram_to_browser():
                try:
                    async for msg in dg_ws:
                        if isinstance(msg, bytes):
                            await websocket.send_bytes(msg)
                        else:
                            await websocket.send_text(msg)
                except (
                    websockets.exceptions.ConnectionClosed,
                    WebSocketDisconnect,
                    RuntimeError,
                ):
                    # Either end hung up: the other task is cancelled
                    # below — this is a normal end of a voice session.
                    pass

            tasks = {
                asyncio.create_task(browser_to_deepgram()),
                asyncio.create_task(deepgram_to_browser()),
            }
            done, pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                exc = task.exception()
                if exc:
                    logger.warning("Voice agent stream ended with error: %s", exc)

    except WebSocketDisconnect:
        pass
    except asyncio.TimeoutError:
        # Deepgram never completed the handshake: report it instead of
        # hanging the browser's voice session forever.
        await _send_error(
            websocket,
            "Voice service did not answer in time — try again in a moment.",
        )
    except Exception as exc:
        logger.exception("Deepgram Voice Agent proxy failed")
        await _send_error(websocket, str(exc))
