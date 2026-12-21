"""HTTP control API for the TAUT browser daemon.

Bound to 127.0.0.1 only and authenticated with a bearer token that the
backend generates per daemon start. The surface mirrors the old PyQt
companion (`POST /action`) so MCP tool registration stays familiar, and
adds `GET /screencast` — an SSE stream of live browser frames, tab
changes, and navigation events that the backend proxies to the UI.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from browser_daemon.engine import BrowserEngine

TOKEN = os.getenv("TAUT_BROWSER_CONTROL_TOKEN", "")
HEARTBEAT_SECONDS = 5.0


def log(message: str):
    print(f"[browser-daemon] {message}", file=sys.stderr, flush=True)


class ActionRequest(BaseModel):
    action: str
    arguments: dict = {}
    tab_id: str | None = None


class ControlRequest(BaseModel):
    kind: str = "click"
    x: int = 0
    y: int = 0
    button: str = "left"
    key: str = ""
    text: str = ""
    dx: int = 0
    dy: int = 0


def create_app(engine: BrowserEngine) -> FastAPI:
    app = FastAPI(title="TAUT Browser Daemon", docs_url=None, redoc_url=None)

    def require_token(request: Request):
        header = request.headers.get("authorization", "")
        if not TOKEN or header != f"Bearer {TOKEN}":
            raise HTTPException(status_code=401, detail="Invalid daemon token")

    @app.on_event("startup")
    async def _start():
        await engine.start()
        log(f"engine ready, profile={engine.profile_dir}")

    @app.on_event("shutdown")
    async def _stop():
        await engine.stop()

    @app.get("/health")
    async def health():
        return await engine.health()

    @app.post("/action")
    async def action(payload: ActionRequest, _: None = Depends(require_token)):
        engine_method = getattr(engine, payload.action, None)
        if engine_method is None or payload.action.startswith("_"):
            raise HTTPException(status_code=400, detail=f"Unknown action: {payload.action}")
        arguments = dict(payload.arguments)
        if payload.tab_id is not None:
            arguments["tab_id"] = payload.tab_id
        try:
            return await engine_method(**arguments)
        except TypeError as exc:
            raise HTTPException(status_code=400, detail=f"Bad arguments: {exc}") from exc
        except Exception as exc:  # BrowserError and Playwright errors
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/control")
    async def control(payload: ControlRequest, _: None = Depends(require_token)):
        try:
            if payload.kind in {"click", "double", "down", "up", "move"}:
                return await engine.input_mouse(
                    kind=payload.kind, x=payload.x, y=payload.y, button=payload.button
                )
            if payload.kind == "scroll":
                return await engine.scroll(dx=payload.dx, dy=payload.dy)
            if payload.kind == "key":
                return await engine.input_key(key=payload.key)
            if payload.kind == "type":
                return await engine.input_key(text=payload.text[:2000])
            raise HTTPException(status_code=400, detail=f"Unknown control: {payload.kind}")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/screencast")
    async def screencast(_: None = Depends(require_token)):
        queue = engine.subscribe()

        async def stream():
            try:
                yield f"data: {json.dumps(engine.snapshot_event())}\n\n"
                while True:
                    try:
                        event = await asyncio.wait_for(
                            queue.get(), timeout=HEARTBEAT_SECONDS
                        )
                    except asyncio.TimeoutError:
                        yield ": heartbeat\n\n"
                        continue
                    yield f"data: {json.dumps(event)}\n\n"
            finally:
                engine.unsubscribe(queue)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return app
