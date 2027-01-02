#!/usr/bin/env python3
"""A tiny OpenAI-compatible mock LLM server for the E2E rig.

Handles both streaming (stream=True -> SSE chunks) and plain completions
(chat names, recommendations), so the real backend's AsyncOpenAI client
can run against it unmodified."""

import json
import time

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
import uvicorn

app = FastAPI()

REPLY = (
    "Here is a palette for your site:\n\n"
    "- Primary: #1E3A8A\n"
    "- Accent: #F59E0B\n"
    "- Button `#2563EB`\n\n"
    "That is the full plan."
)


def _chunk_delta(delta: dict, finish=None):
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "mock-model",
        "choices": [
            {"index": 0, "delta": delta, "finish_reason": finish}
        ],
    }


@app.post("/v1/chat/completions")
async def completions(request: Request):
    body = await request.json()
    messages = body.get("messages") or []
    # The helper calls (chat title) get a short plain answer.
    is_title = any(
        "concise chat title" in str(m.get("content", ""))
        for m in messages
    )
    text = "Palette Ideas" if is_title else REPLY
    if body.get("stream"):
        async def gen():
            for word in text.split(" "):
                yield (
                    "data: "
                    + json.dumps(_chunk_delta({"content": word + " "}))
                    + "\n\n"
                )
            yield (
                "data: "
                + json.dumps(_chunk_delta({}, finish="stop"))
                + "\n\n"
            )
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "mock-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
