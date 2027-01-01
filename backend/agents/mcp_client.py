"""The MCP *client*: connect any external MCP server by URL.

TAUT ships an MCP server (taut_mcp); this module is the other side —
the client a user's chat uses to reach THEIR OWN MCP servers, added on
the home page (name + URL). Every server's tools join the chat's tool
list under prefixed names (``mcp__<server>__<tool>``), so they cannot
collide with TAUT's own tools.

Both standard HTTP transports are attempted in order:
1. streamable HTTP (the modern transport, one endpoint), then
2. the older HTTP+SSE transport for servers that still expose it.

Tool catalogs are cached per URL for a few minutes so a chat request
does not re-list tools it just listed; calls always open a fresh
session.
"""

from __future__ import annotations

import asyncio
import re
import time
from urllib.parse import urlparse

from mcp import ClientSession

from agents.tool_display import images_from_mcp_content

# How long a listed tool catalog stays fresh (listing re-connects and
# initializes an MCP session, so a short cache keeps chats snappy).
TOOL_CACHE_TTL_SECONDS = 5 * 60

_tool_cache: dict[str, tuple[float, list[dict]]] = {}
_tool_cache_lock = asyncio.Lock()

_MAX_TOOL_CHARS = 8000


class McpConnectError(Exception):
    """The server could not be reached or spoke no known MCP protocol."""


def normalize_server_url(url: str) -> str:
    """Validate and lightly normalize a user-entered MCP server URL."""
    candidate = (url or "").strip()
    if not candidate:
        raise ValueError("The MCP server URL cannot be empty")
    if not re.match(r"^https?://", candidate, re.IGNORECASE):
        raise ValueError("The MCP server URL must start with http:// or https://")
    parsed = urlparse(candidate)
    if not parsed.netloc:
        raise ValueError("The MCP server URL has no host")
    return candidate


def _slug(text: str) -> str:
    """A tool-name-safe slug for a server name (letters, digits, _ -)."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "").strip())
    return (cleaned or "server").strip("_-")[:24] or "server"


def prefixed_tool_name(server_name: str, tool_name: str) -> str:
    """The OpenAI-safe chat tool name for one MCP tool.

    Names must stay within 64 chars and [a-zA-Z0-9_-], so the tool name
    is sanitized and truncated with room for the prefix."""
    tool = re.sub(r"[^a-zA-Z0-9_-]+", "_", tool_name or "")[:40].strip("_") or "tool"
    name = f"mcp__{_slug(server_name)}__{tool}"
    return name[:64]


async def _with_session(url: str, operation):
    """Run ``await operation(session)`` inside one client session,
    trying streamable HTTP first, then the SSE transport.

    The transport contexts close deterministically around the
    operation, so one call's teardown can never race the next
    connection. Raises McpConnectError when both transports fail."""
    from mcp.client.sse import sse_client
    from mcp.client.streamable_http import streamablehttp_client

    last_error = None
    for open_transport in (
        lambda: streamablehttp_client(url),
        lambda: sse_client(url),
    ):
        try:
            async with open_transport() as (read, write, *_rest):
                async with ClientSession(read, write) as session:
                    await asyncio.wait_for(session.initialize(), 20)
                    return await operation(session)
        except McpConnectError:
            raise
        except Exception as exc:  # noqa: BLE001 - report and try next transport
            last_error = exc
    raise McpConnectError(
        f"Could not connect to the MCP server: {last_error}"
    )


async def list_tools(url: str, force: bool = False) -> list[dict]:
    """The server's tool catalog: [{name, description, inputSchema}].

    Cached per URL for TOOL_CACHE_TTL_SECONDS; force=True re-lists."""
    url = normalize_server_url(url)
    async with _tool_cache_lock:
        cached = _tool_cache.get(url)
        now = time.monotonic()
        if cached and not force and now - cached[0] < TOOL_CACHE_TTL_SECONDS:
            return cached[1]

    async def operation(session):
        result = await asyncio.wait_for(session.list_tools(), 30)
        return [
            {
                "name": tool.name,
                "description": (tool.description or "").strip(),
                "inputSchema": (
                    schema if isinstance(schema, dict) else {"type": "object"}
                ),
            }
            for tool in getattr(result, "tools", []) or []
            for schema in (getattr(tool, "inputSchema", None),)
        ]

    tools = await _with_session(url, operation)
    for tool in tools:
        tool["inputSchema"].setdefault("type", "object")
    async with _tool_cache_lock:
        _tool_cache[url] = (time.monotonic(), tools)
    return tools


async def call_tool(url: str, name: str, arguments: dict) -> dict:
    """Call one tool on the server; {text, structured, is_error}."""

    async def operation(session):
        return await asyncio.wait_for(
            session.call_tool(name, arguments=arguments or {}), 120
        )

    url = normalize_server_url(url)
    result = await _with_session(url, operation)
    text = ""
    for content in getattr(result, "content", []) or []:
        text += getattr(content, "text", "") or ""
    # MCP tool results carry generated pictures as image content items
    # (base64 + mimeType). They never survived call_tool before — the
    # chat and agent cards could only show text — so they are collected
    # here and ride the tool_activity events.
    images = images_from_mcp_content(getattr(result, "content", []) or [])
    structured = getattr(result, "structuredContent", None)
    if len(text) > _MAX_TOOL_CHARS:
        text = text[:_MAX_TOOL_CHARS] + "\n… (truncated)"
    return {
        "text": text,
        "structured": structured if isinstance(structured, dict) else None,
        "images": images,
        "is_error": bool(getattr(result, "isError", False)),
    }
