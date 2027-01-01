"""Rich display summaries for tool activity events.

The main chat loop (app.server) and the agent harness (agents.manager)
stream ``tool_activity`` events to the frontend, which renders a card per
tool: a stacked-sources card for web searches, a mail card with a sending
animation for Gmail, and a file card wired to the download endpoints.

This module whitelists and truncates the small parts of a tool call the
cards need — never full file contents, never API payloads — so the same
shapes reach the chat window, the agent window, and the public share
page.
"""

from __future__ import annotations

import re

MAX_TEXT_CHARS = 160
MAX_BODY_CHARS = 600
MAX_SNIPPET_CHARS = 200
MAX_SOURCES = 6
MAX_URL_CHARS = 500

# Args the UI cards may see, per tool. Everything else is dropped: file
# contents, patches, and long strings never ride the event stream.
_TOOL_ARG_KEYS: dict[str, tuple[str, ...]] = {
    # Web tools (chat and agent namespaces share the same names)
    "web_search": ("query", "max_results"),
    "web_read": ("url",),
    "browser_search": ("query",),
    "browser_navigate": ("url",),
    "browser_open": ("url", "label"),
    # Gmail (chat tools and the agent Google lane)
    "gmail_send": ("to", "cc", "subject", "body"),
    "gmail_reply": ("message_id", "body"),
    "gmail_search": ("query",),
    "gmail_read": ("message_id",),
    "browser_gmail_send": ("to", "subject", "body"),
    # The ask-user question (options truncated like every list)
    "ask_user": ("question", "options"),
    # Chat file tools
    "create_file": ("path",),
    "edit_file": ("path",),
    "patch_file": ("path",),
    "read_file": ("path",),
    # Agent workspace file tools
    "write_file": ("path",),
    "apply_patch": ("path",),
    "delete_file": ("path",),
    # Google Tasks / Calendar
    "tasks_create": ("title", "notes", "due"),
    "tasks_complete": ("task_id",),
    "calendar_create_event": ("title", "start", "end", "location"),
    # GitHub
    "github_push": ("commit_message",),
}

# Result keys each tool may expose on its card.
_TOOL_RESULT_KEYS: dict[str, tuple[str, ...]] = {
    "gmail_send": ("sent", "to", "cc", "subject", "message_id"),
    "gmail_reply": ("sent", "to", "subject", "message_id"),
    "browser_gmail_send": ("sent", "to", "subject"),
    "create_file": ("path", "bytes", "created"),
    "edit_file": ("path", "updated"),
    "patch_file": ("path", "updated", "hunks_applied"),
    # read_file's result carries the file's content for the MODEL only;
    # the card gets the path alone, never the content.
    "read_file": ("path",),
    "ask_user": ("answer",),
    "write_file": ("path",),
    "apply_patch": ("path",),
    "delete_file": ("path",),
    "web_read": ("url", "title"),
    "browser_navigate": ("url", "title"),
    "browser_open": ("url", "title"),
    "tasks_create": ("title", "due"),
    "calendar_create_event": ("title", "start", "end"),
}


def _bounded_text(value, limit: int) -> str:
    text = str(value or "").strip()
    if len(text) > limit:
        return text[: limit - 1] + "…"
    return text


def summarize_tool_args(name: str, arguments) -> dict | None:
    """The card-safe subset of a tool call's arguments, or None.

    Only whitelisted keys pass through, and every string is truncated:
    the mail card needs the first paragraphs of a body, never the whole
    message, and file contents must not ride the event stream at all.
    """
    keys = _TOOL_ARG_KEYS.get(name)
    if not keys or not isinstance(arguments, dict):
        return None
    summary: dict[str, object] = {}
    for key in keys:
        if key not in arguments:
            continue
        value = arguments[key]
        if isinstance(value, str):
            limit = MAX_BODY_CHARS if key in {"body", "notes"} else MAX_TEXT_CHARS
            summary[key] = _bounded_text(value, limit)
        elif isinstance(value, (int, float)):
            summary[key] = value
    return summary or None


def summarize_tool_result(name: str, result) -> dict | None:
    """Card data parsed from a tool result, or None when no card exists.

    ``result`` is the tool's structured output (or an ``{"error": ...}``
    dict); error results still return None so the card shows the plain
    failed chip instead of half-empty data.
    """
    if not isinstance(result, dict) or "error" in result:
        return None

    if name in {"web_search", "browser_search"}:
        return _search_result(result)

    keys = _TOOL_RESULT_KEYS.get(name)
    if not keys:
        return None
    summary: dict[str, object] = {}
    for key in keys:
        if key not in result:
            continue
        value = result[key]
        if isinstance(value, str):
            limit = MAX_URL_CHARS if key in {"url", "message_id"} else MAX_TEXT_CHARS
            summary[key] = _bounded_text(value, limit)
        elif isinstance(value, (int, float, bool)):
            summary[key] = value
        elif isinstance(value, list) and all(
            isinstance(item, str) for item in value
        ):
            summary[key] = [_bounded_text(item, MAX_TEXT_CHARS) for item in value]
    return summary or None


def _search_result(result: dict) -> dict | None:
    """A web search result becomes the stacked-sources payload: the
    query plus up to six {title, url, snippet} sources."""
    raw_results = result.get("results")
    if not isinstance(raw_results, list):
        return None
    sources: list[dict[str, str]] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        url = _bounded_text(item.get("url"), MAX_URL_CHARS)
        title = _bounded_text(item.get("title"), MAX_TEXT_CHARS) or url
        if not url and not title:
            continue
        sources.append({
            "title": title,
            "url": url,
            "snippet": _bounded_text(item.get("snippet"), MAX_SNIPPET_CHARS),
        })
        if len(sources) >= MAX_SOURCES:
            break
    if not sources:
        return None
    return {
        "query": _bounded_text(result.get("query"), MAX_TEXT_CHARS),
        "sources": sources,
    }


# --- Generated images from tool results ---------------------------------
#
# MCP servers can answer a tool call with generated pictures: either as
# MCP image content items (base64 + mimeType, collected by
# mcp_client.call_tool into result["images"]) or as URLs inside the
# structured payload (image_url, images, art, ...). These surface the
# pictures in the chat tool cards and the Files tab instead of losing
# them inside a truncated text summary.

MAX_TOOL_IMAGES = 4
MAX_IMAGE_BASE64_CHARS = 3_000_000  # ~2.2 MB binary per picture

_IMAGE_URL_KEY_RE = re.compile(
    r"^(image|images?_?url|art|art_url|picture|photo|illustration|thumbnail)s?$",
    re.IGNORECASE,
)


def _valid_image_url(url: str) -> bool:
    if not isinstance(url, str):
        return False
    url = url.strip()
    if not url.startswith(("http://", "https://", "data:image/")):
        return False
    return len(url) <= MAX_URL_CHARS


def _image_from_value(value) -> str | None:
    """One image source (an http(s)/data URL) from a structured value."""
    if isinstance(value, str) and _valid_image_url(value):
        return value.strip()
    if isinstance(value, dict):
        for key in ("url", "image_url", "src", "data"):
            url = value.get(key)
            if isinstance(url, str) and _valid_image_url(url):
                return url.strip()
    return None


def images_from_mcp_content(content_items) -> list[dict[str, str]]:
    """Base64 image content items from a raw MCP CallToolResult.

    Shared by the MCP client (chat lane) and the agent harness (its own
    MCP session): each item becomes {data, mimeType} for
    extract_tool_images to normalize.
    """
    collected: list[dict[str, str]] = []
    for content in content_items or []:
        if getattr(content, "type", "") != "image":
            continue
        data = (getattr(content, "data", "") or "").strip()
        if not data or len(data) > MAX_IMAGE_BASE64_CHARS:
            continue
        collected.append({
            "data": data,
            "mimeType": getattr(content, "mimeType", None) or "image/png",
        })
    return collected


def extract_tool_images(result) -> list[str]:
    """Image sources from a tool result, for inline chat rendering.

    Returns a list of renderable sources — data URLs for base64 image
    content items, plain URLs for hosted pictures — capped in count and
    size so one event never floods the stream. Empty when the tool
    produced no pictures.
    """
    if not isinstance(result, dict) or "error" in result:
        return []
    sources: list[str] = []

    # Base64 image content items from the MCP client.
    for image in result.get("images") or []:
        if not isinstance(image, dict):
            continue
        data = str(image.get("data") or "").strip()
        if not data or len(data) > MAX_IMAGE_BASE64_CHARS:
            continue
        mime = str(image.get("mimeType") or "image/png")
        sources.append(f"data:{mime};base64,{data}")

    # URLs inside the structured payload.
    structured = result.get("structured")
    if isinstance(structured, dict):
        for key, value in structured.items():
            if not _IMAGE_URL_KEY_RE.match(str(key)):
                continue
            if isinstance(value, list):
                for item in value:
                    src = _image_from_value(item)
                    if src:
                        sources.append(src)
            else:
                src = _image_from_value(value)
                if src:
                    sources.append(src)

    seen: set[str] = set()
    unique: list[str] = []
    for src in sources:
        if src not in seen:
            seen.add(src)
            unique.append(src)
        if len(unique) >= MAX_TOOL_IMAGES:
            break
    return unique
