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
    "gmail_send": ("to", "cc", "subject", "body", "is_html"),
    "gmail_reply": ("message_id", "body", "is_html"),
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
    "gmail_send": ("sent", "to", "cc", "subject", "content_type", "message_id"),
    "gmail_reply": ("sent", "to", "subject", "content_type", "message_id"),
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
# MCP servers can answer a tool call with generated pictures in several
# shapes: MCP image content items (base64 + mimeType, collected by
# mcp_client.call_tool into result["images"]), URLs or base64 blobs in
# the structured payload (image_url, images, b64_json, ...), or image
# links inside the text (markdown). These surface the pictures in the
# chat tool cards and the Files tab instead of losing them inside a
# truncated text summary.

MAX_TOOL_IMAGES = 4
MAX_IMAGE_BASE64_CHARS = 2_000_000  # ~1.5 MB binary per picture
MAX_SCAN_DEPTH = 4

_IMAGE_URL_KEY_RE = re.compile(
    r"(image|images?_?url|art|picture|photo|illustration|thumbnail|"
    r"b64_json|b64|base64|image_b64)",
    re.IGNORECASE,
)
_IMAGE_EXTENSION_RE = re.compile(
    r"\.(png|jpe?g|webp|gif|svg|bmp|avif)([?#].*)?$", re.IGNORECASE
)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((https?://[^)\s]+)\)")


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


def _images_from_structured(node, depth: int = 0) -> list[str]:
    """Image sources anywhere inside a structured payload (bounded
    depth): URL lists under image-ish keys, base64 blobs (b64_json,
    b64, base64, image_base64) become data URLs."""
    found: list[str] = []
    if depth > MAX_SCAN_DEPTH:
        return found
    if isinstance(node, dict):
        for key, value in node.items():
            key_str = str(key)
            if _IMAGE_URL_KEY_RE.search(key_str):
                if isinstance(value, list):
                    for item in value:
                        src = _image_from_value(item)
                        if src:
                            found.append(src)
                        elif isinstance(item, dict):
                            # e.g. {"b64_json": "..."} (OpenAI-images shape)
                            blob = _b64_from_dict(item)
                            if blob:
                                found.append(blob)
                else:
                    src = _image_from_value(value)
                    if src:
                        found.append(src)
                    elif isinstance(value, dict):
                        blob = _b64_from_dict(value)
                        if blob:
                            found.append(blob)
                    elif (
                        isinstance(value, str)
                        and re.search(r"b64|base64", key_str, re.IGNORECASE)
                        and value.strip()
                        and len(value) <= MAX_IMAGE_BASE64_CHARS
                    ):
                        # The base64 itself as the value: {"b64_json": "..."}
                        found.append(
                            f"data:image/png;base64,{value.strip()}"
                        )
            elif isinstance(value, str):
                # Unambiguous under any key: a data: image URL, or a
                # link whose path is a picture file ({"data": [{"url":
                # ".../cat.png"}]} has no image-ish parent key).
                stripped = value.strip()
                if (
                    stripped.startswith("data:image/")
                    and len(stripped) <= MAX_URL_CHARS
                ):
                    found.append(stripped)
                elif (
                    _valid_image_url(stripped)
                    and _IMAGE_EXTENSION_RE.search(stripped)
                ):
                    found.append(stripped)
            elif isinstance(value, (dict, list)):
                found.extend(_images_from_structured(value, depth + 1))
    elif isinstance(node, list):
        for item in node:
            found.extend(_images_from_structured(item, depth + 1))
    return found


def _b64_from_dict(value: dict) -> str | None:
    """A data URL from a dict carrying base64 image data."""
    for key in ("b64_json", "b64", "base64", "image_base64"):
        blob = value.get(key)
        if isinstance(blob, str) and blob.strip() and len(blob) <= MAX_IMAGE_BASE64_CHARS:
            mime = str(value.get("mimeType") or value.get("mime_type") or "image/png")
            return f"data:{mime};base64,{blob.strip()}"
    return None


def _images_from_text(text: str) -> list[str]:
    """Image links inside a tool's text output: markdown images and
    bare URLs pointing at picture files."""
    found: list[str] = []
    for match in _MD_IMAGE_RE.finditer(text or ""):
        url = match.group(1)
        if _valid_image_url(url):
            found.append(url)
    for match in re.finditer(r"https?://[^\s)\"'<>]+", text or ""):
        url = match.group(0).rstrip(".,;:!?")
        if _valid_image_url(url) and _IMAGE_EXTENSION_RE.search(url):
            found.append(url)
    return found


# --- Generated videos from tool results ---------------------------------
#
# An MCP video tool (CogVideoX, Veo, and friends) answers with a hosted
# MP4 URL in its text or structured payload — the MCP SDK has no video
# content type yet, so URLs are the common shape and base64 blobs the
# rare one. Videos ride the activity events like the pictures do, but
# base64 payloads are persisted server-side first (see
# persist_chat_tool_videos): the event stream only ever carries local
# or hosted URLs, never megabytes of base64.

MAX_TOOL_VIDEOS = 2
MAX_VIDEO_BASE64_CHARS = 90_000_000  # ~67 MB binary per clip

_VIDEO_URL_KEY_RE = re.compile(
    r"(videos?_?url|video|clip|movie|footage|animation|mp4|b64_video|video_b64|"
    r"video_base64)",
    re.IGNORECASE,
)
_VIDEO_EXTENSION_RE = re.compile(
    r"\.(mp4|webm|mov|m4v|mkv|avi|ogv)([?#].*)?$", re.IGNORECASE
)
_MD_VIDEO_LINK_RE = re.compile(r"\[[^\]]*\]\((https?://[^)\s]+\.(?:mp4|webm|mov|m4v)(?:[?#][^)\s]*)?)\)", re.IGNORECASE)


def _valid_video_url(url) -> bool:
    if not isinstance(url, str):
        return False
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        return False
    return len(url) <= MAX_URL_CHARS


def _video_from_value(value) -> str | None:
    """One video source (an http(s) URL) from a structured value."""
    if isinstance(value, str) and _valid_video_url(value):
        return value.strip()
    if isinstance(value, dict):
        for key in ("url", "video_url", "src", "link", "data"):
            url = value.get(key)
            if isinstance(url, str) and _valid_video_url(url):
                return url.strip()
    return None


def _video_b64_from_dict(value: dict) -> str | None:
    """A data URL from a dict carrying base64 video data."""
    for key in ("b64_json", "b64", "base64", "video_base64"):
        blob = value.get(key)
        if (
            isinstance(blob, str)
            and blob.strip()
            and len(blob) <= MAX_VIDEO_BASE64_CHARS
        ):
            mime = str(
                value.get("mimeType") or value.get("mime_type") or "video/mp4"
            )
            return f"data:{mime};base64,{blob.strip()}"
    return None


def _videos_from_structured(node, depth: int = 0) -> list[str]:
    """Video sources anywhere inside a structured payload (bounded
    depth): URL lists under video-ish keys, picture-file links under
    any key, base64 blobs becoming data URLs."""
    found: list[str] = []
    if depth > MAX_SCAN_DEPTH:
        return found
    if isinstance(node, dict):
        for key, value in node.items():
            key_str = str(key)
            if _VIDEO_URL_KEY_RE.search(key_str):
                if isinstance(value, list):
                    for item in value:
                        src = _video_from_value(item)
                        if src:
                            found.append(src)
                        elif isinstance(item, dict):
                            blob = _video_b64_from_dict(item)
                            if blob:
                                found.append(blob)
                else:
                    src = _video_from_value(value)
                    if src:
                        found.append(src)
                    elif isinstance(value, dict):
                        blob = _video_b64_from_dict(value)
                        if blob:
                            found.append(blob)
                    elif (
                        isinstance(value, str)
                        and re.search(r"b64|base64", key_str, re.IGNORECASE)
                        and value.strip()
                        and len(value) <= MAX_VIDEO_BASE64_CHARS
                    ):
                        found.append(
                            f"data:video/mp4;base64,{value.strip()}"
                        )
            elif isinstance(value, str):
                # Unambiguous under any key: a link whose path is a
                # video file ({"results": [{"url": ".../clip.mp4"}]}).
                stripped = value.strip()
                if _valid_video_url(stripped) and _VIDEO_EXTENSION_RE.search(stripped):
                    found.append(stripped)
            elif isinstance(value, (dict, list)):
                found.extend(_videos_from_structured(value, depth + 1))
    elif isinstance(node, list):
        for item in node:
            found.extend(_videos_from_structured(item, depth + 1))
    return found


def _videos_from_text(text: str) -> list[str]:
    """Video links inside a tool's text output: bare URLs (the common
    shape for video tools) and titled markdown links to video files."""
    found: list[str] = []
    for match in _MD_VIDEO_LINK_RE.finditer(text or ""):
        found.append(match.group(1))
    for match in re.finditer(r"https?://[^\s)\"'<>]+", text or ""):
        url = match.group(0).rstrip(".,;:!?")
        if _valid_video_url(url) and _VIDEO_EXTENSION_RE.search(url):
            found.append(url)
    return found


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


def videos_from_mcp_content(content_items) -> list[dict[str, str]]:
    """Base64 video content items from a raw MCP CallToolResult.

    The MCP SDK has no video content type yet (text / image / audio /
    resource only), so a video tool normally answers with URLs in its
    text or structured payload — but if a server (or a newer SDK)
    surfaces a "video" item all the same, it is collected here so it
    reaches the chat instead of vanishing.
    """
    collected: list[dict[str, str]] = []
    for content in content_items or []:
        if getattr(content, "type", "") != "video":
            continue
        data = (getattr(content, "data", "") or "").strip()
        if not data or len(data) > MAX_VIDEO_BASE64_CHARS:
            continue
        collected.append({
            "data": data,
            "mimeType": getattr(content, "mimeType", None) or "video/mp4",
        })
    return collected


def extract_tool_videos(result) -> list[str]:
    """Video sources from a tool result, for inline chat rendering.

    Same shapes as the pictures: MCP base64 items become data URLs
    (big — they are persisted server-side before anything streams),
    structured payloads give URLs or base64 blobs under video-ish
    keys, and text output gives bare links to video files. Capped at
    two clips per tool run: a rendered video is dozens of megabytes.
    """
    if not isinstance(result, dict) or "error" in result:
        return []
    sources: list[str] = []

    # Base64 video content items from the MCP client.
    for video in result.get("videos") or []:
        if not isinstance(video, dict):
            continue
        data = str(video.get("data") or "").strip()
        if not data or len(data) > MAX_VIDEO_BASE64_CHARS:
            continue
        mime = str(video.get("mimeType") or "video/mp4")
        sources.append(f"data:{mime};base64,{data}")

    # URLs / base64 blobs anywhere in the structured payload.
    structured = result.get("structured")
    if isinstance(structured, (dict, list)):
        sources.extend(_videos_from_structured(structured))

    # Video links in the text output (bare links; markdown ![...] is a
    # picture, but a titled [link](…mp4) counts too).
    text = result.get("text")
    if isinstance(text, str):
        sources.extend(_videos_from_text(text))

    seen: set[str] = set()
    unique: list[str] = []
    for src in sources:
        if src not in seen:
            seen.add(src)
            unique.append(src)
        if len(unique) >= MAX_TOOL_VIDEOS:
            break
    return unique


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

    # URLs / base64 blobs anywhere in the structured payload.
    structured = result.get("structured")
    if isinstance(structured, (dict, list)):
        sources.extend(_images_from_structured(structured))

    # Image links in the text output (markdown or bare picture URLs).
    text = result.get("text")
    if isinstance(text, str):
        sources.extend(_images_from_text(text))

    seen: set[str] = set()
    unique: list[str] = []
    for src in sources:
        if src not in seen:
            seen.add(src)
            unique.append(src)
        if len(unique) >= MAX_TOOL_IMAGES:
            break
    return unique


def result_for_model(
    result, images: list[str], saved_paths=(),
    videos: list[str] = (), video_paths=(),
) -> dict:
    """The tool result the LLM should see: identical to ``result`` but
    with the image and video payloads replaced by a short note.

    A generated picture can be megabytes of base64 and a rendered video
    dozens of them — sending either to the model does nothing but blow
    the tool-message size cap and corrupt the run (the model sees a
    truncated, unreadable JSON blob). The model just needs to know the
    media exists, that it is already displayed to the user in the
    chat, and where it was saved, so it never re-generates it; the
    event stream keeps the real sources for the UI.
    """
    if not isinstance(result, dict):
        return result
    trimmed = {
        key: value
        for key, value in result.items()
        if key not in ("images", "videos")
    }
    if images:
        note = (
            f"{len(images)} image(s) were generated and are shown to the "
            "user in the chat"
        )
        paths = [str(path) for path in (saved_paths or []) if path]
        if paths:
            note += (
                " and saved to the chat's Files tab as "
                + ", ".join(paths[: MAX_TOOL_IMAGES])
            )
        note += (
            ". Describe them briefly if relevant, do not attempt to "
            "include the image data, and do not generate them again."
        )
        trimmed["images_generated"] = note
    if videos:
        note = (
            f"{len(videos)} video(s) were generated and are shown to the "
            "user in the chat"
        )
        vpaths = [str(path) for path in (video_paths or []) if path]
        if vpaths:
            note += (
                " and saved to the chat's Files tab as "
                + ", ".join(vpaths[: MAX_TOOL_VIDEOS])
            )
        note += (
            ". Describe them briefly if relevant, do not attempt to "
            "include the video data, and do not generate them again."
        )
        trimmed["videos_generated"] = note
    # Any remaining oversized base64-ish string (embedded in structured
    # output instead of an image field) is collapsed too.
    if isinstance(trimmed.get("structured"), (dict, list)):
        trimmed["structured"] = _collapse_large_blobs(trimmed["structured"])
    return trimmed


def _collapse_large_blobs(node, depth: int = 0):
    """Recursively replace huge base64-looking strings with a marker."""
    if depth > MAX_SCAN_DEPTH:
        return node
    if isinstance(node, dict):
        return {
            key: _collapse_large_blobs(value, depth + 1)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_collapse_large_blobs(item, depth + 1) for item in node]
    if (
        isinstance(node, str)
        and len(node) > 8000
        and re.fullmatch(r"[A-Za-z0-9+/=\s]+", node[:8000]) is not None
    ):
        return f"[{len(node)} characters of base64 image data omitted]"
    return node
