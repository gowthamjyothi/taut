#!/usr/bin/env python3
"""Static checks for the chat topic-image feature in frontend/index.html.

The panel must not be a live-only decoration anymore: after a reply
completes, the client saves the panel into the chat's history, and the
history render draws the saved panels again on reload. These checks grep
the frontend for every leg of that loop, so a refactor that silently
drops one of them fails loudly here instead of quietly regressing the
reload experience.

Run from anywhere:
    python scripts/check_topic_images_front.py
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend" / "index.html"

CHECKS = []


def check(name):
    def register(fn):
        CHECKS.append((name, fn))
        return fn
    return register


@check("loadTopicImages returns the payload for saving")
def _load_returns_payload(source):
    in_loader = _function_body(source, "async function loadTopicImages")
    return "return data" in in_loader and "return null" in in_loader


@check("loadTopicImages still renders the live panel")
def _load_renders(source):
    in_loader = _function_body(source, "async function loadTopicImages")
    return "buildTopicImagesPanel(data, images)" in in_loader


@check("saveTopicImages POSTs to /api/chat/images/save")
def _save_endpoint(source):
    in_saver = _function_body(source, "async function saveTopicImages")
    return (
        '"/api/chat/images/save"' in in_saver
        and "chat_id, prompt, panel" in in_saver
    )


@check("saveTopicImages skips empty panels")
def _save_guard(source):
    in_saver = _function_body(source, "async function saveTopicImages")
    return "!panel || !Array.isArray(panel.images)" in in_saver


@check("send() captures the images promise from the side worker")
def _send_captures_promise(source):
    in_send = _function_body(source, "async function send()")
    return (
        "const imagesPromise = loadTopicImages(" in in_send
        and ".catch(() => null)" in in_send
    )


@check("send() saves the panel once the reply stream completed")
def _send_saves_after_stream(source):
    return (
        "imagesPromise.then(panel => saveTopicImages(" in source
    )


@check("the history render handles role \"image\" entries")
def _render_image_role(source):
    in_render = _function_body(source, "function render_chat_messages")
    return (
        'message.role === "image"' in in_render
        and "buildTopicImagesPanel(panel, images)" in in_render
        and "safeTopicUrl(item.url)" in in_render
    )


@check("saved panels still pass through the URL guard")
def _url_guard(source):
    return (
        "function safeTopicUrl(url)" in source
        and "PRIVATE_HOST_PATTERN" in source
    )


@check("image cards stay lazy and no-referrer")
def _card_safety(source):
    in_card = _function_body(source, "function buildTopicImageCard")
    return (
        'img.loading = "lazy"' in in_card
        and 'img.referrerPolicy = "no-referrer"' in in_card
        and 'rel = "noopener noreferrer"' in in_card
    )


def _function_body(source, signature):
    """The text of one function (brace matching, no parsing games). The
    parameter list is skipped first — loadTopicImages({prompt, anchor})
    has braces of its own."""
    start = source.find(signature)
    if start == -1:
        return ""
    paren = source.find("(", start)
    close = source.find(")", paren)
    cursor = source.find("{", close)
    depth = 0
    for position in range(cursor, len(source)):
        if source[position] == "{":
            depth += 1
        elif source[position] == "}":
            depth -= 1
            if depth == 0:
                return source[start:position + 1]
    return source[start:]


def main():
    source = FRONTEND.read_text(encoding="utf-8")
    failed = 0
    for name, verify in CHECKS:
        if verify(source):
            print(f"  ok  {name}")
        else:
            failed += 1
            print(f"FAIL  {name}")
    print()
    print(f"{len(CHECKS) - failed}/{len(CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
