"""The Google account toolset (Gmail, Tasks, Calendar) for TAUT.

This is the Gmail MCP server's own toolset wired into two places as
NORMAL tools — never through the shared Chromium browser:

* the MAIN chat (app.server._chat_stream): the schemas below join the
  web and file tools for every Google-login session with a stored
  connection, so "send an email for me" in the plain chat just runs
  gmail_send;
* the agent window's Browser-tab lane (agents/manager._run_google_lane):
  the same toolset for agent workspaces.

The executor below calls the exact ``GoogleClient`` methods the MCP
server registers as tools (gmail_search, gmail_read, gmail_send,
gmail_reply, tasks_list, tasks_create, tasks_complete,
calendar_list_events, calendar_create_event), so every use case the
Browser tab's dropdown offers runs through the same Gmail / Tasks /
Calendar MCP capability.
"""

from taut_mcp.server.tools.google import GoogleError

# Mirrors the browser lane's caps: the Google lane sees its last few
# exchanges, runs a bounded tool loop, and never repeats one identical
# call forever.
CHAT_GOOGLE_AGENT_MAX_HISTORY = 12
CHAT_GOOGLE_AGENT_MAX_TOOL_ROUNDS = 12
CHAT_GOOGLE_AGENT_REPEAT_LIMIT = 3
CHAT_GOOGLE_AGENT_TOOL_RESULT_CHARS = 8000

_NOT_CONNECTED_ERROR = (
    "Google is not connected; log in with Google (from the login page) "
    "and try again"
)


def chat_google_agent_system_prompt(effort: str) -> str:
    return (
        "You are TAUT's Google apps agent for the Browser tab. You work "
        "on the signed-in user's real Google account through their Gmail "
        "MCP tools: gmail_search searches their Gmail, gmail_read reads "
        "one message, gmail_send sends an email (pass is_html=true for a "
        "formatted HTML email, and pass any pictures this chat generated "
        "in 'images' by filename so they are embedded inline — reference "
        "them in the HTML as <img src=\"filename\">), gmail_reply replies "
        "in a thread, tasks_list lists Google Tasks, tasks_create "
        "creates one, tasks_complete completes one, "
        "calendar_list_events lists upcoming events, and "
        "calendar_create_event creates an event. "
        "RULES, in this order:\n"
        "1. OBEY IMMEDIATELY. The user's message is a command, not a "
        "topic for discussion. If they ask to send an email, call "
        "gmail_send NOW with the details they gave — never open Gmail in "
        "a browser, never ask them to sign in, never describe what you "
        "would do instead of doing it.\n"
        "2. DO EXACTLY WHAT WAS ASKED, NOTHING MORE. The moment the "
        "request is done, STOP and reply with one short confirmation "
        "line, for example: 'Email sent to boss@example.com: Friday "
        "report.' Never browse, scan, summarize, or verify anything the "
        "user did not ask for.\n"
        "3. NEVER INVENT IDS. Never invent Gmail message ids or Google "
        "Task ids: when a request needs one (reply, read, complete), "
        "search or list FIRST and use a real id from the result. If a "
        "detail is genuinely missing (for example the recipient of an "
        "email), ask one short question instead of guessing.\n"
        "4. FOR CHANGING ACTIONS (gmail_send, gmail_reply, "
        "tasks_create, tasks_complete, calendar_create_event) do "
        "exactly what the user asked and nothing more, then report what "
        "you did in one line.\n"
        "5. BE BRIEF. Default reply: one to three short lines. Only "
        "list items when the user asked for mail, tasks, or events — "
        "then a compact list (sender, subject, date / title, due / "
        "summary, when), never full bodies unless asked.\n"
        "6. NEVER LOOP. Never call the same tool with the same "
        "arguments twice; if a tool fails, report the problem in one "
        "line and stop.\n"
        "If the tools report Google is not connected, say the user "
        "should log in with Google from the TAUT login page and try "
        "again. Never claim an action you did not run. "
        f"The requested reasoning effort is {effort}; respect it."
    )


# --- OpenAI tool schemas (the Gmail MCP server's Google toolset) ------------


def _google_tool(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


CHAT_GOOGLE_TOOL_SCHEMAS = {
    "gmail_search": _google_tool(
        "gmail_search",
        "Search the signed-in user's Gmail (supports Gmail operators "
        "like from:, subject:, newer_than:).",
        {
            "query": {"type": "string"},
            "max_results": {"type": "integer", "default": 10},
        },
        ["query"],
    ),
    "gmail_read": _google_tool(
        "gmail_read",
        "Read one Gmail message in full by its id.",
        {"message_id": {"type": "string"}},
        ["message_id"],
    ),
    "gmail_send": _google_tool(
        "gmail_send",
        "Send an email from the user's Gmail account.",
        {
            "to": {
                "type": "string",
                "description": "Comma-separated addresses.",
            },
            "subject": {"type": "string"},
            "body": {
                "type": "string",
                "description": (
                    "Plain text, or HTML when is_html is true / HTML "
                    "tags are detected. Reference an attached image "
                    "as <img src=\"its filename\"> and it renders "
                    "inline for the recipient."
                ),
            },
            "cc": {"type": "string"},
            "is_html": {
                "type": "boolean",
                "default": False,
                "description": (
                    "Set true to send 'body' as a formatted HTML email "
                    "(a plain-text fallback is attached automatically)."
                ),
            },
            "images": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Filenames of pictures this chat generated "
                    "(from result_for_model / the Files tab) to embed "
                    "inline in the email."
                ),
            },
        },
        ["to", "subject", "body"],
    ),
    "gmail_reply": _google_tool(
        "gmail_reply",
        "Reply to one Gmail message, keeping it in its thread.",
        {
            "message_id": {"type": "string"},
            "body": {"type": "string"},
            "is_html": {
                "type": "boolean",
                "default": False,
                "description": "Set true to send the reply as HTML.",
            },
        },
        ["message_id", "body"],
    ),
    "tasks_list": _google_tool(
        "tasks_list",
        "List the user's Google Tasks.",
        {"max_results": {"type": "integer", "default": 25}},
        [],
    ),
    "tasks_create": _google_tool(
        "tasks_create",
        "Create a Google Task on the user's default task list.",
        {
            "title": {"type": "string"},
            "notes": {"type": "string"},
            "due": {
                "type": "string",
                "description": "Date (2026-12-31) or full timestamp.",
            },
        },
        ["title"],
    ),
    "tasks_complete": _google_tool(
        "tasks_complete",
        "Mark one Google Task as completed by id.",
        {"task_id": {"type": "string"}},
        ["task_id"],
    ),
    "calendar_list_events": _google_tool(
        "calendar_list_events",
        "List the user's upcoming Google Calendar events.",
        {
            "max_results": {"type": "integer", "default": 10},
            "days": {"type": "integer", "default": 31},
        },
        [],
    ),
    "calendar_create_event": _google_tool(
        "calendar_create_event",
        "Create an event on the user's primary Google Calendar.",
        {
            "title": {"type": "string"},
            "start": {
                "type": "string",
                "description": "Date (2026-12-31, all-day) or timestamp "
                "(2026-12-31T15:00).",
            },
            "end": {"type": "string"},
            "description": {"type": "string"},
            "location": {"type": "string"},
        },
        ["title", "start"],
    ),
}

CHAT_GOOGLE_TOOLS: list[dict] = list(CHAT_GOOGLE_TOOL_SCHEMAS.values())

CHAT_GOOGLE_TOOL_NAMES = set(CHAT_GOOGLE_TOOL_SCHEMAS)


def google_tool_status(name: str, done: bool = False) -> str:
    """The one-line status shown while one Google tool runs, and its
    past tense once it finished (done=True), so a completed run flips
    from "Searching your Gmail..." to "Searched your Gmail."."""
    statuses = {
        "gmail_search": "Searching your Gmail...",
        "gmail_read": "Reading the email...",
        "gmail_send": "Sending the email...",
        "gmail_reply": "Replying to the email...",
        "tasks_list": "Listing your Google Tasks...",
        "tasks_create": "Creating the Google Task...",
        "tasks_complete": "Completing the Google Task...",
        "calendar_list_events": "Checking your Google Calendar...",
        "calendar_create_event": "Creating the calendar event...",
    }
    if not done:
        return statuses.get(name, "Working on your Google account...")
    finished = {
        "gmail_search": "Searched your Gmail.",
        "gmail_read": "Read the email.",
        "gmail_send": "Sent the email.",
        "gmail_reply": "Replied to the email.",
        "tasks_list": "Listed your Google Tasks.",
        "tasks_create": "Created the Google Task.",
        "tasks_complete": "Completed the Google Task.",
        "calendar_list_events": "Checked your Google Calendar.",
        "calendar_create_event": "Created the calendar event.",
    }
    return finished.get(name, "Finished on your Google account.")


def _error(message: str) -> dict:
    return {"error": str(message)}


def _resolve_inline_images(arguments: dict, chat_images) -> list[dict]:
    """Turn the 'images' filenames the model asked for into client
    payloads, using the pictures this chat generated (the same bytes
    the Files tab shows), so an emailed <img> reference actually has a
    picture behind it."""
    requested = arguments.get("images") or []
    if isinstance(requested, str):
        requested = [requested]
    if not requested:
        return []
    available = {
        str(name).rsplit("/", 1)[-1].lower(): (name, content)
        for name, content in (chat_images or {}).items()
    }
    payloads: list[dict] = []
    missing: list[str] = []
    for name in requested:
        if not isinstance(name, str) or not name.strip():
            continue
        match = available.get(name.strip().rsplit("/", 1)[-1].lower())
        if match is None:
            missing.append(name)
            continue
        payloads.append({"filename": match[0], "content": match[1]})
    if missing:
        known = ", ".join(sorted(available)) or "none yet"
        raise GoogleError(
            "No generated image named "
            + ", ".join(missing)
            + " in this chat (available: " + known + ")"
        )
    return payloads


async def execute_chat_google_tool(
    name: str, arguments, google_client, chat_images=None
) -> dict:
    """Validate and run one Google tool call through the Gmail MCP
    server's own client (the same ``GoogleClient`` methods the MCP
    server registers as tools).

    Validation problems, a missing connection, and Google-side
    failures all come back as ``{"error": ...}`` so the LLM can correct
    itself or explain on the next round.
    """
    if name not in CHAT_GOOGLE_TOOL_SCHEMAS:
        return _error(f"Unknown Google tool: {name}")
    if not isinstance(arguments, dict):
        return _error("Google tool arguments must be a JSON object")
    if google_client is None:
        return _error(_NOT_CONNECTED_ERROR)

    try:
        if name == "gmail_search":
            return await google_client.gmail_search(
                arguments["query"],
                max_results=arguments.get("max_results", 10),
            )
        if name == "gmail_read":
            return await google_client.gmail_read(
                arguments["message_id"],
                max_chars=arguments.get("max_chars", 20000),
            )
        if name == "gmail_send":
            return await google_client.gmail_send(
                arguments["to"],
                arguments["subject"],
                arguments["body"],
                cc=arguments.get("cc", ""),
                is_html=bool(arguments.get("is_html", False)),
                inline_images=_resolve_inline_images(arguments, chat_images),
            )
        if name == "gmail_reply":
            return await google_client.gmail_reply(
                arguments["message_id"],
                arguments["body"],
                is_html=bool(arguments.get("is_html", False)),
            )
        if name == "tasks_list":
            return await google_client.tasks_list(
                max_results=arguments.get("max_results", 25),
            )
        if name == "tasks_create":
            return await google_client.tasks_create(
                arguments["title"],
                notes=arguments.get("notes", ""),
                due=arguments.get("due", ""),
            )
        if name == "tasks_complete":
            return await google_client.tasks_complete(arguments["task_id"])
        if name == "calendar_list_events":
            return await google_client.calendar_list_events(
                max_results=arguments.get("max_results", 10),
                days=arguments.get("days", 31),
            )
        if name == "calendar_create_event":
            return await google_client.calendar_create_event(
                arguments["title"],
                arguments["start"],
                end=arguments.get("end", ""),
                description=arguments.get("description", ""),
                location=arguments.get("location", ""),
            )
        return _error(f"Unhandled Google tool: {name}")
    except GoogleError as exc:
        return _error(exc)
    except KeyError as exc:
        return _error(f"Missing required argument: {exc.args[0]}")
    except (TypeError, ValueError) as exc:
        return _error(exc)


# The use cases the Browser tab's dropdown offers, in display order.
# Each entry: (value, label, template). The template is dropped into
# the lane's composer for the user to fill in; every template maps to
# exactly one Gmail MCP tool (asserted by the tests), so all dropdown
# use cases run through the Gmail MCP server.
GOOGLE_USE_CASES: list[dict] = [
    {
        "value": "",
        "label": "Choose a use case…",
        "template": "",
    },
    {
        "value": "gmail_search",
        "label": "Gmail: search my inbox",
        "template": "Search my Gmail for: ",
    },
    {
        "value": "gmail_read",
        "label": "Gmail: read a message",
        "template": "Search my Gmail for the message, then read it in full: ",
    },
    {
        "value": "gmail_send",
        "label": "Gmail: send an email",
        "template": (
            "Send an email for me.\nTo: \nSubject: \nBody: "
        ),
    },
    {
        "value": "gmail_reply",
        "label": "Gmail: reply to a message",
        "template": (
            "Find this message in my Gmail and reply to it.\n"
            "Message to reply to: \nReply: "
        ),
    },
    {
        "value": "tasks_list",
        "label": "Tasks: list my tasks",
        "template": "List my Google Tasks.",
    },
    {
        "value": "tasks_create",
        "label": "Tasks: create a task",
        "template": (
            "Create a Google Task.\nTitle: \nNotes: \nDue (date): "
        ),
    },
    {
        "value": "tasks_complete",
        "label": "Tasks: complete a task",
        "template": (
            "Find this task in my Google Tasks and mark it completed.\n"
            "Task: "
        ),
    },
    {
        "value": "calendar_list_events",
        "label": "Calendar: my upcoming events",
        "template": "List my upcoming Google Calendar events.",
    },
    {
        "value": "calendar_create_event",
        "label": "Calendar: create an event",
        "template": (
            "Create a Google Calendar event.\nTitle: \n"
            "Start (date or date and time): \nEnd (optional): \n"
            "Location (optional): "
        ),
    },
]

_USE_CASE_TOOL_HINTS = {
    "gmail_search": {"gmail_search"},
    "gmail_read": {"gmail_read"},
    "gmail_send": {"gmail_send"},
    "gmail_reply": {"gmail_reply"},
    "tasks_list": {"tasks_list"},
    "tasks_create": {"tasks_create"},
    "tasks_complete": {"tasks_complete"},
    "calendar_list_events": {"calendar_list_events"},
    "calendar_create_event": {"calendar_create_event"},
}


def use_case_covers_tool(tool_name: str) -> bool:
    """True when some dropdown use case is served by this tool.

    The product promise behind the Browser tab's dropdown: every Google
    tool the Gmail MCP server exposes is reachable through a use case,
    and every use case maps to a real tool.
    """
    return tool_name in _USE_CASE_TOOL_HINTS


def use_case_template(value: str) -> str:
    for entry in GOOGLE_USE_CASES:
        if entry["value"] == value:
            return entry["template"]
    return ""


def _self_check() -> None:
    """Internal consistency: values are unique, non-empty ones map to a
    real tool, and every tool has a use case."""
    values = [entry["value"] for entry in GOOGLE_USE_CASES]
    assert len(values) == len(set(values)), "duplicate use case values"
    for entry in GOOGLE_USE_CASES[1:]:
        assert entry["value"] in _USE_CASE_TOOL_HINTS, entry["value"]
        assert entry["template"].strip(), entry["value"]
    for tool_name in CHAT_GOOGLE_TOOL_NAMES:
        assert use_case_covers_tool(tool_name), tool_name


_self_check()
