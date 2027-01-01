"""Tests for the Google integration: Login with Google plus the Gmail,
Google Tasks, and Calendar tools in the chat.

Coverage:
- GoogleClient against a mocked Google REST surface (token refresh,
  search/read/send/reply, tasks, calendar, error mapping).
- Timestamp normalization helpers.
- The chat wiring: tools offered only to connected users, dispatch,
  status text, and the plain-chat default staying untouched.
- The OAuth endpoints (redirect build, state check, callback upsert).
- The agent plugin wiring (_google_environment gating + catalog entry).
"""

import base64
import email as email_lib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlparse

import httpx

from app import server as server_module
from agents.login_context import (
    clear_login_context,
    current_login_email,
    current_login_provider,
    google_connection_allowed,
    set_login_context,
)
from taut_mcp.server.tools import google as google_tools
from taut_mcp.server.tools.google import GoogleClient, GoogleError


EMAIL = "user@example.test"
CHAT_ID = "chat-1"


# --- GoogleClient test helpers ---------------------------------------------

class _GoogleTransport:
    """Routes httpx calls to a mocked Google REST surface."""

    def __init__(self):
        self.requests = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = request.url
        if str(url).startswith("https://oauth2.googleapis.com/token"):
            if "bad-refresh" in (request.content.decode() or ""):
                return httpx.Response(
                    400,
                    json={"error": "invalid_grant",
                          "error_description": "Token has been expired"},
                )
            return httpx.Response(200, json={
                "access_token": "at-1",
                "expires_in": 3600,
                "token_type": "Bearer",
            })
        path = url.path
        raw_query = url.query
        if isinstance(raw_query, bytes):
            raw_query = raw_query.decode()
        query = parse_qs(raw_query)

        # Gmail
        if path == "/gmail/v1/users/me/messages" and request.method == "GET":
            return httpx.Response(200, json={
                "messages": [{"id": "m-1"}, {"id": "m-2"}]
            })
        if path == "/gmail/v1/users/me/messages/m-1":
            if query.get("format") == ["full"]:
                return httpx.Response(200, json={
                    "id": "m-1",
                    "snippet": "the invoice",
                    "payload": {
                        "headers": [
                            {"name": "From", "value": "billing@corp.test"},
                            {"name": "To", "value": EMAIL},
                            {"name": "Subject", "value": "Invoice 42"},
                            {"name": "Date", "value": "Mon, 1 Jan 2026"},
                        ],
                        "mimeType": "text/plain",
                        "body": {"data": base64.urlsafe_b64encode(
                            "Pay by Friday.".encode()
                        ).decode()},
                    },
                })
            metadata_headers = query.get("metadataHeaders", [])
            if "Message-ID" in metadata_headers:
                return httpx.Response(200, json={
                    "payload": {"headers": [
                        {"name": "From", "value": "boss@corp.test"},
                        {"name": "Subject", "value": "Status?"},
                        {"name": "Message-ID", "value": "<abc@corp.test>"},
                        {"name": "References", "value": "<ref@corp.test>"},
                    ]}
                })
            return httpx.Response(200, json={
                "id": "m-1",
                "snippet": "about the report",
                "payload": {"headers": [
                    {"name": "From", "value": "boss@corp.test"},
                    {"name": "Subject", "value": "The report"},
                    {"name": "Date", "value": "Mon, 1 Jan 2026"},
                ]},
            })
        if path == "/gmail/v1/users/me/messages/m-html" and request.method == "GET":
            return httpx.Response(200, json={
                "id": "m-html",
                "snippet": "",
                "payload": {
                    "headers": [
                        {"name": "From", "value": "a@b.test"},
                        {"name": "Subject", "value": "News"},
                    ],
                    "mimeType": "text/html",
                    "body": {"data": base64.urlsafe_b64encode(
                        b"<p>Hello <b>world</b></p>"
                    ).decode()},
                },
            })
        if path == "/gmail/v1/users/me/messages/send":
            return httpx.Response(200, json={
                "id": "sent-1", "threadId": "t-1"
            })

        # Tasks
        if path == "/tasks/v1/lists/@default/tasks":
            if request.method == "GET":
                return httpx.Response(200, json={
                    "items": [
                        {"id": "t-1", "title": "Call bank",
                         "status": "needsAction", "due": None},
                    ]
                })
            if request.method == "POST":
                return httpx.Response(200, json={
                    "id": "t-2",
                    "title": json.loads(request.content)["title"],
                    "status": "needsAction",
                    "due": json.loads(request.content).get("due"),
                })
        if path.startswith("/tasks/v1/lists/@default/tasks/"):
            return httpx.Response(200, json={
                "id": "t-1", "title": "Call bank", "status": "completed",
            })

        # Calendar
        if path == "/calendar/v3/calendars/primary/events":
            if request.method == "GET":
                return httpx.Response(200, json={
                    "items": [
                        {"id": "e-1", "summary": "Standup",
                         "start": {"dateTime": "2026-12-27T09:00:00Z"},
                         "end": {"dateTime": "2026-12-27T09:30:00Z"}},
                    ]
                })
            if request.method == "POST":
                return httpx.Response(200, json={
                    "id": "e-2",
                    "summary": json.loads(request.content)["summary"],
                    "start": json.loads(request.content)["start"],
                    "end": json.loads(request.content)["end"],
                    "htmlLink": "https://calendar.google.test/e-2",
                })

        return httpx.Response(404, json={"error": {"message": f"no route for {path}"}})


def _client(transport=None):
    transport = transport or _GoogleTransport()
    client = GoogleClient(
        "cid", "csecret", "refresh-tok", EMAIL,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(transport.handler)
        ),
    )
    return client, transport


class GoogleClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_refreshes_token_then_searches_gmail(self):
        client, transport = _client()
        try:
            result = await client.gmail_search("from:boss report", max_results=5)
        finally:
            await client.aclose()
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["messages"][0]["id"], "m-1")
        self.assertEqual(result["messages"][0]["from"], "boss@corp.test")
        self.assertEqual(result["messages"][0]["subject"], "The report")
        # The token refresh happened first and the API carried the bearer.
        token_call, api_call = transport.requests[0], transport.requests[1]
        self.assertIn("grant_type=refresh_token", token_call.content.decode())
        self.assertEqual(api_call.headers["Authorization"], "Bearer at-1")

    async def test_search_rejects_empty_query(self):
        client, _ = _client()
        try:
            with self.assertRaises(GoogleError):
                await client.gmail_search("   ")
        finally:
            await client.aclose()

    async def test_gmail_read_extracts_plain_body(self):
        client, _ = _client()
        try:
            result = await client.gmail_read("m-1")
        finally:
            await client.aclose()
        self.assertEqual(result["subject"], "Invoice 42")
        self.assertEqual(result["body"], "Pay by Friday.")
        self.assertFalse(result["truncated"])

    async def test_gmail_read_strips_html_body(self):
        client, _ = _client()
        try:
            result = await client.gmail_read("m-html")
        finally:
            await client.aclose()
        self.assertIn("Hello world", result["body"])

    async def test_gmail_send_builds_mime_and_sends(self):
        client, transport = _client()
        try:
            result = await client.gmail_send(
                "a@b.test, c@d.test", "Hello", "Line one\nLine two", cc="x@y.test"
            )
        finally:
            await client.aclose()
        self.assertTrue(result["sent"])
        self.assertEqual(result["to"], ["a@b.test", "c@d.test"])
        self.assertEqual(result["message_id"], "sent-1")
        send_call = transport.requests[-1]
        raw = json.loads(send_call.content)["raw"]
        message = email_lib.message_from_bytes(
            base64.urlsafe_b64decode(raw)
        )
        self.assertEqual(message["To"], "a@b.test, c@d.test")
        self.assertEqual(message["Cc"], "x@y.test")
        self.assertEqual(message["Subject"], "Hello")
        self.assertIn(
            "Line one", message.get_payload(decode=True).decode("utf-8")
        )

    async def test_gmail_send_rejects_bad_recipients(self):
        client, _ = _client()
        try:
            with self.assertRaises(GoogleError):
                await client.gmail_send("not-an-email", "S", "B")
            with self.assertRaises(GoogleError):
                await client.gmail_send("a@b.test", "", "B")
            with self.assertRaises(GoogleError):
                await client.gmail_send("a@b.test", "S", "   ")
        finally:
            await client.aclose()

    async def test_gmail_send_html_builds_alternative_multipart(self):
        client, transport = _client()
        try:
            result = await client.gmail_send(
                "a@b.test",
                "Report",
                "<div>Hi<br><b>Team</b></div>",
                is_html=True,
            )
        finally:
            await client.aclose()
        self.assertEqual(result["content_type"], "html")
        raw = json.loads(transport.requests[-1].content)["raw"]
        message = email_lib.message_from_bytes(
            base64.urlsafe_b64decode(raw)
        )
        self.assertTrue(message.is_multipart())
        self.assertEqual(message.get_content_type(), "multipart/alternative")
        parts = message.get_payload()
        self.assertEqual(
            parts[0].get_content_type(), "text/plain"
        )
        self.assertEqual(parts[1].get_content_type(), "text/html")
        self.assertIn("Hi", parts[0].get_payload(decode=True).decode("utf-8"))
        self.assertNotIn(
            "<div>", parts[0].get_payload(decode=True).decode("utf-8")
        )
        self.assertIn(
            "<b>Team</b>",
            parts[1].get_payload(decode=True).decode("utf-8"),
        )

    async def test_gmail_send_autodetects_html_body(self):
        client, transport = _client()
        try:
            result = await client.gmail_send(
                "a@b.test", "S", "<p>Layout email</p>"
            )
        finally:
            await client.aclose()
        self.assertEqual(result["content_type"], "html")
        raw = json.loads(transport.requests[-1].content)["raw"]
        message = email_lib.message_from_bytes(
            base64.urlsafe_b64decode(raw)
        )
        self.assertEqual(message.get_content_type(), "multipart/alternative")

    async def test_gmail_send_embeds_inline_images_as_cid(self):
        client, transport = _client()
        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
            "AAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
        )
        body = (
            '<div>Report</div><img src="image_1.png">'
            '<img src="https://example.test/web.png">'
        )
        try:
            result = await client.gmail_send(
                "a@b.test",
                "With picture",
                body,
                is_html=True,
                inline_images=[{"filename": "image_1.png", "content": png}],
            )
        finally:
            await client.aclose()
        self.assertEqual(result["content_type"], "html")
        raw = json.loads(transport.requests[-1].content)["raw"]
        message = email_lib.message_from_bytes(
            base64.urlsafe_b64decode(raw)
        )
        self.assertEqual(message.get_content_type(), "multipart/related")
        alternative, image = message.get_payload()
        self.assertEqual(
            alternative.get_content_type(), "multipart/alternative"
        )
        html_part = alternative.get_payload()[1]
        html = html_part.get_payload(decode=True).decode("utf-8")
        self.assertIn('src="cid:image_1.png@taut.inline"', html)
        # A web-search image URL is a real link: it stays as-is.
        self.assertIn('src="https://example.test/web.png"', html)
        self.assertEqual(image.get_content_type(), "image/png")
        self.assertEqual(
            image["Content-ID"], "<image_1.png@taut.inline>"
        )
        self.assertEqual(
            image.get_payload(decode=True), png
        )

    async def test_gmail_send_plain_body_with_images_wraps_them_inline(self):
        client, transport = _client()
        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
            "AAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
        )
        try:
            result = await client.gmail_send(
                "a@b.test",
                "Plain plus picture",
                "Line one\nLine two",
                inline_images=[{"filename": "shot.png", "content": png}],
            )
        finally:
            await client.aclose()
        self.assertEqual(result["content_type"], "text")
        raw = json.loads(transport.requests[-1].content)["raw"]
        message = email_lib.message_from_bytes(
            base64.urlsafe_b64decode(raw)
        )
        self.assertEqual(message.get_content_type(), "multipart/related")
        alternative, image = message.get_payload()
        plain, html = alternative.get_payload()
        self.assertEqual(plain.get_content_type(), "text/plain")
        self.assertIn(
            "Line one", plain.get_payload(decode=True).decode("utf-8")
        )
        self.assertIn("shot.png@taut.inline", html.get_payload(decode=True).decode("utf-8"))
        self.assertEqual(image["Content-ID"], "<shot.png@taut.inline>")

    async def test_gmail_send_rejects_oversized_images(self):
        client, _ = _client()
        try:
            with self.assertRaises(GoogleError):
                await client.gmail_send(
                    "a@b.test",
                    "S",
                    "b",
                    inline_images=[
                        {"filename": "big.png", "content": b"x" * (11 * 1024 * 1024)}
                    ],
                )
        finally:
            await client.aclose()

    async def test_gmail_reply_keeps_the_thread(self):
        client, transport = _client()
        try:
            result = await client.gmail_reply("m-1", "Here it is.")
        finally:
            await client.aclose()
        self.assertTrue(result["sent"])
        self.assertEqual(result["to"], "boss@corp.test")
        self.assertEqual(result["subject"], "Re: Status?")
        raw = json.loads(transport.requests[-1].content)["raw"]
        message = email_lib.message_from_bytes(
            base64.urlsafe_b64decode(raw)
        )
        self.assertEqual(message["In-Reply-To"], "<abc@corp.test>")
        self.assertIn("<ref@corp.test>", message["References"])
        self.assertIn("<abc@corp.test>", message["References"])

    async def test_tasks_list_and_create_and_complete(self):
        client, transport = _client()
        try:
            listed = await client.tasks_list()
            created = await client.tasks_create(
                "Book the trip", notes="Morning flight", due="2026-12-31"
            )
            done = await client.tasks_complete("t-1")
        finally:
            await client.aclose()
        self.assertEqual(listed["tasks"][0]["title"], "Call bank")
        self.assertTrue(created["created"])
        self.assertEqual(created["due"], "2026-12-31T00:00:00Z")
        self.assertTrue(done["completed"])
        create_call = transport.requests[-2]
        self.assertEqual(create_call.method, "POST")
        self.assertEqual(
            json.loads(create_call.content),
            {
                "title": "Book the trip",
                "notes": "Morning flight",
                "due": "2026-12-31T00:00:00Z",
            },
        )
        complete_call = transport.requests[-1]
        self.assertEqual(complete_call.method, "PATCH")
        self.assertEqual(
            json.loads(complete_call.content)["status"], "completed"
        )

    async def test_calendar_list_and_create(self):
        client, _ = _client()
        try:
            listed = await client.calendar_list_events(days=7)
            timed = await client.calendar_create_event(
                "Standup", "2026-12-27T15:00", description="Daily sync"
            )
            allday = await client.calendar_create_event("Offsite", "2027-01-04")
        finally:
            await client.aclose()
        self.assertEqual(listed["events"][0]["summary"], "Standup")
        self.assertEqual(timed["created"], True)
        self.assertEqual(
            timed["start"], {"dateTime": "2026-12-27T15:00:00Z"}
        )
        # A timed event with no end defaults to one hour.
        self.assertEqual(
            timed["end"], {"dateTime": "2026-12-27T16:00:00Z"}
        )
        # A date-only start becomes an all-day event ending next day.
        self.assertEqual(allday["start"], {"date": "2027-01-04"})
        self.assertEqual(allday["end"], {"date": "2027-01-05"})

    async def test_calendar_create_requires_title_and_start(self):
        client, _ = _client()
        try:
            with self.assertRaises(GoogleError):
                await client.calendar_create_event("", "2026-12-27")
            with self.assertRaises(GoogleError):
                await client.calendar_create_event("Dentist", "")
        finally:
            await client.aclose()

    async def test_invalid_grant_maps_to_log_in_again(self):
        client = GoogleClient(
            "cid", "csecret", "bad-refresh", EMAIL,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    400,
                    json={"error": "invalid_grant",
                          "error_description": "Token has been expired"},
                )
            )),
        )
        try:
            with self.assertRaises(GoogleError) as raised:
                await client.tasks_list()
            self.assertIn("log in with Google again", str(raised.exception))
        finally:
            await client.aclose()


class TimestampHelperTests(unittest.TestCase):
    def test_normalize_timestamp_shapes(self):
        self.assertEqual(
            google_tools.normalize_timestamp("2026-12-31"),
            "2026-12-31T00:00:00Z",
        )
        self.assertEqual(
            google_tools.normalize_timestamp("2026-12-31T15:00"),
            "2026-12-31T15:00:00Z",
        )
        self.assertEqual(
            google_tools.normalize_timestamp("2026-12-31T15:00:00"),
            "2026-12-31T15:00:00Z",
        )
        self.assertEqual(
            google_tools.normalize_timestamp("2026-12-31T15:00:00Z"),
            "2026-12-31T15:00:00Z",
        )
        self.assertEqual(
            google_tools.normalize_timestamp("2026-12-31T15:00:00+05:30"),
            "2026-12-31T15:00:00+05:30",
        )
        with self.assertRaises(GoogleError):
            google_tools.normalize_timestamp("tomorrow")

    def test_connection_from_environment_gates_on_env(self):
        env = {
            "TAUT_GOOGLE_CLIENT_ID": "cid",
            "TAUT_GOOGLE_CLIENT_SECRET": "csecret",
            "TAUT_GOOGLE_REFRESH_TOKEN": "rt",
            "TAUT_GOOGLE_ACCOUNT_EMAIL": EMAIL,
        }
        with patch.dict("os.environ", env, clear=False):
            connection = google_tools.connection_from_environment()
        self.assertIsNotNone(connection)
        self.assertEqual(connection.refresh_token, "rt")
        with patch.dict(
            "os.environ",
            {"TAUT_GOOGLE_CLIENT_ID": "", "TAUT_GOOGLE_CLIENT_SECRET": "",
             "TAUT_GOOGLE_REFRESH_TOKEN": ""},
            clear=False,
        ):
            self.assertIsNone(google_tools.connection_from_environment())


# --- Chat wiring tests ------------------------------------------------------


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


class FakeChatTable:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.updates = []

    def select(self, *_columns):
        return self

    def update(self, payload):
        self.updates.append(payload)
        return self

    def eq(self, *_args):
        return self

    def limit(self, _count):
        return self

    def execute(self):
        return SimpleNamespace(data=self.rows)


class FakeGoogleTable:
    """A tiny in-memory taut_google_accounts: eq() really filters (a
    row only matches the email it was stored for — the exact join the
    Google gate relies on), upsert() records its payload."""

    def __init__(self, rows=None):
        self.rows = rows if rows is not None else []
        self.upserts = []
        self._filters: dict = {}

    def select(self, *_columns):
        self._filters = {}
        return self

    def eq(self, column, value):
        self._filters[column] = value
        return self

    def limit(self, _count):
        return self

    def execute(self):
        try:
            matched = [
                row for row in self.rows
                if all(
                    row.get(key) == value
                    for key, value in self._filters.items()
                )
            ]
            return SimpleNamespace(data=matched)
        finally:
            self._filters = {}

    def upsert(self, payload, on_conflict=None):
        self.upserts.append({"payload": payload, "on_conflict": on_conflict})
        return self

    def update(self, _payload):
        return self


def _fake_sup(chat_table, google_table):
    def table(name):
        return chat_table if name == "taut_chats" else google_table
    return SimpleNamespace(table=table)


def _chat_row(history=None):
    return [{
        "chat_id": CHAT_ID,
        "chat_name": "Chat",
        "role": "user",
        "content": json.dumps(history or []),
    }]


def _content_chunk(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(content=text, tool_calls=None),
        )],
    )


def _tool_call_chunk(call_id, name, arguments):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(
                    index=0,
                    id=call_id,
                    function=SimpleNamespace(name=name, arguments=arguments),
                )],
            ),
        )],
    )


class FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class FakeChatLLM:
    model = "test-model"

    def __init__(self, streams):
        self.streams = list(streams)
        self.requests = []

    async def create_completion(self, **kwargs):
        self.requests.append(kwargs)
        stream = self.streams.pop(0)
        if callable(stream):
            stream = stream()
        return stream


def _sse_events(body):
    events = []
    for line in body.split("\n\n"):
        line = line.strip()
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


class _FakeGoogleClient:
    def __init__(self, *_args, **_kwargs):
        self.refresh_token = "rt"
        self.account_email = EMAIL
        self.gmail_search = AsyncMock(return_value={
            "query": "invoice", "count": 1,
            "messages": [{"id": "m-1", "subject": "Invoice 42"}],
        })
        self.tasks_create = AsyncMock(return_value={"created": True})


class ChatGoogleWiringTests(unittest.IsolatedAsyncioTestCase):
    """The Google tools (Gmail, Tasks, Calendar) are NORMAL chat tools in
    the main chat: offered exactly when the session signed in with
    Google AND a usable connection is stored. Every other login state
    keeps the plain toolset and gets the honest fallback line in the
    system prompt instead of a raw error."""

    async def _run_chat(self, llm, chat_table, google_table, provider="google"):
        from app.server import ChatRequest

        request = _fake_request({"email": EMAIL, "provider": provider})
        server_module._GOOGLE_CLIENTS.clear()
        req = ChatRequest(chat_id=CHAT_ID, user_prompt="check mail", effort="low")
        with (
            patch.object(server_module, "llm", llm),
            patch.object(
                server_module, "sup", _fake_sup(chat_table, google_table)
            ),
        ):
            response = await server_module.get_response(req, request)
            body = "".join(
                [part async for part in response.body_iterator]
            )
        return _sse_events(body)

    async def test_connected_google_login_gets_the_chat_tools(self):
        # The user asked in the MAIN chat; the model calls gmail_search
        # as a normal tool and the result feeds the next round.
        llm = FakeChatLLM([
            FakeStream([_tool_call_chunk(
                "call-1", "gmail_search", '{"query": "invoice"}',
            )]),
            FakeStream([_content_chunk("Found the invoice.")]),
        ])
        chat_table = FakeChatTable(rows=_chat_row())
        google_table = FakeGoogleTable(rows=[{"email": EMAIL, "refresh_token": "rt"}])

        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with (
            patch.dict("os.environ", env, clear=False),
            patch.object(server_module, "GoogleClient", _FakeGoogleClient),
        ):
            events = await self._run_chat(llm, chat_table, google_table)

        self.assertEqual(
            llm.requests[0]["tools"],
            server_module.CHAT_TOOLS + server_module.CHAT_GOOGLE_TOOLS,
        )
        system_prompt = llm.requests[0]["messages"][0]["content"]
        self.assertTrue(system_prompt.startswith(server_module.CHAT_SYSTEM_PROMPT))
        self.assertIn("gmail_send", system_prompt)
        # The tool call ran through the Google client and its result
        # reached the model on the next round.
        tool_messages = [
            message
            for message in llm.requests[1]["messages"]
            if message.get("role") == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("Invoice 42", tool_messages[0]["content"])
        # The status line shown while the tool runs.
        statuses = [event["text"] for event in events if event["type"] == "status"]
        self.assertIn("Searching your Gmail...", statuses)
        self.assertEqual(events[-1]["type"], "complete")

    async def test_unconnected_session_calls_the_tool_and_gets_connect_button(self):
        # The session did NOT sign in with Google, but the Google plugin
        # is attached anyway: the model may call gmail_search, the tool
        # answers not-connected (the model then tells the user), and the
        # stream sends google_login_required once so the chat shows its
        # Connect Google button — which opens the Google sign-in tab and
        # returns to TAUT logged in with Google.
        llm = FakeChatLLM([
            FakeStream([_tool_call_chunk(
                "call-1", "gmail_search", '{"query": "invoice"}',
            )]),
            FakeStream([_content_chunk("Connect Google and try again.")]),
        ])
        chat_table = FakeChatTable(rows=_chat_row())
        google_table = FakeGoogleTable(
            rows=[{"email": EMAIL, "refresh_token": "rt"}]
        )

        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with patch.dict("os.environ", env, clear=False):
            events = await self._run_chat(
                llm, chat_table, google_table, provider="github"
            )

        # The plugin was attached, with the connect-first prompt line.
        self.assertEqual(
            llm.requests[0]["tools"],
            server_module.CHAT_TOOLS + server_module.CHAT_GOOGLE_TOOLS,
        )
        self.assertIn(
            server_module.CHAT_GOOGLE_PROMPT_NOT_CONNECTED,
            llm.requests[0]["messages"][0]["content"],
        )
        # The tool ran and its not-connected answer reached the model.
        tool_messages = [
            message
            for message in llm.requests[1]["messages"]
            if message.get("role") == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("not connected", tool_messages[0]["content"])
        # The chat shows its Connect Google button exactly once.
        self.assertEqual(
            [
                event for event in events
                if event["type"] == "google_login_required"
            ],
            [{"type": "google_login_required"}],
        )
        # The live status ran; a failed tool keeps the live text (the
        # card itself shows the error).
        statuses = [event["text"] for event in events if event["type"] == "status"]
        self.assertIn("Searching your Gmail...", statuses)
        self.assertNotIn("Searched your Gmail.", statuses)
        self.assertEqual(events[-1]["type"], "complete")

    async def test_not_configured_keeps_plain_tools_and_says_why(self):
        llm = FakeChatLLM([FakeStream([_content_chunk("Answer.")])])
        chat_table = FakeChatTable(rows=_chat_row())
        google_table = FakeGoogleTable(
            rows=[{"email": EMAIL, "refresh_token": "rt"}]
        )

        with patch.dict(
            "os.environ", {"google_client_id": "", "google_client_secret": ""},
            clear=False,
        ):
            await self._run_chat(llm, chat_table, google_table)

        self.assertEqual(llm.requests[0]["tools"], server_module.CHAT_TOOLS)
        self.assertEqual(
            llm.requests[0]["messages"][0]["content"],
            server_module.CHAT_SYSTEM_PROMPT
            + server_module.CHAT_GOOGLE_PROMPT_NOT_LOGGED_IN,
        )

    async def test_google_login_without_stored_connection_gets_fallback(self):
        # The user DID log in with Google, but no refresh token is stored
        # (the table is missing or the save failed): the chat must say
        # THAT, not tell them to log in with Google again.
        llm = FakeChatLLM([FakeStream([_content_chunk("Answer.")])])
        chat_table = FakeChatTable(rows=_chat_row())
        google_table = FakeGoogleTable(rows=[])

        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with patch.dict("os.environ", env, clear=False):
            events = await self._run_chat(llm, chat_table, google_table)

        self.assertEqual(
            llm.requests[0]["tools"],
            server_module.CHAT_TOOLS + server_module.CHAT_GOOGLE_TOOLS,
        )
        self.assertEqual(
            llm.requests[0]["messages"][0]["content"],
            server_module.CHAT_SYSTEM_PROMPT
            + server_module.CHAT_GOOGLE_PROMPT_NOT_SAVED,
        )
        self.assertEqual([event["type"] for event in events], ["delta", "complete"])

    async def test_github_login_gets_the_plugin_but_never_the_client(self):
        # The loophole this guards: the user's email HAS a connected
        # Google account, but the session signed in with GitHub — the
        # real client must stay away regardless of the stored row. The
        # Google plugin itself stays attached (configured), so the model
        # can try a tool, get the not-connected answer, and the chat
        # shows its Connect Google button instead of failing silently.
        llm = FakeChatLLM([FakeStream([_content_chunk("Answer.")])])
        chat_table = FakeChatTable(rows=_chat_row())
        google_table = FakeGoogleTable(
            rows=[{"email": EMAIL, "refresh_token": "rt"}]
        )

        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with (
            patch.dict("os.environ", env, clear=False),
            patch.object(server_module, "GoogleClient", _FakeGoogleClient),
        ):
            events = await self._run_chat(
                llm, chat_table, google_table, provider="github"
            )

        self.assertEqual(
            llm.requests[0]["tools"],
            server_module.CHAT_TOOLS + server_module.CHAT_GOOGLE_TOOLS,
        )
        self.assertEqual(
            llm.requests[0]["messages"][0]["content"],
            server_module.CHAT_SYSTEM_PROMPT
            + server_module.CHAT_GOOGLE_PROMPT_NOT_CONNECTED,
        )
        self.assertEqual([event["type"] for event in events], ["delta", "complete"])

    async def test_legacy_session_without_provider_fails_closed(self):
        # A session from before the provider was tracked has no
        # "provider" field: the client also fails closed (a re-login
        # fixes it) — the plugin stays attached, though unconnected.
        llm = FakeChatLLM([FakeStream([_content_chunk("Answer.")])])
        chat_table = FakeChatTable(rows=_chat_row())
        google_table = FakeGoogleTable(
            rows=[{"email": EMAIL, "refresh_token": "rt"}]
        )

        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with (
            patch.dict("os.environ", env, clear=False),
            patch.object(server_module, "GoogleClient", _FakeGoogleClient),
        ):
            await self._run_chat(llm, chat_table, google_table, provider=None)

        self.assertEqual(
            llm.requests[0]["tools"],
            server_module.CHAT_TOOLS + server_module.CHAT_GOOGLE_TOOLS,
        )
        self.assertEqual(
            llm.requests[0]["messages"][0]["content"],
            server_module.CHAT_SYSTEM_PROMPT
            + server_module.CHAT_GOOGLE_PROMPT_NOT_CONNECTED,
        )

    async def test_connected_row_for_another_email_is_invisible(self):
        # The stored connection is per email: another account's row
        # must never serve this user, even on a Google login. The
        # plugin stays attached (configured) but nothing connects.
        llm = FakeChatLLM([FakeStream([_content_chunk("Answer.")])])
        chat_table = FakeChatTable(rows=_chat_row())
        google_table = FakeGoogleTable(
            rows=[{"email": "someone-else@example.test", "refresh_token": "rt"}]
        )

        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with patch.dict("os.environ", env, clear=False):
            await self._run_chat(llm, chat_table, google_table, provider="google")

        self.assertEqual(
            llm.requests[0]["tools"],
            server_module.CHAT_TOOLS + server_module.CHAT_GOOGLE_TOOLS,
        )
        self.assertEqual(
            llm.requests[0]["messages"][0]["content"],
            server_module.CHAT_SYSTEM_PROMPT
            + server_module.CHAT_GOOGLE_PROMPT_NOT_SAVED,
        )

    async def test_run_chat_tool_still_rejects_google_names(self):
        # The Google tools are dispatched in _chat_stream before this
        # executor; a stray google name still fails loudly here.
        with self.assertRaises(ValueError) as raised:
            await server_module.run_chat_tool(
                CHAT_ID, "gmail_search", {"query": "invoice"}
            )
        self.assertIn("Unknown chat tool", str(raised.exception))

    def test_status_text_covers_the_google_tools(self):
        self.assertEqual(
            server_module.chat_tool_status("gmail_send"),
            "Sending the email...",
        )
        self.assertEqual(
            server_module.chat_tool_status("tasks_list"),
            "Listing your Google Tasks...",
        )
        # The web tools keep their own lines.
        self.assertEqual(
            server_module.chat_tool_status("web_search"), "Searching the web..."
        )

    def test_google_gate_detail_names_the_real_reason(self):
        # A Google login that could not be stored must not be told to
        # log in with Google again — the detail names the real problem.
        github = server_module.google_gate_detail("github")
        self.assertIn("Login with Google first", github)
        google = server_module.google_gate_detail("google")
        self.assertIn("could not load a usable Google connection", google)
        self.assertIn("taut_google_accounts", google)


# --- OAuth endpoint tests ---------------------------------------------------


class GoogleLoginRouteTests(unittest.IsolatedAsyncioTestCase):
    def _request(self, session=None, headers=None):
        return SimpleNamespace(
            session=session if session is not None else {},
            headers=headers or {
                "host": "taut.twss.shop",
                "x-forwarded-proto": "https",
            },
            url=SimpleNamespace(
                scheme="http", netloc="taut.twss.shop"
            ),
        )

    async def test_login_without_configuration_renders_a_readable_page(self):
        # The sign-in runs as a page navigation, so a missing OAuth client
        # is answered with an HTML page (env vars to set + the redirect
        # URI to register + a retry link), not raw JSON.
        request = self._request()
        with patch.dict(
            "os.environ", {"google_client_id": "", "google_client_secret": ""},
            clear=False,
        ):
            response = await server_module.google_login(request)
        self.assertEqual(response.status_code, 400)
        body = response.body.decode()
        self.assertIn("not configured", body)
        self.assertIn("google_client_id", body)
        self.assertIn("Try the sign-in again", body)

    async def test_login_redirects_to_google_with_state(self):
        request = self._request(session={})
        env = {
            "google_client_id": "cid",
            "google_client_secret": "csecret",
            "google_redirect_uri": "",
        }
        with patch.dict("os.environ", env, clear=False):
            response = await server_module.google_login(request)

        self.assertEqual(response.status_code, 307)
        target = urlparse(response.headers["location"])
        self.assertEqual(target.netloc, "accounts.google.com")
        params = parse_qs(target.query)
        self.assertEqual(params["client_id"], ["cid"])
        self.assertEqual(
            params["redirect_uri"], ["https://taut.twss.shop/api/auth/google/callback"]
        )
        self.assertEqual(params["access_type"], ["offline"])
        # consent keeps the refresh token fresh, and select_account makes
        # Google open the account picker — on phones the device's
        # logged-in accounts appear instead of a fresh email form.
        self.assertEqual(params["prompt"], ["consent select_account"])
        self.assertIn("gmail.readonly", params["scope"][0])
        # The state lands in the session for the callback to verify.
        state = request.session["google_oauth_state"]
        self.assertEqual(params["state"], [state])

    async def test_callback_rejects_state_mismatch_with_a_readable_page(self):
        # An expired/replayed sign-in state shows a retry page, not JSON.
        request = self._request(session={"google_oauth_state": "expected"})
        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with patch.dict("os.environ", env, clear=False):
            response = await server_module.google_callback(
                request, code="c", state="other"
            )
        self.assertEqual(response.status_code, 400)
        body = response.body.decode()
        self.assertIn("expired", body)
        self.assertIn("Try the sign-in again", body)

    async def test_callback_signs_in_and_stores_tokens(self):
        session = {
            "google_oauth_state": "expected",
            "google_redirect_uri":
                "https://taut.twss.shop/api/auth/google/callback",
            # A stale GitHub login in this browser must not survive the
            # Google sign-in.
            "github_token": "gh-old",
            "github_auth": "github_app",
        }
        request = self._request(session=session)
        google_table = FakeGoogleTable()
        token_data = {
            "access_token": "at-1",
            "refresh_token": "rt-1",
            "expires_in": 3600,
            "scope": "openid email",
        }
        userinfo = {
            "email": "user@gmail.test",
            "email_verified": True,
            "name": "Google User",
            "picture": "https://pic",
        }
        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        server_module._GOOGLE_CLIENTS.clear()
        with (
            patch.dict("os.environ", env, clear=False),
            patch.object(server_module, "sup", _fake_sup(
                FakeChatTable(), google_table
            )),
            patch.object(
                server_module, "exchange_code_for_tokens",
                AsyncMock(return_value=token_data),
            ) as exchange,
            patch.object(
                server_module, "fetch_google_userinfo",
                AsyncMock(return_value=userinfo),
            ),
        ):
            response = await server_module.google_callback(
                request, code="c", state="expected"
            )

        exchange.assert_awaited_once_with(
            "c", "cid", "csecret",
            "https://taut.twss.shop/api/auth/google/callback",
        )
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["location"], "/")
        self.assertEqual(request.session["email"], "user@gmail.test")
        self.assertEqual(request.session["user"], "Google User")
        # The session records HOW it signed in: only Google logins
        # reach the Google tools, and the old GitHub token is gone.
        self.assertEqual(request.session["provider"], "google")
        self.assertNotIn("github_token", request.session)
        self.assertNotIn("github_auth", request.session)
        # The refresh token was stored per user for later tool calls.
        upsert = google_table.upserts[0]
        self.assertEqual(upsert["on_conflict"], "email")
        self.assertEqual(upsert["payload"]["email"], "user@gmail.test")
        self.assertEqual(upsert["payload"]["refresh_token"], "rt-1")
        self.assertEqual(upsert["payload"]["access_token"], "at-1")

    async def test_callback_keeps_stored_refresh_token_when_missing(self):
        # Google returns refresh_token only on the first consent.
        session = {"google_oauth_state": "expected"}
        request = self._request(session=session)
        google_table = FakeGoogleTable(rows=[
            {"email": "user@gmail.test", "refresh_token": "old-rt"}
        ])
        token_data = {"access_token": "at-2", "expires_in": 3600}
        userinfo = {"email": "user@gmail.test", "email_verified": True}
        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with (
            patch.dict("os.environ", env, clear=False),
            patch.object(server_module, "sup", _fake_sup(
                FakeChatTable(), google_table
            )),
            patch.object(
                server_module, "exchange_code_for_tokens",
                AsyncMock(return_value=token_data),
            ),
            patch.object(
                server_module, "fetch_google_userinfo",
                AsyncMock(return_value=userinfo),
            ),
        ):
            response = await server_module.google_callback(
                request, code="c", state="expected"
            )
        self.assertEqual(response.status_code, 307)
        self.assertEqual(
            google_table.upserts[0]["payload"]["refresh_token"], "old-rt"
        )


# --- Agent plugin wiring tests -----------------------------------------------


class AgentGoogleEnvironmentTests(unittest.TestCase):
    """The google plugin is back: the coding agent's MCP subprocess may
    receive the Google connection, but only through the gated hook —
    plugin enabled, login allowed, app client configured, and a stored
    refresh token for the signed-in user."""

    def test_manager_exposes_the_gated_google_env_hook(self):
        from agents.manager import AgentManager

        self.assertTrue(hasattr(AgentManager, "_google_connection_env"))

    def _manager_with_db(self, rows=None):
        from agents.manager import AgentManager

        manager = object.__new__(AgentManager)
        manager.db = SimpleNamespace(
            table=lambda _name: FakeGoogleTable(rows)
        )
        return manager

    def test_google_env_requires_every_gate(self):
        from agents import login_context

        login_context.clear_login_context()
        self.addCleanup(login_context.clear_login_context)
        manager = self._manager_with_db(
            [{"email": EMAIL, "refresh_token": "rt"}]
        )
        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with patch.dict("os.environ", env, clear=False):
            # Plugin off: no Google env, whatever else is true.
            self.assertEqual(
                manager._google_connection_env(EMAIL, False), {}
            )
            # No email (utility runs): no Google env.
            self.assertEqual(manager._google_connection_env(None, True), {})
            # Every gate open: the four vars travel.
            full = manager._google_connection_env(EMAIL, True)
            self.assertEqual(
                full,
                {
                    "TAUT_GOOGLE_CLIENT_ID": "cid",
                    "TAUT_GOOGLE_CLIENT_SECRET": "csecret",
                    "TAUT_GOOGLE_REFRESH_TOKEN": "rt",
                    "TAUT_GOOGLE_ACCOUNT_EMAIL": EMAIL,
                },
            )

    def test_google_env_blocked_without_a_stored_connection(self):
        from agents import login_context

        login_context.clear_login_context()
        self.addCleanup(login_context.clear_login_context)
        for rows in (None, [{"email": EMAIL, "refresh_token": ""}]):
            manager = self._manager_with_db(rows)
            with patch.dict(
                "os.environ",
                {"google_client_id": "cid", "google_client_secret": "csecret"},
                clear=False,
            ):
                self.assertEqual(
                    manager._google_connection_env(EMAIL, True), {}
                )

    def test_google_env_blocked_for_a_github_login_request(self):
        from agents import login_context

        # Inside a request, only a Google sign-in may use the stored
        # connection: a GitHub login with the same email gets nothing.
        login_context.set_login_context(EMAIL, "github")
        self.addCleanup(login_context.clear_login_context)
        manager = self._manager_with_db(
            [{"email": EMAIL, "refresh_token": "rt"}]
        )
        with patch.dict(
            "os.environ",
            {"google_client_id": "cid", "google_client_secret": "csecret"},
            clear=False,
        ):
            self.assertEqual(manager._google_connection_env(EMAIL, True), {})

    def test_google_env_blocked_without_the_app_oauth_client(self):
        from agents import login_context

        login_context.clear_login_context()
        self.addCleanup(login_context.clear_login_context)
        manager = self._manager_with_db(
            [{"email": EMAIL, "refresh_token": "rt"}]
        )
        env = {k: "" for k in ("google_client_id", "google_client_secret")}
        with patch.dict("os.environ", env, clear=False):
            self.assertEqual(manager._google_connection_env(EMAIL, True), {})


class GooglePluginCatalogTests(unittest.TestCase):
    def test_google_plugin_is_advertised_again(self):
        from app.github_app import plugin_catalog

        catalog = {plugin["id"] for plugin in plugin_catalog()}
        self.assertIn("google", catalog)
        # The coding agent keeps its real plugins.
        self.assertIn("github", catalog)
        self.assertIn("web", catalog)

    def test_google_plugin_lists_every_google_tool(self):
        from app.github_app import plugin_catalog

        plugin = next(
            item for item in plugin_catalog() if item["id"] == "google"
        )
        self.assertEqual(
            plugin["tools"],
            [
                "gmail_search",
                "gmail_read",
                "gmail_send",
                "gmail_reply",
                "tasks_list",
                "tasks_create",
                "tasks_complete",
                "calendar_list_events",
                "calendar_create_event",
            ],
        )
        # No authorize flow of its own: it rides the Google sign-in's
        # stored connection.
        self.assertEqual(plugin["auth"], {"kind": "none"})


# --- Plugin persistence + GitHub email selection ------------------------------


class PluginToggleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        server_module._GOOGLE_CLIENTS.clear()
        self.addCleanup(server_module._GOOGLE_CLIENTS.clear)

    async def test_toggling_the_google_plugin_is_known(self):
        # The google plugin is a catalog entry again: toggling it on
        # saves it for the agent instead of a 404.
        from app.server import AgentPluginToggleRequest

        request = _fake_request({"email": EMAIL, "provider": "google"})
        req = AgentPluginToggleRequest(enabled=True)
        saved = {}

        async def fake_get_plugins(_agent_id, _email):
            return {"plugins": ["web"]}

        async def fake_save_plugins(_agent_id, _email, plugins):
            saved.update({"plugins": sorted(plugins)})
            return {"plugins": sorted(plugins)}

        with (
            patch.object(
                server_module, "agent_manager",
                SimpleNamespace(
                    get_plugins=fake_get_plugins,
                    save_plugins=fake_save_plugins,
                ),
            ),
        ):
            result = await server_module.toggle_agent_plugin(
                "agent-1", "google", req, request
            )
        self.assertEqual(result, {"plugins": ["google", "web"]})
        self.assertEqual(saved["plugins"], ["google", "web"])

    def _bare_manager(self):
        from agents.manager import AgentManager

        manager = object.__new__(AgentManager)
        manager._agent_locks = {}
        return manager

    async def test_save_plugins_keeps_the_google_plugin(self):
        # "google" is a real plugin id again: saving an agent's selection
        # keeps it alongside web/github instead of dropping it.
        from unittest.mock import patch as _patch

        manager = self._bare_manager()
        project = object.__new__(type("P", (), {}))
        responses = {"plugins": ["web"], "events": []}

        def _noop_lock(_agent_id):
            class _Lock:
                async def __aenter__(self):
                    return None

                async def __aexit__(self, *_exc):
                    return False
            return _Lock()

        with (
            _patch.object(manager, "_agent_lock", _noop_lock),
            _patch.object(manager, "_get_project", AsyncMock(return_value=project)),
            _patch.object(manager, "_load_todos", AsyncMock(return_value=[])),
            _patch.object(manager, "_load_responses", return_value=responses),
            _patch.object(manager, "_save_state", AsyncMock()),
        ):
            result = await manager.save_plugins(
                "agent-1", EMAIL, ["web", "google", "nope"]
            )
        self.assertEqual(result, {"plugins": ["google", "web"]})
        self.assertEqual(responses["plugins"], ["google", "web"])

    async def test_save_plugins_still_rejects_non_lists(self):
        manager = self._bare_manager()
        with self.assertRaises(server_module.HTTPException) as raised:
            await manager.save_plugins("agent-1", EMAIL, "web")
        self.assertEqual(raised.exception.status_code, 400)


class SelectGithubEmailTests(unittest.TestCase):
    """The GitHub login only accepts the primary VERIFIED email."""

    def test_picks_primary_verified(self):
        entries = [
            {"email": "other@x.test", "primary": False, "verified": True},
            {"email": "main@x.test", "primary": True, "verified": True},
        ]
        self.assertEqual(
            server_module._select_github_email(entries), "main@x.test"
        )

    def test_rejects_unverified_primary(self):
        entries = [
            {"email": "main@x.test", "primary": True, "verified": False},
        ]
        self.assertIsNone(server_module._select_github_email(entries))

    def test_rejects_unverified_secondary_even_when_only_email(self):
        # The old fallback accepted ANY email — including one the GitHub
        # user merely listed (someone else's address) — which let a
        # GitHub login land on that email's connected Google account.
        entries = [
            {"email": "victim@x.test", "primary": False, "verified": False},
        ]
        self.assertIsNone(server_module._select_github_email(entries))

    def test_ignores_junk_entries(self):
        entries = [
            "not-a-dict",
            {"email": "", "primary": True, "verified": True},
            {"primary": True, "verified": True},  # no email
        ]
        self.assertIsNone(server_module._select_github_email(entries))


class LoginContextMiddlewareTests(unittest.IsolatedAsyncioTestCase):
    """The login context middleware + its position in the stack."""

    def setUp(self):
        clear_login_context()
        self.addCleanup(clear_login_context)

    async def test_middleware_publishes_the_session_login(self):
        seen = {}

        async def inner_app(scope, receive, send):
            seen["email"] = current_login_email()
            seen["provider"] = current_login_provider()

        middleware = server_module.LoginContextMiddleware(inner_app)
        await middleware(
            {"type": "http", "session": {"email": "e@x.test",
                                         "provider": "github"}},
            None,
            None,
        )
        self.assertEqual(seen, {"email": "e@x.test", "provider": "github"})
        self.assertFalse(google_connection_allowed())

    async def test_middleware_runs_inside_the_session_middleware(self):
        # SessionMiddleware is added AFTER LoginContextMiddleware, so it
        # wraps it: the session is loaded before the login middleware
        # reads it.
        classes = [
            getattr(entry, "cls", None)
            for entry in server_module.app.user_middleware
        ]
        from starlette.middleware.sessions import SessionMiddleware

        self.assertIn(SessionMiddleware, classes)
        self.assertIn(server_module.LoginContextMiddleware, classes)
        # user_middleware is newest-first and the newest is the outermost,
        # so SessionMiddleware (added later) must come first in the list.
        self.assertLess(
            classes.index(SessionMiddleware),
            classes.index(server_module.LoginContextMiddleware),
        )


if __name__ == "__main__":
    unittest.main()
