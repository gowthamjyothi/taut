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

    async def test_google_tools_hidden_without_configuration(self):
        llm = FakeChatLLM([FakeStream([_content_chunk("Answer.")])])
        chat_table = FakeChatTable(rows=_chat_row())
        google_table = FakeGoogleTable(
            rows=[{"email": EMAIL, "refresh_token": "rt"}]
        )

        with patch.dict(
            "os.environ", {"google_client_id": "", "google_client_secret": ""},
            clear=False,
        ):
            events = await self._run_chat(llm, chat_table, google_table)

        self.assertEqual(llm.requests[0]["tools"], server_module.CHAT_TOOLS)
        self.assertEqual(
            llm.requests[0]["messages"][0]["content"],
            server_module.CHAT_SYSTEM_PROMPT,
        )
        self.assertEqual([event["type"] for event in events], ["delta", "complete"])

    async def test_google_tools_hidden_without_login(self):
        llm = FakeChatLLM([FakeStream([_content_chunk("Answer.")])])
        chat_table = FakeChatTable(rows=_chat_row())
        google_table = FakeGoogleTable(rows=[])  # user never logged in

        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with patch.dict("os.environ", env, clear=False):
            events = await self._run_chat(llm, chat_table, google_table)

        self.assertEqual(llm.requests[0]["tools"], server_module.CHAT_TOOLS)
        self.assertEqual([event["type"] for event in events], ["delta", "complete"])

    async def test_connected_user_gets_tools_and_dispatch(self):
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

        # The model was offered the google tools plus the addon prompt.
        self.assertEqual(
            llm.requests[0]["tools"],
            server_module.CHAT_TOOLS + server_module.CHAT_GOOGLE_TOOLS,
        )
        self.assertTrue(
            llm.requests[0]["messages"][0]["content"].startswith(
                server_module.CHAT_SYSTEM_PROMPT
            )
        )
        self.assertIn("gmail_search", llm.requests[0]["messages"][0]["content"])
        # Status before dispatch, then the answer, then complete.
        self.assertEqual(
            [event["type"] for event in events],
            ["status", "delta", "complete"],
        )
        self.assertEqual(events[0]["text"], "Searching your Gmail...")

    async def test_github_login_never_gets_google_tools(self):
        # The loophole this guards: the user's email HAS a connected
        # Google account, but the session signed in with GitHub — the
        # tools must stay away regardless of the stored row.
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

        self.assertEqual(llm.requests[0]["tools"], server_module.CHAT_TOOLS)
        self.assertEqual(
            llm.requests[0]["messages"][0]["content"],
            server_module.CHAT_SYSTEM_PROMPT,
        )
        self.assertEqual([event["type"] for event in events], ["delta", "complete"])

    async def test_legacy_session_without_provider_fails_closed(self):
        # A session from before the provider was tracked has no
        # "provider" field: it also fails closed (a re-login fixes it).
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

        self.assertEqual(llm.requests[0]["tools"], server_module.CHAT_TOOLS)

    async def test_connected_row_for_another_email_is_invisible(self):
        # The stored connection is per email: another account's row
        # must never serve this user, even on a Google login.
        llm = FakeChatLLM([FakeStream([_content_chunk("Answer.")])])
        chat_table = FakeChatTable(rows=_chat_row())
        google_table = FakeGoogleTable(
            rows=[{"email": "someone-else@example.test", "refresh_token": "rt"}]
        )

        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with patch.dict("os.environ", env, clear=False):
            await self._run_chat(llm, chat_table, google_table, provider="google")

        self.assertEqual(llm.requests[0]["tools"], server_module.CHAT_TOOLS)

    async def test_dispatch_requires_a_connection(self):
        result = await server_module.run_chat_tool(
            CHAT_ID, "gmail_search", {"query": "invoice"}, google_client=None
        )
        self.assertIn("error", result)
        self.assertIn("not connected", result["error"])

    async def test_google_tool_names_all_dispatched(self):
        client = _FakeGoogleClient()
        result = await server_module.run_chat_tool(
            CHAT_ID, "gmail_search", {"query": "invoice"},
            google_client=client,
        )
        client.gmail_search.assert_awaited_once_with(
            "invoice", max_results=10
        )
        self.assertEqual(result["messages"][0]["subject"], "Invoice 42")

    def test_status_text_for_google_tools(self):
        self.assertEqual(
            server_module.chat_tool_status("gmail_search"),
            "Searching your Gmail...",
        )
        self.assertEqual(
            server_module.chat_tool_status("calendar_create_event"),
            "Creating the calendar event...",
        )
        # Every advertised google tool has its own status line.
        for tool in server_module.CHAT_GOOGLE_TOOL_NAMES:
            self.assertNotEqual(
                server_module.chat_tool_status(tool), "Using the web..."
            )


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

    async def test_login_requires_configuration(self):
        request = self._request()
        with patch.dict(
            "os.environ", {"google_client_id": "", "google_client_secret": ""},
            clear=False,
        ):
            with self.assertRaises(server_module.HTTPException) as raised:
                await server_module.google_login(request)
        self.assertEqual(raised.exception.status_code, 400)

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
        self.assertEqual(params["prompt"], ["consent"])
        self.assertIn("gmail.readonly", params["scope"][0])
        # The state lands in the session for the callback to verify.
        state = request.session["google_oauth_state"]
        self.assertEqual(params["state"], [state])

    async def test_callback_rejects_state_mismatch(self):
        request = self._request(session={"google_oauth_state": "expected"})
        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with patch.dict("os.environ", env, clear=False):
            with self.assertRaises(server_module.HTTPException) as raised:
                await server_module.google_callback(request, code="c", state="other")
        self.assertEqual(raised.exception.status_code, 400)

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
    def _manager(self, google_rows=None):
        from agents.manager import AgentManager
        from agents.local_preview import LocalPreviewManager

        manager = object.__new__(AgentManager)
        manager._agent_locks = {}
        manager._active_runs = {}
        manager.local_previews = LocalPreviewManager()
        manager.db = _fake_sup(
            FakeChatTable(), FakeGoogleTable(rows=google_rows)
        )
        return manager

    def setUp(self):
        clear_login_context()
        self.addCleanup(clear_login_context)

    def _connected_rows(self):
        return [{"email": EMAIL, "refresh_token": "rt"}]

    def test_plugin_off_means_no_env(self):
        manager = self._manager(google_rows=self._connected_rows())
        env = manager._google_environment(
            EMAIL, {"plugins": ["web", "github"]}
        )
        self.assertEqual(env, {})

    def test_unconfigured_means_no_env(self):
        manager = self._manager(google_rows=self._connected_rows())
        with patch.dict(
            "os.environ",
            {"google_client_id": "", "google_client_secret": ""},
            clear=False,
        ):
            env = manager._google_environment(
                EMAIL, {"plugins": ["google"]}
            )
        self.assertEqual(env, {})

    def test_not_logged_in_means_no_env(self):
        manager = self._manager(google_rows=[])
        with patch.dict(
            "os.environ",
            {"google_client_id": "cid", "google_client_secret": "csecret"},
            clear=False,
        ):
            env = manager._google_environment(
                EMAIL, {"plugins": ["google"]}
            )
        self.assertEqual(env, {})

    def test_connected_plugin_builds_the_env(self):
        # No request context (a scheduled background run): the stored
        # per-account consent decides.
        manager = self._manager(google_rows=self._connected_rows())
        with patch.dict(
            "os.environ",
            {"google_client_id": "cid", "google_client_secret": "csecret"},
            clear=False,
        ):
            env = manager._google_environment(
                EMAIL, {"plugins": ["google", "web"]}
            )
        self.assertEqual(env, {
            "TAUT_GOOGLE_CLIENT_ID": "cid",
            "TAUT_GOOGLE_CLIENT_SECRET": "csecret",
            "TAUT_GOOGLE_REFRESH_TOKEN": "rt",
            "TAUT_GOOGLE_ACCOUNT_EMAIL": EMAIL,
        })

    def test_no_email_means_no_env(self):
        manager = self._manager(google_rows=self._connected_rows())
        env = manager._google_environment(None, {"plugins": ["google"]})
        self.assertEqual(env, {})

    def test_github_login_never_gets_the_env(self):
        # The loophole this guards: the email has a connected Google
        # account, but the request signed in with GitHub — the agent's
        # MCP subprocess must not receive the refresh token.
        manager = self._manager(google_rows=self._connected_rows())
        set_login_context(EMAIL, "github")
        with patch.dict(
            "os.environ",
            {"google_client_id": "cid", "google_client_secret": "csecret"},
            clear=False,
        ):
            env = manager._google_environment(
                EMAIL, {"plugins": ["google"]}
            )
        self.assertEqual(env, {})

    def test_github_app_login_never_gets_the_env(self):
        manager = self._manager(google_rows=self._connected_rows())
        set_login_context(EMAIL, "github_app")
        with patch.dict(
            "os.environ",
            {"google_client_id": "cid", "google_client_secret": "csecret"},
            clear=False,
        ):
            env = manager._google_environment(
                EMAIL, {"plugins": ["google"]}
            )
        self.assertEqual(env, {})

    def test_google_login_gets_the_env(self):
        manager = self._manager(google_rows=self._connected_rows())
        set_login_context(EMAIL, "google")
        with patch.dict(
            "os.environ",
            {"google_client_id": "cid", "google_client_secret": "csecret"},
            clear=False,
        ):
            env = manager._google_environment(
                EMAIL, {"plugins": ["google"]}
            )
        self.assertEqual(env["TAUT_GOOGLE_REFRESH_TOKEN"], "rt")

    def test_legacy_request_login_fails_closed(self):
        # A request whose session predates provider tracking: no
        # provider, no env (a re-login fixes it).
        manager = self._manager(google_rows=self._connected_rows())
        set_login_context(EMAIL, None)
        with patch.dict(
            "os.environ",
            {"google_client_id": "cid", "google_client_secret": "csecret"},
            clear=False,
        ):
            env = manager._google_environment(
                EMAIL, {"plugins": ["google"]}
            )
        self.assertEqual(env, {})

    def test_row_for_another_email_is_invisible(self):
        manager = self._manager(
            google_rows=[
                {"email": "someone-else@example.test", "refresh_token": "rt"}
            ]
        )
        set_login_context(EMAIL, "google")
        with patch.dict(
            "os.environ",
            {"google_client_id": "cid", "google_client_secret": "csecret"},
            clear=False,
        ):
            env = manager._google_environment(
                EMAIL, {"plugins": ["google"]}
            )
        self.assertEqual(env, {})


class GooglePluginCatalogTests(unittest.TestCase):
    def test_google_plugin_is_advertised(self):
        from app.github_app import plugin_catalog

        catalog = {plugin["id"]: plugin for plugin in plugin_catalog()}
        self.assertIn("google", catalog)
        plugin = catalog["google"]
        self.assertEqual(
            plugin["auth"]["authorize_path"], "/api/auth/google"
        )
        self.assertIn("gmail_search", plugin["tools"])
        self.assertIn("tasks_create", plugin["tools"])
        self.assertIn("calendar_create_event", plugin["tools"])


# --- Plugin enable gating + GitHub email selection ----------------------------


class PluginEnableGatingTests(unittest.IsolatedAsyncioTestCase):
    """Enabling the google plugin requires an actual Google login."""

    def setUp(self):
        server_module._GOOGLE_CLIENTS.clear()
        self.addCleanup(server_module._GOOGLE_CLIENTS.clear)

    async def _toggle(self, session, google_rows, enabled=True):
        from app.server import AgentPluginToggleRequest

        request = _fake_request(session)
        req = AgentPluginToggleRequest(enabled=enabled)
        google_table = FakeGoogleTable(rows=google_rows)
        get_plugins = AsyncMock(return_value={"plugins": []})
        save_plugins = AsyncMock(return_value={"plugins": ["google"]})
        env = {"google_client_id": "cid", "google_client_secret": "csecret"}
        with (
            patch.dict("os.environ", env, clear=False),
            patch.object(server_module, "sup", _fake_sup(
                FakeChatTable(), google_table
            )),
            patch.object(server_module.agent_manager, "get_plugins",
                         get_plugins),
            patch.object(server_module.agent_manager, "save_plugins",
                         save_plugins),
        ):
            return await server_module.toggle_agent_plugin(
                "agent-1", "google", req, request
            )

    async def test_github_login_cannot_enable_the_plugin(self):
        session = {"email": EMAIL, "provider": "github"}
        with self.assertRaises(server_module.HTTPException) as raised:
            await self._toggle(
                session, [{"email": EMAIL, "refresh_token": "rt"}]
            )
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("Connect Google first", str(raised.exception.detail))

    async def test_connected_google_login_enables_the_plugin(self):
        session = {"email": EMAIL, "provider": "google"}
        result = await self._toggle(
            session, [{"email": EMAIL, "refresh_token": "rt"}]
        )
        self.assertEqual(result, {"plugins": ["google"]})

    async def test_google_login_without_a_row_cannot_enable(self):
        # Logged in with Google, but no stored refresh token (the
        # taut_google_accounts table is missing or the upsert failed).
        session = {"email": EMAIL, "provider": "google"}
        with self.assertRaises(server_module.HTTPException) as raised:
            await self._toggle(session, [])
        self.assertEqual(raised.exception.status_code, 400)

    async def test_save_plugins_rejects_google_without_a_login(self):
        from app.server import AgentPluginsRequest

        request = _fake_request({"email": EMAIL, "provider": "github"})
        req = AgentPluginsRequest(plugins=["web", "google"])
        with (
            patch.dict(
                "os.environ",
                {"google_client_id": "cid", "google_client_secret": "csecret"},
                clear=False,
            ),
            patch.object(server_module, "sup", _fake_sup(
                FakeChatTable(),
                FakeGoogleTable(rows=[{"email": EMAIL, "refresh_token": "rt"}]),
            )),
            self.assertRaises(server_module.HTTPException) as raised,
        ):
            await server_module.save_agent_plugins("agent-1", req, request)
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
