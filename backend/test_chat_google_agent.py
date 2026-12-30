"""Tests for the Browser tab's Google apps lane.

The Gmail / Tasks / Calendar tools no longer run in the main chat or the
coding agent: they live ONLY in the Browser tab's Google apps lane
(/api/chat/{chat_id}/google_agent and /api/agents/{agent_id}/google_agent),
running the Gmail MCP server's own toolset through GoogleClient, gated on
a Google login. This file covers:

- The lane's executor: every Gmail MCP tool dispatches to the client,
  and failures come back as clean error payloads.
- The dropdown use cases: every tool the Gmail MCP server exposes is
  reachable through a use case, and every use case maps to a real tool.
- The manager lane: the tool loop saves history, emits the lane's SSE
  events, and enforces one run per chat.
- The routes: auth, the Login-with-Google gate, ownership, dispatch.
- The logout endpoint: session, browser sessions, and the Google
  connection all clear.
- The daemon's clear_session action: tabs closed, cookies wiped.
"""

import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents.chat_google_agent import (  # noqa: E402
    CHAT_GOOGLE_TOOLS,
    CHAT_GOOGLE_TOOL_NAMES,
    GOOGLE_USE_CASES,
    chat_google_agent_system_prompt,
    execute_chat_google_tool,
    google_tool_status,
    use_case_covers_tool,
)
from agents.manager import AgentManager, AgentWorkflowError  # noqa: E402
from browser_daemon.engine import BrowserEngine  # noqa: E402
from taut_mcp.server.tools.google import GoogleError  # noqa: E402

from app import server as server_module  # noqa: E402

EMAIL = "user@example.test"
CHAT_ID = "chat-1"
AGENT_ID = "agent-1"


# --- Shared fakes -----------------------------------------------------------


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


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


class FakeLLM:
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


class FakeGoogleClient:
    """Every Gmail MCP tool method as an AsyncMock."""

    def __init__(self):
        self.account_email = EMAIL
        self.gmail_search = AsyncMock(return_value={
            "query": "invoice", "count": 1,
            "messages": [{"id": "m-1", "subject": "Invoice 42"}],
        })
        self.gmail_read = AsyncMock(return_value={"id": "m-1", "body": "hi"})
        self.gmail_send = AsyncMock(return_value={"sent": True})
        self.gmail_reply = AsyncMock(return_value={"sent": True})
        self.tasks_list = AsyncMock(return_value={"count": 0, "tasks": []})
        self.tasks_create = AsyncMock(return_value={"created": True})
        self.tasks_complete = AsyncMock(return_value={"completed": True})
        self.calendar_list_events = AsyncMock(return_value={"events": []})
        self.calendar_create_event = AsyncMock(return_value={"created": True})


# --- The lane's executor ------------------------------------------------------


class ExecutorTests(unittest.IsolatedAsyncioTestCase):
    async def test_every_gmail_mcp_tool_dispatches(self):
        client = FakeGoogleClient()
        cases = {
            "gmail_search": (
                {"query": "invoice", "max_results": 5},
                client.gmail_search,
            ),
            "gmail_read": (
                {"message_id": "m-1", "max_chars": 900},
                client.gmail_read,
            ),
            "gmail_send": (
                {"to": "a@b.test", "subject": "s", "body": "b", "cc": "c@d.test"},
                client.gmail_send,
            ),
            "gmail_reply": (
                {"message_id": "m-1", "body": "reply"},
                client.gmail_reply,
            ),
            "tasks_list": ({"max_results": 7}, client.tasks_list),
            "tasks_create": (
                {"title": "t", "notes": "n", "due": "2026-12-31"},
                client.tasks_create,
            ),
            "tasks_complete": ({"task_id": "task-9"}, client.tasks_complete),
            "calendar_list_events": (
                {"max_results": 4, "days": 10},
                client.calendar_list_events,
            ),
            "calendar_create_event": (
                {"title": "t", "start": "2026-12-31", "end": "2027-01-01",
                 "description": "d", "location": "l"},
                client.calendar_create_event,
            ),
        }
        self.assertEqual(set(cases), CHAT_GOOGLE_TOOL_NAMES)
        for name, (arguments, mock) in cases.items():
            result = await execute_chat_google_tool(
                name, dict(arguments), client
            )
            mock.assert_awaited_once()
            self.assertNotIn("error", result, name)
        client.gmail_send.assert_awaited_once_with(
            "a@b.test", "s", "b", cc="c@d.test"
        )
        client.tasks_create.assert_awaited_once_with(
            "t", notes="n", due="2026-12-31"
        )
        client.calendar_create_event.assert_awaited_once_with(
            "t", "2026-12-31", end="2027-01-01", description="d",
            location="l",
        )

    async def test_every_tool_has_a_status_line(self):
        for name in CHAT_GOOGLE_TOOL_NAMES:
            status = google_tool_status(name)
            self.assertTrue(status)
            self.assertNotEqual(
                status, "Working on your Google account...", name
            )

    async def test_no_connection_is_a_clean_error(self):
        result = await execute_chat_google_tool(
            "gmail_send", {"to": "a@b.test", "subject": "s", "body": "b"}, None
        )
        self.assertIn("error", result)
        self.assertIn("not connected", result["error"])

    async def test_unknown_tool_is_a_clean_error(self):
        result = await execute_chat_google_tool("gmail_delete", {}, object())
        self.assertIn("error", result)
        self.assertIn("Unknown Google tool", result["error"])

    async def test_google_error_is_a_clean_error(self):
        client = FakeGoogleClient()
        client.gmail_send.side_effect = GoogleError("Google rejected the login")
        result = await execute_chat_google_tool(
            "gmail_send", {"to": "a@b.test", "subject": "s", "body": "b"}, client
        )
        self.assertEqual(result, {"error": "Google rejected the login"})

    async def test_missing_argument_is_a_clean_error(self):
        client = FakeGoogleClient()
        result = await execute_chat_google_tool("gmail_send", {}, client)
        self.assertIn("error", result)
        self.assertIn("Missing required argument", result["error"])


class UseCaseTests(unittest.TestCase):
    def test_every_gmail_mcp_tool_is_reachable_from_the_dropdown(self):
        for name in CHAT_GOOGLE_TOOL_NAMES:
            self.assertTrue(use_case_covers_tool(name), name)

    def test_every_use_case_maps_to_a_real_tool_and_template(self):
        values = [entry["value"] for entry in GOOGLE_USE_CASES]
        self.assertEqual(len(values), len(set(values)))
        for entry in GOOGLE_USE_CASES[1:]:
            self.assertIn(entry["value"], CHAT_GOOGLE_TOOL_NAMES)
            self.assertTrue(entry["template"].strip(), entry["value"])

    def test_tool_schemas_are_valid_openai_tools(self):
        names = {tool["function"]["name"] for tool in CHAT_GOOGLE_TOOLS}
        self.assertEqual(names, CHAT_GOOGLE_TOOL_NAMES)
        for tool in CHAT_GOOGLE_TOOLS:
            self.assertEqual(tool["type"], "function")
            self.assertIn("description", tool["function"])

    def test_system_prompt_sends_mail_through_the_tools_not_the_browser(self):
        prompt = chat_google_agent_system_prompt("medium")
        self.assertIn("gmail_send", prompt)
        self.assertIn("never open Gmail in a browser", prompt)
        self.assertIn("NEVER INVENT IDS", prompt)
        self.assertIn("medium", prompt)


# --- The manager lane -------------------------------------------------------


class RunChatGoogleAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_loop_saves_history_and_emits_events(self):
        saved = []
        events = []
        llm = FakeLLM([
            FakeStream([_tool_call_chunk(
                "call-1", "gmail_search", json.dumps({"query": "invoice"}),
            )]),
            FakeStream([_content_chunk("Found the invoice.")]),
        ])
        manager = AgentManager(None, llm)
        client = FakeGoogleClient()
        with patch(
            "agents.chat_google_agent.GoogleError", GoogleError
        ):
            result = await manager.run_chat_google_agent(
                CHAT_ID,
                EMAIL,
                "find the invoice email",
                "medium",
                google_client=client,
                on_event=events.append,
                load_history=lambda: [
                    {"role": "user", "content": "earlier question"},
                    {"role": "assistant", "content": "earlier answer"},
                ],
                save_history=saved.append,
            )
        self.assertEqual(result, {"content": "Found the invoice."})
        client.gmail_search.assert_awaited_once_with(
            "invoice", max_results=10
        )
        # History: saved with the user prompt first, then the reply.
        self.assertEqual(len(saved), 2)
        self.assertEqual(
            saved[0][-1],
            {"role": "user", "content": "find the invoice email"},
        )
        self.assertEqual(
            saved[1][-1],
            {"role": "assistant", "content": "Found the invoice."},
        )
        # The LLM saw the loaded history and the lane's system prompt.
        first_request = llm.requests[0]
        roles = [
            (message["role"], message.get("content"))
            for message in first_request["messages"]
        ]
        self.assertEqual(roles[0][0], "system")
        self.assertIn("Google apps agent", roles[0][1])
        self.assertIn(("user", "earlier question"), roles)
        self.assertIn(("user", "find the invoice email"), roles)
        # Only the Google tools are offered.
        offered = {
            tool["function"]["name"]
            for tool in first_request["tools"]
        }
        self.assertEqual(offered, CHAT_GOOGLE_TOOL_NAMES)
        # The tool result went back to the model on the next round.
        second_request = llm.requests[1]
        tool_messages = [
            message for message in second_request["messages"]
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0]["tool_call_id"], "call-1")
        self.assertIn("Invoice 42", tool_messages[0]["content"])
        # Events: started, status, activity, delta, final message.
        types = [event["type"] for event in events]
        self.assertIn("google_agent_started", types)
        self.assertIn("google_agent_delta", types)
        self.assertIn("google_agent_message", types)
        activity = next(
            event for event in reversed(events)
            if event["type"] == "tool_activity"
        )
        self.assertEqual(activity["name"], "gmail_search")
        self.assertEqual(activity["status"], "completed")

    async def test_no_tools_just_answers(self):
        saved = []
        llm = FakeLLM([FakeStream([_content_chunk("All done.")])])
        manager = AgentManager(None, llm)
        result = await manager.run_chat_google_agent(
            CHAT_ID, EMAIL, "hi", "low",
            google_client=FakeGoogleClient(),
            save_history=saved.append,
        )
        self.assertEqual(result, {"content": "All done."})
        self.assertEqual(len(llm.requests), 1)
        self.assertEqual(len(saved), 2)

    async def test_empty_response_raises(self):
        llm = FakeLLM([FakeStream([])])
        manager = AgentManager(None, llm)
        with self.assertRaises(AgentWorkflowError):
            await manager.run_chat_google_agent(
                CHAT_ID, EMAIL, "hi", "low",
                google_client=FakeGoogleClient(),
            )

    async def test_history_load_failure_is_survivable(self):
        llm = FakeLLM([FakeStream([_content_chunk("Answer.")])])
        manager = AgentManager(None, llm)

        def broken_load():
            raise RuntimeError("supabase hiccup")

        result = await manager.run_chat_google_agent(
            CHAT_ID, EMAIL, "hi", "low",
            google_client=FakeGoogleClient(),
            load_history=broken_load,
        )
        self.assertEqual(result, {"content": "Answer."})

    async def test_second_run_for_same_chat_is_rejected_while_running(self):
        release = asyncio.Event()

        class BlockingStream:
            """Never yields until the test releases it: the first run
            stays inside its LLM stream while the second checks."""

            def __init__(self, after):
                self._after = after

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self._after:
                    chunks, self._after = self._after, []
                    return chunks.pop(0)
                await release.wait()
                raise StopAsyncIteration

        llm = FakeLLM([
            BlockingStream([_content_chunk("first answer.")]),
            BlockingStream([]),
        ])
        manager = AgentManager(None, llm)

        async def _run_first():
            await manager.run_chat_google_agent(
                CHAT_ID, EMAIL, "one", "low",
                google_client=FakeGoogleClient(),
            )

        task = asyncio.ensure_future(_run_first())
        await asyncio.sleep(0)
        try:
            with self.assertRaises(AgentWorkflowError):
                await manager.run_chat_google_agent(
                    CHAT_ID, EMAIL, "two", "low",
                    google_client=FakeGoogleClient(),
                )
        finally:
            release.set()
            await task


class RunAgentGoogleAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_saves_conversation_with_the_agent_state(self):
        events = []
        llm = FakeLLM([FakeStream([_content_chunk("Email sent.")])])
        manager = AgentManager(None, llm)
        responses = {"messages": [], "events": []}
        saved_states = []

        def _save_state_side_effect(*_args, **_kwargs):
            saved_states.append(1)

        def _noop_lock(_agent_id):
            class _Lock:
                async def __aenter__(self):
                    return None

                async def __aexit__(self, *_exc):
                    return False
            return _Lock()

        with (
            patch.object(manager, "_agent_lock", _noop_lock),
            patch.object(manager, "_get_project",
                        MagicMock(return_value=object())),
            patch.object(manager, "_load_todos", MagicMock(return_value=[])),
            patch.object(manager, "_load_responses", MagicMock(
                return_value=responses
            )),
            patch.object(
                manager, "_save_state",
                MagicMock(side_effect=_save_state_side_effect),
            ),
        ):
            result = await manager.run_agent_google_agent(
                AGENT_ID, EMAIL, "send the email", "low",
                FakeGoogleClient(),
                on_event=events.append,
            )
        self.assertEqual(result, {"content": "Email sent."})
        # The user message is saved with the agent state immediately,
        # and the state is saved again with the assistant reply.
        self.assertGreaterEqual(len(saved_states), 2)
        messages = responses["google_agent"]["messages"]
        self.assertEqual(messages[0], {
            "role": "user", "content": "send the email",
        })
        self.assertEqual(messages[1], {
            "role": "assistant", "content": "Email sent.",
        })
        types = [event["type"] for event in events]
        self.assertIn("google_agent_message", types)

    async def test_rejects_while_the_agent_runs(self):
        llm = FakeLLM([])
        manager = AgentManager(None, llm)
        manager._active_runs[AGENT_ID] = SimpleNamespace(done=lambda: False)
        with self.assertRaises(AgentWorkflowError):
            await manager.run_agent_google_agent(
                AGENT_ID, EMAIL, "hi", "low", FakeGoogleClient(),
            )


# --- The routes ------------------------------------------------------------


class _FakeChatTable:
    def __init__(self, rows=None):
        self.rows = rows or []

    def select(self, *_columns):
        return self

    def eq(self, *_args):
        return self

    def limit(self, _count):
        return self

    def execute(self):
        return SimpleNamespace(data=self.rows)


class _FakeGoogleTable:
    def __init__(self, rows=None):
        self.rows = rows or []
        self._filters: dict = {}
        self.deletes = 0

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

    def delete(self):
        self.deletes += 1
        return self

    def upsert(self, *_args, **_kwargs):
        return self


def _fake_sup(chat_table, google_table):
    def table(name):
        return chat_table if name == "taut_chats" else google_table
    return SimpleNamespace(table=table)


def _chat_row():
    return [{
        "chat_id": CHAT_ID,
        "chat_name": "Chat",
        "role": "user",
        "content": json.dumps([]),
    }]


GOOGLE_ENV = {
    "google_client_id": "cid",
    "google_client_secret": "csecret",
}


class ChatGoogleRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_requires_authentication(self):
        from app.server import BrowserAgentRequest

        req = BrowserAgentRequest(user_prompt="hello", effort="low")
        with self.assertRaises(server_module.HTTPException) as raised:
            await server_module.run_chat_google_agent(CHAT_ID, req, _fake_request())
        self.assertEqual(raised.exception.status_code, 401)

    async def test_github_login_is_asked_to_log_in_with_google(self):
        # The loophole this guards: a GitHub session (even one whose
        # email HAS a stored Google connection) must not reach the
        # Gmail / Tasks / Calendar lane.
        from app.server import BrowserAgentRequest

        request = _fake_request({"email": EMAIL, "provider": "github"})
        req = BrowserAgentRequest(user_prompt="hello", effort="low")
        with (
            patch.dict("os.environ", GOOGLE_ENV, clear=False),
            patch.object(server_module, "sup", _fake_sup(
                _FakeChatTable(rows=_chat_row()),
                _FakeGoogleTable(rows=[{"email": EMAIL, "refresh_token": "rt"}]),
            )),
        ):
            with self.assertRaises(server_module.HTTPException) as raised:
                await server_module.run_chat_google_agent(CHAT_ID, req, request)
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("Login with Google", str(raised.exception.detail))

    async def test_google_login_without_a_row_is_asked_to_log_in(self):
        from app.server import BrowserAgentRequest

        request = _fake_request({"email": EMAIL, "provider": "google"})
        req = BrowserAgentRequest(user_prompt="hello", effort="low")
        with (
            patch.dict("os.environ", GOOGLE_ENV, clear=False),
            patch.object(server_module, "sup", _fake_sup(
                _FakeChatTable(rows=_chat_row()),
                _FakeGoogleTable(rows=[]),
            )),
        ):
            with self.assertRaises(server_module.HTTPException) as raised:
                await server_module.run_chat_google_agent(CHAT_ID, req, request)
        self.assertEqual(raised.exception.status_code, 400)

    async def test_unknown_chat_is_404(self):
        from app.server import BrowserAgentRequest

        request = _fake_request({"email": EMAIL, "provider": "google"})
        req = BrowserAgentRequest(user_prompt="hello", effort="low")
        with (
            patch.dict("os.environ", GOOGLE_ENV, clear=False),
            patch.object(server_module, "sup", _fake_sup(
                _FakeChatTable(rows=[]), _FakeGoogleTable(rows=[]),
            )),
        ):
            with self.assertRaises(server_module.HTTPException) as raised:
                await server_module.run_chat_google_agent(CHAT_ID, req, request)
        self.assertEqual(raised.exception.status_code, 404)

    async def test_connected_google_login_dispatches_to_the_lane(self):
        from app.server import BrowserAgentRequest

        request = _fake_request({"email": EMAIL, "provider": "google"})
        req = BrowserAgentRequest(user_prompt="hello", effort="low")
        run_mock = AsyncMock(return_value={"content": "done"})
        manager = SimpleNamespace(run_chat_google_agent=run_mock)
        server_module._GOOGLE_CLIENTS.clear()
        try:
            with (
                patch.dict("os.environ", GOOGLE_ENV, clear=False),
                patch.object(server_module, "sup", _fake_sup(
                    _FakeChatTable(rows=_chat_row()),
                    _FakeGoogleTable(
                        rows=[{"email": EMAIL, "refresh_token": "rt"}]
                    ),
                )),
                patch.object(
                    server_module, "_user_llm_lane",
                    return_value=(None, manager),
                ),
            ):
                response = await server_module.run_chat_google_agent(
                    CHAT_ID, req, request
                )
                # Consume the SSE body so the lane actually runs; a
                # mocked lane emits no events, only its completion.
                body = "".join(
                    [part async for part in response.body_iterator]
                )
            self.assertEqual(body, "")
            run_mock.assert_awaited_once()
            call = run_mock.await_args
            # The lane receives the resolved Google connection.
            self.assertIsNotNone(call.args[4])
            self.assertEqual(call.args[0], CHAT_ID)
            self.assertEqual(call.args[1], EMAIL)
            self.assertEqual(call.args[2], "hello")
        finally:
            server_module._GOOGLE_CLIENTS.clear()


class AgentGoogleRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_requires_authentication(self):
        from app.server import BrowserAgentRequest

        req = BrowserAgentRequest(user_prompt="hello", effort="low")
        with self.assertRaises(server_module.HTTPException) as raised:
            await server_module.run_agent_google_agent(AGENT_ID, req, _fake_request())
        self.assertEqual(raised.exception.status_code, 401)

    async def test_empty_prompt_is_rejected(self):
        from app.server import BrowserAgentRequest

        request = _fake_request({"email": EMAIL, "provider": "google"})
        req = BrowserAgentRequest(user_prompt="   ", effort="low")
        with self.assertRaises(server_module.HTTPException) as raised:
            await server_module.run_agent_google_agent(AGENT_ID, req, request)
        self.assertEqual(raised.exception.status_code, 400)

    async def test_without_a_google_login_it_is_asked_for(self):
        from app.server import BrowserAgentRequest

        request = _fake_request({"email": EMAIL, "provider": "github"})
        req = BrowserAgentRequest(user_prompt="hello", effort="low")
        with patch.dict("os.environ", GOOGLE_ENV, clear=False):
            with self.assertRaises(server_module.HTTPException) as raised:
                await server_module.run_agent_google_agent(AGENT_ID, req, request)
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("Login with Google", str(raised.exception.detail))

    async def test_connected_login_dispatches(self):
        from app.server import BrowserAgentRequest

        request = _fake_request({"email": EMAIL, "provider": "google"})
        req = BrowserAgentRequest(user_prompt="hello", effort="low")
        run_mock = AsyncMock(return_value={"content": "done"})
        manager = SimpleNamespace(run_agent_google_agent=run_mock)
        server_module._GOOGLE_CLIENTS.clear()
        try:
            with (
                patch.dict("os.environ", GOOGLE_ENV, clear=False),
                patch.object(server_module, "sup", _fake_sup(
                    _FakeChatTable(rows=_chat_row()),
                    _FakeGoogleTable(
                        rows=[{"email": EMAIL, "refresh_token": "rt"}]
                    ),
                )),
                patch.object(
                    server_module, "_user_llm_lane",
                    return_value=(None, manager),
                ),
            ):
                response = await server_module.run_agent_google_agent(
                    AGENT_ID, req, request
                )
                # Consume the SSE body so the lane actually runs.
                body = "".join(
                    [part async for part in response.body_iterator]
                )
            run_mock.assert_awaited_once()
            call = run_mock.await_args
            self.assertIsNotNone(call.args[4])
            self.assertEqual(call.args[0], AGENT_ID)
            self.assertEqual(call.args[2], "hello")
        finally:
            server_module._GOOGLE_CLIENTS.clear()


# --- The logout endpoint -----------------------------------------------------


class _FakeDaemon:
    def __init__(self):
        self.is_running = False
        self.calls = []
        self.removed_profiles = 0

    async def call(self, action, **arguments):
        self.calls.append((action, arguments))
        return {"cleared": True}


class LogoutRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_logout_clears_session_browser_and_google(self):
        from app.server import _clear_browser_sessions

        request = _fake_request({"email": EMAIL, "provider": "google"})
        google_table = _FakeGoogleTable(
            rows=[{"email": EMAIL, "refresh_token": "rt"}]
        )
        fake_daemon = _FakeDaemon()
        fake_daemon.is_running = True
        stale_client = FakeGoogleClient()
        server_module._GOOGLE_CLIENTS[EMAIL] = stale_client
        try:
            with (
                patch.object(server_module, "sup", _fake_sup(
                    _FakeChatTable(), google_table
                )),
                patch("agents.browser_service.browser_service", fake_daemon),
            ):
                result = await server_module.logout(request)
        finally:
            server_module._GOOGLE_CLIENTS.clear()
        self.assertEqual(result["logged_out"], True)
        self.assertEqual(result["browser"], "cleared")
        self.assertEqual(result["google"], "disconnected")
        # The session is gone, the daemon cleared its cookies, and the
        # stored Google connection was deleted.
        self.assertEqual(request.session, {})
        self.assertEqual(fake_daemon.calls, [("clear_session", {})])
        self.assertEqual(google_table.deletes, 1)
        self.assertNotIn(EMAIL, server_module._GOOGLE_CLIENTS)

    async def test_logout_survives_a_stopped_daemon(self):
        # The daemon is down: nothing holds the profile directory, so
        # the logout removes it from disk instead of calling it.
        import tempfile

        from app.server import _clear_browser_sessions

        with tempfile.TemporaryDirectory() as profile:
            with patch.dict(
                "os.environ",
                {"TAUT_BROWSER_PROFILE_DIR": profile},
                clear=False,
            ):
                result = await _clear_browser_sessions()
        self.assertEqual(result, {"browser": "profile-removed"})

    async def test_logout_without_a_session_still_succeeds(self):
        request = _fake_request({})
        result = await server_module.logout(request)
        self.assertEqual(result["logged_out"], True)
        self.assertEqual(result["browser"], "skipped")


# --- The daemon's clear_session ------------------------------------------------


class EngineClearSessionTests(unittest.IsolatedAsyncioTestCase):
    class _FakeCDP:
        def __init__(self):
            self.handlers = {}

        def on(self, event, handler):
            self.handlers[event] = handler

        async def send(self, method, params=None):
            return None

        async def detach(self):
            return None

    def _engine(self, tabs=("tab-1", "tab-2")):
        engine = BrowserEngine("/tmp/nonexistent-profile-test")
        engine._context = SimpleNamespace(
            clear_cookies=AsyncMock(),
            clear_permissions=AsyncMock(),
            new_cdp_session=AsyncMock(
                return_value=EngineClearSessionTests._FakeCDP()
            ),
        )
        for tab_id in tabs:
            page = SimpleNamespace(
                close=AsyncMock(),
                url="https://example.test/",
                title=AsyncMock(return_value="Example"),
            )
            from browser_daemon.engine import _Tab

            engine._tabs[tab_id] = _Tab(tab_id, page, "browse")
            engine._order.append(tab_id)
        engine._active = tabs[0] if tabs else None
        return engine

    async def test_clear_session_closes_tabs_and_wipes_cookies(self):
        engine = self._engine()
        pages = {
            tab_id: engine._tabs[tab_id].page
            for tab_id in ("tab-1", "tab-2")
        }
        queue = engine.subscribe()
        result = await engine.clear_session()
        self.assertTrue(result["cleared"])
        self.assertEqual(result["closed_tabs"], 2)
        for page in pages.values():
            page.close.assert_awaited_once()
        engine._context.clear_cookies.assert_awaited_once()
        engine._context.clear_permissions.assert_awaited_once()
        self.assertEqual(engine._tabs, {})
        self.assertEqual(engine._order, [])
        self.assertIsNone(engine._active)
        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        types = [event["type"] for event in events]
        self.assertIn("session_cleared", types)

    async def test_clear_session_without_a_running_context(self):
        engine = BrowserEngine("/tmp/nonexistent-profile-test")
        result = await engine.clear_session()
        self.assertEqual(result, {"cleared": False, "running": False})


if __name__ == "__main__":
    unittest.main()
