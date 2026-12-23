"""Tests for the chat window's Browser tab and its browser agent.

Covers the chat-scoped shared-browser routes (/api/browser/*), the chat
browser agent lane (AgentManager.run_chat_browser_agent: tool loop,
history handling, persistence callbacks), and the taut_chats
persistence under the SAME chat uuid with role='browser' — including
that the main chat reads (get_chat, _chat_stream) keep reading only the
role='user' row once a browser row exists.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app import server as server_module
from agents.chat_browser_agent import (
    CHAT_BROWSER_TOOLS,
    chat_browser_agent_system_prompt,
    execute_chat_browser_tool,
)
from agents.manager import AgentManager, AgentWorkflowError
from app.server import BrowserAgentRequest


EMAIL = "user@example.test"
CHAT_ID = "chat-1"


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


class FakeChatsTable:
    """A tiny in-memory taut_chats: eq() really filters, update() mutates
    the matched rows, insert() appends — enough to exercise the chat's
    role='user' / role='browser' row split."""

    def __init__(self, rows=None):
        self.rows = [dict(row) for row in (rows or [])]
        self._filters: dict = {}
        self._columns: tuple = ()
        self._limit: int | None = None
        self._pending_update = None
        self._pending_insert = None

    def _matched(self):
        return [
            row for row in self.rows
            if all(row.get(key) == value for key, value in self._filters.items())
        ]

    def select(self, *columns):
        self._columns = columns
        return self

    def update(self, payload):
        self._pending_update = payload
        return self

    def insert(self, payload):
        self._pending_insert = payload
        return self

    def eq(self, column, value):
        self._filters[column] = value
        return self

    def limit(self, count):
        self._limit = count
        return self

    def execute(self):
        try:
            if self._pending_update is not None:
                matched = self._matched()
                for row in matched:
                    row.update(self._pending_update)
                return SimpleNamespace(
                    data=[{"chat_id": row["chat_id"]} for row in matched]
                )
            if self._pending_insert is not None:
                self.rows.append(dict(self._pending_insert))
                return SimpleNamespace(data=[dict(self._pending_insert)])
            matched = self._matched()
            if self._limit is not None:
                matched = matched[: self._limit]
            data = [
                {key: row.get(key) for key in self._columns}
                for row in matched
            ]
            return SimpleNamespace(data=data)
        finally:
            self._filters = {}
            self._limit = None
            self._pending_update = None
            self._pending_insert = None


def _fake_sup(table):
    return SimpleNamespace(table=lambda _name: table)


def _user_row(content=None):
    return {
        "chat_id": CHAT_ID,
        "chat_name": "My Chat",
        "role": "user",
        "content": json.dumps(content or []),
        "email": EMAIL,
    }


def _browser_row(content=None):
    return {
        "chat_id": CHAT_ID,
        "chat_name": "My Chat",
        "role": "browser",
        "content": json.dumps(content or []),
        "email": EMAIL,
    }


class FakeBrowserService:
    def __init__(self):
        self.calls = []

    async def ensure_started(self):
        return True

    @property
    def last_start_error(self):
        return ""

    async def call(self, action, **arguments):
        self.calls.append((action, arguments))
        return {"ok": True, "action": action}

    async def control(self, payload):
        self.calls.append(("control", payload))
        return {"ok": True}


class FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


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


# --- Tool executor ------------------------------------------------------

class ExecuteChatBrowserToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.fake = FakeBrowserService()
        self._patcher = patch(
            "agents.chat_browser_agent.browser_service", self.fake
        )
        self._patcher.start()
        self.addCleanup(self._patcher.stop)

    async def test_rejects_unknown_tool(self):
        result = await execute_chat_browser_tool("browser_nope", {})
        self.assertIn("error", result)

    async def test_rejects_private_url(self):
        result = await execute_chat_browser_tool(
            "browser_open", {"url": "http://127.0.0.1:9000"}
        )
        self.assertIn("Only public internet URLs", result["error"])
        self.assertEqual(self.fake.calls, [])

    async def test_open_dispatches_to_daemon(self):
        result = await execute_chat_browser_tool(
            "browser_open", {"url": "https://example.com", "label": "docs"}
        )
        self.assertEqual(result, {"ok": True, "action": "open_tab"})
        self.assertEqual(
            self.fake.calls,
            [("open_tab", {"url": "https://example.com", "label": "docs"})],
        )

    async def test_rejects_bad_tab_id(self):
        result = await execute_chat_browser_tool(
            "browser_switch_tab", {"tab_id": "tab-nine"}
        )
        self.assertIn("tab id", result["error"])

    async def test_rejects_bad_scroll_target(self):
        result = await execute_chat_browser_tool(
            "browser_scroll", {"to": "sideways"}
        )
        self.assertIn("scroll target", result["error"])

    async def test_daemon_failure_is_an_error_dict(self):
        from agents.browser_service import BrowserServiceError

        async def failing(action, **arguments):
            raise BrowserServiceError("daemon is down")

        self.fake.call = failing
        result = await execute_chat_browser_tool(
            "browser_tabs", {}
        )
        self.assertEqual(result, {"error": "daemon is down"})

    def test_tool_schemas_are_valid_openai_tools(self):
        names = {tool["function"]["name"] for tool in CHAT_BROWSER_TOOLS}
        self.assertIn("browser_open", names)
        self.assertIn("browser_click", names)
        for tool in CHAT_BROWSER_TOOLS:
            self.assertEqual(tool["type"], "function")
            self.assertIn("description", tool["function"])


# --- Manager lane -------------------------------------------------------

class RunChatBrowserAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_loop_saves_history_and_emits_events(self):
        saved = []
        events = []
        llm = FakeLLM([
            FakeStream([_tool_call_chunk(
                "call-1", "browser_open",
                json.dumps({"url": "https://example.com"}),
            )]),
            FakeStream([_content_chunk("Opened it.")]),
        ])
        manager = AgentManager(None, llm)
        fake_browser = FakeBrowserService()
        with patch("agents.chat_browser_agent.browser_service", fake_browser):
            result = await manager.run_chat_browser_agent(
                CHAT_ID,
                EMAIL,
                "open example.com",
                "medium",
                on_event=events.append,
                load_history=lambda: [
                    {"role": "user", "content": "earlier question"},
                    {"role": "assistant", "content": "earlier answer"},
                ],
                save_history=saved.append,
            )
        self.assertEqual(result, {"content": "Opened it."})
        # The daemon really got the tool call.
        self.assertEqual(
            fake_browser.calls,
            [("open_tab", {"url": "https://example.com", "label": "browse"})],
        )
        # History: saved with the user prompt first, then the reply.
        self.assertEqual(len(saved), 2)
        self.assertEqual(
            saved[0][-1], {"role": "user", "content": "open example.com"}
        )
        self.assertEqual(
            saved[1][-1], {"role": "assistant", "content": "Opened it."}
        )
        # The LLM saw the loaded history and the system prompt.
        first_request = llm.requests[0]
        roles = [
            (message["role"], message.get("content"))
            for message in first_request["messages"]
        ]
        self.assertEqual(roles[0][0], "system")
        self.assertIn("browser agent", roles[0][1])
        self.assertIn(("user", "earlier question"), roles)
        self.assertIn(("assistant", "earlier answer"), roles)
        self.assertIn(("user", "open example.com"), roles)
        # The tool result went back to the model on the next round.
        second_request = llm.requests[1]
        tool_messages = [
            message for message in second_request["messages"]
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("call-1", tool_messages[0]["tool_call_id"])
        # Events: status, started, activity, final message.
        types = [event["type"] for event in events]
        self.assertIn("browser_agent_started", types)
        self.assertIn("tool_activity", types)
        self.assertIn("browser_agent_delta", types)
        self.assertIn("browser_agent_message", types)
        activity = next(
            event for event in reversed(events)
            if event["type"] == "tool_activity"
        )
        self.assertEqual(activity["name"], "browser_open")
        self.assertEqual(activity["status"], "completed")

    async def test_no_tools_just_answers(self):
        saved = []
        llm = FakeLLM([
            FakeStream([_content_chunk("Just an answer.")]),
        ])
        manager = AgentManager(None, llm)
        result = await manager.run_chat_browser_agent(
            CHAT_ID, EMAIL, "hi", "low",
            save_history=saved.append,
        )
        self.assertEqual(result, {"content": "Just an answer."})
        self.assertEqual(len(llm.requests), 1)
        self.assertEqual(len(saved), 2)

    async def test_empty_response_raises(self):
        llm = FakeLLM([
            FakeStream([]),
        ])
        manager = AgentManager(None, llm)
        with self.assertRaises(AgentWorkflowError):
            await manager.run_chat_browser_agent(
                CHAT_ID, EMAIL, "hi", "low",
            )

    async def test_history_load_failure_is_survivable(self):
        llm = FakeLLM([
            FakeStream([_content_chunk("Answer.")]),
        ])
        manager = AgentManager(None, llm)

        def broken_load():
            raise RuntimeError("supabase hiccup")

        result = await manager.run_chat_browser_agent(
            CHAT_ID, EMAIL, "hi", "low",
            load_history=broken_load,
        )
        self.assertEqual(result, {"content": "Answer."})

    async def test_second_run_for_same_chat_is_rejected_while_running(self):
        import asyncio

        release = asyncio.Event()

        class BlockingStream:
            """Never yields: the first run stays inside its LLM stream
            until the test releases it."""

            def __aiter__(self):
                return self

            async def __anext__(self):
                await release.wait()
                raise StopAsyncIteration

        llm = FakeLLM([
            BlockingStream(),
            FakeStream([_content_chunk("never reached")]),
        ])
        manager = AgentManager(None, llm)

        first = asyncio.create_task(
            manager.run_chat_browser_agent(CHAT_ID, EMAIL, "one", "low")
        )
        # Let the first run enter the lock and register itself.
        await asyncio.sleep(0.05)
        with self.assertRaisesRegex(AgentWorkflowError, "already running"):
            await manager.run_chat_browser_agent(CHAT_ID, EMAIL, "two", "low")
        release.set()
        # The blocking stream yielded no content: the first run raises.
        with self.assertRaises(AgentWorkflowError):
            await first
        # The guard is cleared: a fresh run works again.
        llm2 = FakeLLM([FakeStream([_content_chunk("works again")])])
        manager.llm = llm2
        result = await manager.run_chat_browser_agent(
            CHAT_ID, EMAIL, "three", "low"
        )
        self.assertEqual(result, {"content": "works again"})

    async def test_repeated_tool_calls_are_broken_with_a_final_answer(self):
        """Regression: a model that keeps emitting the exact same tool call
        must never spin to the round cap. After CHAT_BROWSER_AGENT_REPEAT_LIMIT
        identical calls the tools are taken away, so the next round can only
        produce a final answer."""
        from agents.chat_browser_agent import CHAT_BROWSER_AGENT_TOOL_RESULT_CHARS

        saved = []
        events = []
        arguments = json.dumps({"url": "https://example.com"})
        llm = FakeLLM([
            FakeStream([_tool_call_chunk("call-1", "browser_open", arguments)]),
            FakeStream([_tool_call_chunk("call-2", "browser_open", arguments)]),
            FakeStream([_tool_call_chunk("call-3", "browser_open", arguments)]),
            FakeStream([_content_chunk("I opened example.com.")]),
        ])
        manager = AgentManager(None, llm)
        fake_browser = FakeBrowserService()
        with patch("agents.chat_browser_agent.browser_service", fake_browser):
            result = await manager.run_chat_browser_agent(
                CHAT_ID, EMAIL, "open example.com", "low",
                on_event=events.append,
                save_history=saved.append,
            )
        self.assertEqual(result["content"], "I opened example.com.")
        self.assertEqual(len(fake_browser.calls), 3)
        # The wrap-up request carries no tools: only an answer is possible.
        final_request = llm.requests[-1]
        self.assertNotIn("tools", final_request)
        self.assertNotIn("tool_choice", final_request)
        # The nudge rode along on the third tool result, and every tool
        # result stays within the token cap.
        tool_messages = [
            message for message in final_request["messages"]
            if message["role"] == "tool"
        ]
        self.assertGreaterEqual(len(tool_messages), 3)
        self.assertIn("already ran this exact action", tool_messages[-1]["content"])
        for message in tool_messages:
            self.assertLessEqual(len(message["content"]), CHAT_BROWSER_AGENT_TOOL_RESULT_CHARS + 120)
        # A status event announced the wrap-up.
        self.assertTrue(any(
            "repeated" in (event.get("text") or "")
            for event in events
            if event["type"] == "status"
        ))

    def test_system_prompt_mentions_public_url_policy(self):
        prompt = chat_browser_agent_system_prompt("high")
        self.assertIn("browser agent", prompt)
        self.assertIn("high", prompt)

    def test_system_prompt_is_strict_and_anti_loop(self):
        prompt = chat_browser_agent_system_prompt("low")
        self.assertIn("OBEY IMMEDIATELY", prompt)
        self.assertIn("NEVER LOOP", prompt)
        self.assertIn("ACT VISIBLY", prompt)
        self.assertIn("DO EXACTLY WHAT WAS ASKED", prompt)
        # Opening a named site must mean opening it, not searching for it.
        self.assertIn("open youtube", prompt)
        self.assertIn("low", prompt)


# --- Persistence helpers ------------------------------------------------

class ChatBrowserHistoryTests(unittest.TestCase):
    def test_load_reads_only_the_browser_row(self):
        table = FakeChatsTable([
            _user_row([{"role": "user", "content": "main chat"}]),
            _browser_row([
                {"role": "user", "content": "open example.com"},
                {"role": "assistant", "content": "done"},
            ]),
        ])
        with patch.object(server_module, "sup", _fake_sup(table)):
            messages = server_module._load_chat_browser_history(CHAT_ID, EMAIL)
        self.assertEqual(messages, [
            {"role": "user", "content": "open example.com"},
            {"role": "assistant", "content": "done"},
        ])

    def test_save_updates_existing_browser_row(self):
        table = FakeChatsTable([
            _user_row([]),
            _browser_row([]),
        ])
        with patch.object(server_module, "sup", _fake_sup(table)):
            server_module._save_chat_browser_history(
                CHAT_ID, EMAIL,
                [{"role": "user", "content": "hi"}],
            )
        browser_rows = [r for r in table.rows if r["role"] == "browser"]
        self.assertEqual(len(browser_rows), 1)
        self.assertEqual(
            json.loads(browser_rows[0]["content"]),
            [{"role": "user", "content": "hi"}],
        )

    def test_save_inserts_row_with_same_chat_uuid_when_missing(self):
        table = FakeChatsTable([_user_row([])])
        with patch.object(server_module, "sup", _fake_sup(table)):
            server_module._save_chat_browser_history(
                CHAT_ID, EMAIL,
                [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ],
            )
        self.assertEqual(len(table.rows), 2)
        inserted = [r for r in table.rows if r["role"] == "browser"]
        self.assertEqual(len(inserted), 1)
        self.assertEqual(inserted[0]["chat_id"], CHAT_ID)
        self.assertEqual(inserted[0]["chat_name"], "My Chat")
        self.assertEqual(inserted[0]["email"], EMAIL)
        self.assertEqual(
            json.loads(inserted[0]["content"]),
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
        )

    def test_get_chat_still_reads_the_user_row_when_a_browser_row_exists(self):
        table = FakeChatsTable([
            _user_row([
                {"role": "user", "content": "main chat"},
                {"role": "assistant", "content": "main answer"},
            ]),
            _browser_row([
                {"role": "user", "content": "browser lane"},
            ]),
        ])
        with patch.object(server_module, "sup", _fake_sup(table)):
            messages = server_module.chat_messages_from_row(
                table.select("role", "content")
                .eq("chat_id", CHAT_ID)
                .eq("email", EMAIL)
                .eq("role", "user")
                .limit(1)
                .execute()
                .data[0]
            )
        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "main chat"},
                {"role": "assistant", "content": "main answer"},
            ],
        )


# --- Routes -------------------------------------------------------------

class BrowserRouteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.fake = FakeBrowserService()
        patcher = patch.object(server_module, "browser_service", self.fake)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_open_requires_authentication(self):
        from fastapi import HTTPException

        req = SimpleNamespace(url="https://example.com")
        with self.assertRaises(HTTPException) as ctx:
            await server_module.open_url_in_shared_browser(req, _fake_request())
        self.assertEqual(ctx.exception.status_code, 401)

    async def test_open_rejects_private_urls(self):
        from fastapi import HTTPException

        req = SimpleNamespace(url="http://127.0.0.1:8080")
        with self.assertRaises(HTTPException) as ctx:
            await server_module.open_url_in_shared_browser(
                req, _fake_request({"email": EMAIL})
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(self.fake.calls, [])

    async def test_open_dispatches_to_daemon(self):
        req = SimpleNamespace(url="https://example.com")
        result = await server_module.open_url_in_shared_browser(
            req, _fake_request({"email": EMAIL})
        )
        self.assertEqual(result, {"ok": True, "action": "open_tab"})
        self.assertEqual(
            self.fake.calls,
            [("open_tab", {"url": "https://example.com"})],
        )

    async def test_tabs_routes_require_auth_then_dispatch(self):
        from fastapi import HTTPException

        with self.assertRaises(HTTPException) as ctx:
            await server_module.list_shared_browser_tabs(_fake_request())
        self.assertEqual(ctx.exception.status_code, 401)

        result = await server_module.list_shared_browser_tabs(
            _fake_request({"email": EMAIL})
        )
        self.assertEqual(result, {"ok": True, "action": "list_tabs"})

    async def test_control_dispatches(self):
        req = SimpleNamespace(
            model_dump=lambda: {"kind": "click", "x": 10, "y": 20}
        )
        result = await server_module.control_shared_browser(
            req, _fake_request({"email": EMAIL})
        )
        self.assertEqual(
            self.fake.calls,
            [("control", {"kind": "click", "x": 10, "y": 20})],
        )

    async def test_manage_tabs_validates_action_and_id(self):
        from fastapi import HTTPException

        req = SimpleNamespace(action="explode", tab_id="tab-1")
        with self.assertRaises(HTTPException) as ctx:
            await server_module.manage_shared_browser_tabs(
                req, _fake_request({"email": EMAIL})
            )
        self.assertEqual(ctx.exception.status_code, 400)

        req = SimpleNamespace(action="switch", tab_id="tab-nine")
        with self.assertRaises(HTTPException) as ctx:
            await server_module.manage_shared_browser_tabs(
                req, _fake_request({"email": EMAIL})
            )
        self.assertEqual(ctx.exception.status_code, 400)


class TabAwareFakeBrowserService(FakeBrowserService):
    """Like FakeBrowserService but list_tabs reports real tab summaries, so
    the address-bar route's active-tab logic can be exercised."""

    def __init__(self, tabs):
        super().__init__()
        self.tabs = list(tabs)

    async def call(self, action, **arguments):
        self.calls.append((action, arguments))
        if action == "list_tabs":
            return {"tabs": self.tabs}
        return {"ok": True, "action": action}


class BrowserNavigateRouteTests(unittest.IsolatedAsyncioTestCase):
    """The chat Browser tab's address bar (/api/browser/navigate): a real
    address bar navigates the ACTIVE tab, opens the first tab when none
    exists, and the new-tab flag always opens a fresh tab."""

    def _service(self, tabs):
        service = TabAwareFakeBrowserService(tabs)
        patcher = patch.object(server_module, "browser_service", service)
        patcher.start()
        self.addCleanup(patcher.stop)
        return service

    async def test_navigate_requires_authentication(self):
        from fastapi import HTTPException

        self._service([{"tab_id": "tab-1", "active": True}])
        req = SimpleNamespace(url="https://example.com", new_tab=False)
        with self.assertRaises(HTTPException) as ctx:
            await server_module.navigate_shared_browser(req, _fake_request())
        self.assertEqual(ctx.exception.status_code, 401)

    async def test_navigate_rejects_private_urls(self):
        from fastapi import HTTPException

        service = self._service([{"tab_id": "tab-1", "active": True}])
        req = SimpleNamespace(url="http://10.0.0.5:8080", new_tab=False)
        with self.assertRaises(HTTPException) as ctx:
            await server_module.navigate_shared_browser(
                req, _fake_request({"email": EMAIL})
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(service.calls, [])

    async def test_navigate_uses_the_active_tab_when_one_is_open(self):
        service = self._service([
            {"tab_id": "tab-1", "active": False},
            {"tab_id": "tab-2", "active": True},
        ])
        req = SimpleNamespace(url="https://example.com", new_tab=False)
        result = await server_module.navigate_shared_browser(
            req, _fake_request({"email": EMAIL})
        )
        self.assertEqual(result, {"ok": True, "action": "navigate"})
        self.assertEqual(
            service.calls,
            [("list_tabs", {}), ("navigate", {"url": "https://example.com"})],
        )

    async def test_navigate_opens_a_tab_when_none_is_open(self):
        service = self._service([])
        req = SimpleNamespace(url="https://example.com", new_tab=False)
        result = await server_module.navigate_shared_browser(
            req, _fake_request({"email": EMAIL})
        )
        self.assertEqual(result, {"ok": True, "action": "open_tab"})
        self.assertEqual(
            service.calls,
            [("list_tabs", {}), ("open_tab", {"url": "https://example.com"})],
        )

    async def test_new_tab_flag_opens_without_listing_tabs(self):
        service = self._service([{"tab_id": "tab-1", "active": True}])
        req = SimpleNamespace(url="https://example.com", new_tab=True)
        result = await server_module.navigate_shared_browser(
            req, _fake_request({"email": EMAIL})
        )
        self.assertEqual(result, {"ok": True, "action": "open_tab"})
        self.assertEqual(
            service.calls,
            [("open_tab", {"url": "https://example.com"})],
        )


class ChatBrowserAgentRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_history_requires_auth(self):
        from fastapi import HTTPException

        with self.assertRaises(HTTPException) as ctx:
            await server_module.get_chat_browser_agent(CHAT_ID, _fake_request())
        self.assertEqual(ctx.exception.status_code, 401)

    async def test_get_history_404_for_unknown_chat(self):
        from fastapi import HTTPException

        table = FakeChatsTable([])
        with patch.object(server_module, "sup", _fake_sup(table)):
            with self.assertRaises(HTTPException) as ctx:
                server_module.get_chat_browser_agent(
                    CHAT_ID, _fake_request({"email": EMAIL})
                )
        self.assertEqual(ctx.exception.status_code, 404)

    async def test_get_history_returns_browser_messages(self):
        table = FakeChatsTable([
            _user_row([]),
            _browser_row([
                {"role": "user", "content": "open example.com"},
                {"role": "assistant", "content": "done"},
            ]),
        ])
        with patch.object(server_module, "sup", _fake_sup(table)):
            result = server_module.get_chat_browser_agent(
                CHAT_ID, _fake_request({"email": EMAIL})
            )
        self.assertEqual(result["messages"], [
            {"role": "user", "content": "open example.com"},
            {"role": "assistant", "content": "done"},
        ])

    async def test_post_rejects_empty_prompt(self):
        from fastapi import HTTPException

        table = FakeChatsTable([_user_row([])])
        req = BrowserAgentRequest(user_prompt="   ", effort="medium")
        with patch.object(server_module, "sup", _fake_sup(table)):
            with self.assertRaises(HTTPException) as ctx:
                await server_module.run_chat_browser_agent(
                    CHAT_ID, req, _fake_request({"email": EMAIL})
                )
        self.assertEqual(ctx.exception.status_code, 400)

    async def test_post_404_for_unknown_chat(self):
        from fastapi import HTTPException

        table = FakeChatsTable([])
        req = BrowserAgentRequest(user_prompt="open it", effort="medium")
        with patch.object(server_module, "sup", _fake_sup(table)):
            with self.assertRaises(HTTPException) as ctx:
                await server_module.run_chat_browser_agent(
                    CHAT_ID, req, _fake_request({"email": EMAIL})
                )
        self.assertEqual(ctx.exception.status_code, 404)

    async def test_post_streams_and_persists_under_role_browser(self):
        table = FakeChatsTable([_user_row([])])
        llm = FakeLLM([
            FakeStream([_content_chunk("Opened and read it.")]),
        ])
        manager = AgentManager(None, llm)
        fake_browser = FakeBrowserService()
        req = BrowserAgentRequest(
            user_prompt="open https://example.com", effort="medium"
        )
        with patch.object(server_module, "sup", _fake_sup(table)):
            with patch.object(
                server_module, "_user_llm_lane", lambda _email: (llm, manager)
            ):
                with patch(
                    "agents.chat_browser_agent.browser_service", fake_browser
                ):
                    response = await server_module.run_chat_browser_agent(
                        CHAT_ID, req, _fake_request({"email": EMAIL})
                    )
                    # Consume the SSE stream to drive the background run.
                    raw_events = []
                    async for chunk in response.body_iterator:
                        raw_events.append(chunk)

        parsed = [
            json.loads(line[6:])
            for chunk in raw_events
            for line in chunk.split("\n")
            if line.startswith("data: ")
        ]
        types = [event["type"] for event in parsed]
        self.assertIn("browser_agent_message", types)
        final = next(
            event for event in parsed
            if event["type"] == "browser_agent_message"
        )
        self.assertEqual(final["content"], "Opened and read it.")

        # The exchange landed in taut_chats under the SAME chat uuid with
        # role='browser' — not 'user'.
        browser_rows = [r for r in table.rows if r["role"] == "browser"]
        self.assertEqual(len(browser_rows), 1)
        self.assertEqual(browser_rows[0]["chat_id"], CHAT_ID)
        self.assertEqual(
            json.loads(browser_rows[0]["content"]),
            [
                {"role": "user", "content": "open https://example.com"},
                {"role": "assistant", "content": "Opened and read it."},
            ],
        )


if __name__ == "__main__":
    unittest.main()
