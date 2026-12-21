"""Tests for the chat file preview and the QA browser agent.

/chat_preview/{chat_id}/{token}/{path} serves the HTML files the plain
chat builds so the chat Browser tab can render them: token-authenticated
(so sandboxed subresource loads work without cookies), CSP-sandboxed
(so generated pages cannot reach TAUT's session), and inline.

The browser agent is a separate LLM lane with its own system prompt: it
drives the running preview through the Chromium browser daemon tools
(read_elements, click, fill, scroll, navigate, inspect, console_errors,
screenshot), streams its findings, and ends with a FIX PROMPT the agent
tab can execute. These tests cover the fix-prompt extraction, the manager
flow (browser-only tools, saved conversation, streamed events), and the
GET/POST endpoints.
"""

import json
import unittest
from collections import OrderedDict
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

from agents.manager import (
    AgentManager,
    AgentWorkflowError,
    BROWSER_AGENT_SCAN_PROMPT,
    _browser_agent_system_prompt,
)
from app import server as server_module
from fastapi import HTTPException


EMAIL = "user@example.test"
CHAT_ID = "chat-1"
AGENT_ID = "agent-1"


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


def _fake_sup(table):
    return SimpleNamespace(table=lambda _name: table)


class FakeChatTable:
    def __init__(self, rows=None):
        self.rows = rows or []

    def select(self, *_columns):
        return self

    def update(self, _payload):
        return self

    def eq(self, *_args):
        return self

    def limit(self, _count):
        return self

    def execute(self):
        return SimpleNamespace(data=self.rows)


def _chat_row():
    return [{
        "chat_id": CHAT_ID,
        "chat_name": "Chat",
        "role": "user",
        "content": "[]",
    }]


class ChatPreviewTests(unittest.TestCase):
    def setUp(self):
        server_module._CHAT_FILES.clear()
        server_module._CHAT_PREVIEW_TOKENS.clear()
        server_module._CHAT_FILES[CHAT_ID] = OrderedDict({
            "index.html": "<html><body><h1>Hi</h1></body></html>",
            "styles.css": "body { color: red; }",
        })

    def _preview(self, path, token, session=None):
        return server_module.chat_preview(
            CHAT_ID, token, path, _fake_request(session)
        )

    def test_token_serves_html_inline_with_sandbox(self):
        token = server_module.chat_preview_token(CHAT_ID)
        with patch.object(server_module, "sup", _fake_sup(FakeChatTable(_chat_row()))):
            response = self._preview("index.html", token)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.media_type, "text/html")
        self.assertEqual(
            response.headers["content-security-policy"],
            "sandbox allow-scripts allow-forms",
        )
        self.assertNotIn("content-disposition", response.headers)
        self.assertIn(b"<h1>Hi</h1>", response.body)

    def test_relative_assets_serve_with_token_and_mime(self):
        token = server_module.chat_preview_token(CHAT_ID)
        with patch.object(server_module, "sup", _fake_sup(FakeChatTable(_chat_row()))):
            response = self._preview("styles.css", token)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.media_type, "text/css")
        self.assertNotIn("content-security-policy", response.headers)
        self.assertEqual(response.body, b"body { color: red; }")

    def test_wrong_token_is_rejected(self):
        server_module.chat_preview_token(CHAT_ID)
        with patch.object(server_module, "sup", _fake_sup(FakeChatTable(_chat_row()))):
            with self.assertRaises(HTTPException) as raised:
                self._preview("index.html", "not-the-token")
        self.assertEqual(raised.exception.status_code, 404)

    def test_owner_session_serves_even_with_wrong_token(self):
        server_module.chat_preview_token(CHAT_ID)
        with patch.object(server_module, "sup", _fake_sup(FakeChatTable(_chat_row()))):
            response = self._preview(
                "index.html", "not-the-token", {"email": EMAIL}
            )
        self.assertEqual(response.status_code, 200)

    def test_missing_file_and_bad_paths_are_not_found(self):
        token = server_module.chat_preview_token(CHAT_ID)
        with patch.object(server_module, "sup", _fake_sup(FakeChatTable(_chat_row()))):
            for path in ("missing.html", "../secrets", "a/../../escape"):
                with self.assertRaises(HTTPException) as raised:
                    self._preview(path, token)
                self.assertEqual(raised.exception.status_code, 404)

    def test_files_endpoint_returns_a_stable_token(self):
        table = FakeChatTable(_chat_row())
        with patch.object(server_module, "sup", _fake_sup(table)):
            first = server_module.list_chat_files(CHAT_ID, _fake_request({"email": EMAIL}))
            second = server_module.list_chat_files(CHAT_ID, _fake_request({"email": EMAIL}))
        self.assertEqual(
            first["preview_token"], second["preview_token"]
        )
        self.assertTrue(first["preview_token"])
        self.assertEqual(
            [item["path"] for item in first["files"]],
            ["index.html", "styles.css"],
        )

    def test_token_is_evicted_with_the_chat_files(self):
        with patch.object(server_module, "CHAT_FILE_STORE_MAX_CHATS", 1):
            server_module._chat_file_map("chat-a")
            token_a = server_module.chat_preview_token("chat-a")
            server_module._chat_file_map("chat-b")

        self.assertNotIn("chat-a", server_module._CHAT_FILES)
        self.assertNotIn("chat-a", server_module._CHAT_PREVIEW_TOKENS)
        self.assertNotEqual(token_a, server_module.chat_preview_token("chat-b"))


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


class FakeSession:
    def __init__(self):
        self.calls = []
        self.tools = [
            SimpleNamespace(
                name="browser_read_elements",
                description="List elements",
                inputSchema={"type": "object", "properties": {}},
            ),
            SimpleNamespace(
                name="browser_click",
                description="Click",
                inputSchema={"type": "object", "properties": {}},
            ),
            SimpleNamespace(
                name="write_file",
                description="A workspace file tool that must stay excluded",
                inputSchema={"type": "object", "properties": {}},
            ),
        ]

    async def list_tools(self):
        return SimpleNamespace(tools=self.tools)

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return SimpleNamespace(
            isError=False,
            structuredContent={"ok": True},
            content=[],
        )


def _browser_agent_project(preview_url="http://127.0.0.1:8080"):
    return {
        "id": AGENT_ID,
        "title": "Agent",
        "todos": [],
        "responses": {
            "messages": [],
            "task_outputs": {},
            "events": [],
            "selected_files": [],
            "plugins": [],
            "workspace_snapshot": None,
            "preview": {"url": preview_url, "port": 8080},
        },
    }


def _manager_with(llm, project):
    manager = AgentManager(None, llm)
    manager._get_project = lambda *_args: project
    manager._save_state = lambda _id, _email, _todos, responses: (
        project.update({"responses": responses})
    )
    return manager


class FixPromptExtractionTests(unittest.TestCase):
    def test_extracts_prompt_and_tail(self):
        content = (
            "Verdict: broken.\n\n1. The submit button does nothing.\n\n"
            "FIX PROMPT: Fix the submit button handler in app.js so the\n"
            "form submits and shows the success message."
        )
        prompt = AgentManager._extract_fix_prompt(content)
        self.assertIn("Fix the submit button handler in app.js", prompt)
        self.assertIn("form submits and shows the success message.", prompt)
        self.assertNotIn("FIX PROMPT:", prompt)

    def test_case_insensitive_marker(self):
        prompt = AgentManager._extract_fix_prompt("fix prompt: repaint the nav")
        self.assertEqual(prompt, "repaint the nav")

    def test_absent_marker_returns_none(self):
        self.assertIsNone(AgentManager._extract_fix_prompt("All good."))
        self.assertIsNone(AgentManager._extract_fix_prompt(""))

    def test_system_prompt_is_browser_agent_specific(self):
        prompt = _browser_agent_system_prompt("high", "http://preview")
        self.assertIn("browser agent", prompt)
        self.assertIn("FIX PROMPT", prompt)
        self.assertIn("http://preview", prompt)
        self.assertIn("high", prompt)
        # The QA lane must be an observer, not an editor.
        self.assertIn("do not try to use file tools", prompt)


class BrowserAgentManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_requires_running_preview(self):
        project = _browser_agent_project()
        project["responses"]["preview"] = None
        manager = _manager_with(FakeLLM([]), project)
        with self.assertRaises(AgentWorkflowError) as raised:
            await manager.run_browser_agent(AGENT_ID, EMAIL, "scan", "medium")
        self.assertIn("Start the project preview", str(raised.exception))

    async def test_rejects_while_agent_is_running(self):
        manager = _manager_with(FakeLLM([]), _browser_agent_project())
        manager._is_agent_running = lambda _agent_id: True
        with self.assertRaises(AgentWorkflowError) as raised:
            await manager.run_browser_agent(AGENT_ID, EMAIL, "scan", "medium")
        self.assertIn("Wait for the agent to finish", str(raised.exception))

    async def test_full_flow_streams_and_saves_with_fix_prompt(self):
        final_text = (
            "I read the elements and clicked the button.\n\n"
            "1. The submit button is dead.\n\n"
            "FIX PROMPT: Fix the submit button so the form submits."
        )
        llm = FakeLLM([
            FakeStream([_tool_call_chunk(
                "call-1", "browser_read_elements", "{}",
            )]),
            FakeStream([_content_chunk(final_text)]),
        ])
        project = _browser_agent_project()
        manager = _manager_with(llm, project)
        session = FakeSession()

        @asynccontextmanager
        async def fake_session(*_args, **_kwargs):
            yield session

        manager._mcp_session = fake_session

        events = []

        async def on_event(event):
            events.append(event)

        result = await manager.run_browser_agent(
            AGENT_ID, EMAIL, "Find the loopholes", "medium", on_event=on_event
        )

        self.assertEqual(
            result["fix_prompt"],
            "Fix the submit button so the form submits.",
        )
        # The browser tools reached the LLM; the workspace file tool did not.
        tool_names = [
            tool["function"]["name"]
            for tool in llm.requests[0]["tools"]
        ]
        self.assertIn("browser_read_elements", tool_names)
        self.assertIn("browser_click", tool_names)
        self.assertNotIn("write_file", tool_names)
        self.assertEqual(len(llm.requests), 2)
        self.assertEqual(
            session.calls,
            [("browser_read_elements", {})],
        )
        # The conversation is saved: the user prompt and the reply with
        # its fix prompt.
        saved = project["responses"]["browser_agent"]["messages"]
        self.assertEqual(saved[0], {"role": "user", "content": "Find the loopholes"})
        self.assertEqual(saved[1]["role"], "assistant")
        self.assertEqual(saved[1]["content"], final_text)
        self.assertEqual(
            saved[1]["fix_prompt"],
            "Fix the submit button so the form submits.",
        )
        # Events: start marker, streaming deltas, tool activity, final reply.
        types = [event["type"] for event in events]
        self.assertIn("browser_agent_started", types)
        self.assertIn("browser_agent_delta", types)
        self.assertIn("tool_activity", types)
        self.assertIn("browser_agent_message", types)
        final_event = next(
            event for event in events
            if event["type"] == "browser_agent_message"
        )
        self.assertEqual(final_event["content"], final_text)
        self.assertTrue(final_event["fix_prompt"])

    async def test_state_sanitizes_saved_conversation(self):
        project = _browser_agent_project()
        project["responses"]["browser_agent"] = {"messages": [
            {"role": "user", "content": "scan"},
            {"role": "assistant", "content": "ok", "fix_prompt": "Fix it"},
            "junk-entry",
            {"role": "tool", "content": "noise"},
        ]}
        manager = _manager_with(FakeLLM([]), project)
        state = await manager.browser_agent_state(AGENT_ID, EMAIL)
        self.assertEqual(state["messages"][0]["content"], "scan")
        self.assertEqual(state["messages"][1]["fix_prompt"], "Fix it")
        # Unknown roles and junk entries collapse to safe assistant text.
        self.assertEqual(len(state["messages"]), 3)
        self.assertEqual(state["messages"][2]["role"], "assistant")


def _sse_events(body):
    events = []
    for line in body.split("\n\n"):
        line = line.strip()
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


class BrowserToolRegistrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_browser_tools_register_with_validation(self):
        from mcp.server.fastmcp import FastMCP
        from mcp.server.fastmcp.exceptions import ToolError
        from taut_mcp.server.tools.browser import register_browser_tools

        calls = []

        class FakeDaemon:
            async def call(self, action, **arguments):
                calls.append((action, arguments))
                return {"ok": True}

        mcp = FastMCP("browser-tools-test")
        register_browser_tools(mcp, FakeDaemon(), "http://127.0.0.1:8080")
        tools = await mcp.list_tools()
        self.assertEqual(
            sorted(tool.name for tool in tools),
            [
                "browser_click",
                "browser_close_tab",
                "browser_console_errors",
                "browser_fill",
                "browser_gmail_send",
                "browser_gmail_status",
                "browser_inspect",
                "browser_navigate",
                "browser_open",
                "browser_read_elements",
                "browser_read_page",
                "browser_screenshot",
                "browser_scroll",
                "browser_search",
                "browser_switch_tab",
                "browser_tabs",
            ],
        )
        # The tools forward to the daemon actions.
        await mcp.call_tool("browser_read_elements", {"selector": ""})
        await mcp.call_tool("browser_scroll", {"dy": 400})
        await mcp.call_tool("browser_fill", {"selector": "#x", "value": "hi"})
        self.assertEqual(
            calls,
            [
                ("read_elements", {"selector": ""}),
                ("scroll", {"dx": 0, "dy": 400, "to": ""}),
                ("fill", {"selector": "#x", "value": "hi"}),
            ],
        )

        # New internet tools validate arguments before reaching the daemon.
        with self.assertRaises(ToolError):
            await mcp.call_tool("browser_open", {"url": "http://192.168.0.1/x"})
        with self.assertRaises(ToolError):
            await mcp.call_tool("browser_search", {"query": ""})
        await mcp.call_tool("browser_search", {"query": "hello", "max_results": 5})
        self.assertEqual(calls[-1], ("search", {"query": "hello", "max_results": 5}))
        # Argument validation rejects nonsense.
        with self.assertRaises(Exception):
            await mcp.call_tool("browser_scroll", {"to": "sideways"})
        with self.assertRaises(Exception):
            await mcp.call_tool("browser_fill", {"selector": "", "value": "x"})


class BrowserAgentEndpointsTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_requires_authentication(self):
        with self.assertRaises(HTTPException) as raised:
            await server_module.get_browser_agent(
                AGENT_ID, _fake_request()
            )
        self.assertEqual(raised.exception.status_code, 401)

    async def test_get_returns_saved_conversation(self):
        fake_manager = SimpleNamespace(
            browser_agent_state=(lambda *_args: None),
        )

        async def fake_state(agent_id, email):
            self.assertEqual((agent_id, email), (AGENT_ID, EMAIL))
            return {"messages": [{"role": "user", "content": "scan"}]}

        fake_manager.browser_agent_state = fake_state
        with patch.object(server_module, "agent_manager", fake_manager):
            result = await server_module.get_browser_agent(
                AGENT_ID, _fake_request({"email": EMAIL})
            )
        self.assertEqual(
            result["messages"], [{"role": "user", "content": "scan"}]
        )

    async def test_post_requires_authentication(self):
        req = server_module.BrowserAgentRequest(user_prompt="scan")
        with self.assertRaises(HTTPException) as raised:
            await server_module.run_browser_agent(
                AGENT_ID, req, _fake_request()
            )
        self.assertEqual(raised.exception.status_code, 401)

    async def test_post_streams_events_and_uses_prompt(self):
        req = server_module.BrowserAgentRequest(user_prompt="check the form")

        async def fake_run(agent_id, email, prompt, effort, on_event=None):
            await on_event({"type": "browser_agent_delta", "text": "Reading"})
            await on_event({
                "type": "browser_agent_message",
                "content": "One issue.",
                "fix_prompt": "Fix the form",
            })
            return {"content": "One issue.", "fix_prompt": "Fix the form"}

        fake_manager = SimpleNamespace(run_browser_agent=fake_run)
        with patch.object(
            server_module, "_user_llm_lane", lambda _email: (None, fake_manager)
        ):
            response = await server_module.run_browser_agent(
                AGENT_ID, req, _fake_request({"email": EMAIL})
            )
            body = "".join(
                [part async for part in response.body_iterator]
            )
        events = _sse_events(body)
        types = [event["type"] for event in events]
        self.assertIn("browser_agent_delta", types)
        self.assertIn("browser_agent_message", types)

    async def test_post_empty_prompt_runs_default_scan(self):
        req = server_module.BrowserAgentRequest(user_prompt="   ")
        seen = []

        async def fake_run(agent_id, email, prompt, effort, on_event=None):
            seen.append((agent_id, email, prompt, effort))
            return {"content": "ok", "fix_prompt": ""}

        fake_manager = SimpleNamespace(run_browser_agent=fake_run)
        with patch.object(
            server_module, "_user_llm_lane", lambda _email: (None, fake_manager)
        ):
            response = await server_module.run_browser_agent(
                AGENT_ID, req, _fake_request({"email": EMAIL})
            )
            # The stream only runs while iterated.
            _ = "".join([part async for part in response.body_iterator])

        self.assertEqual(seen[0][0], AGENT_ID)
        self.assertEqual(seen[0][1], EMAIL)
        self.assertEqual(seen[0][2], BROWSER_AGENT_SCAN_PROMPT)
        self.assertEqual(seen[0][3], "medium")


if __name__ == "__main__":
    unittest.main()
