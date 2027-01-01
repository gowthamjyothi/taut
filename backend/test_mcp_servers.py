"""Tests for the MCP client feature: a user connects their own MCP
server by URL (added on the home page), its tool catalog joins the chat
toolset under mcp__<server>__<tool> names, and calls dispatch through
agents.mcp_client. Storage prefers the taut_mcp_servers table and falls
back to memory when the table is unavailable."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agents import mcp_client
from app import server as server_module
from app.server import ChatRequest, McpServerRequest


EMAIL = "user@example.test"
CHAT_ID = "chat-mcp-1"
SERVER_URL = "https://mcp.example.test/mcp"


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


class FakeChatTable:
    def __init__(self, rows=None):
        self.rows = rows or [{
            "chat_id": CHAT_ID,
            "chat_name": "Chat",
            "role": "user",
            "content": json.dumps([]),
        }]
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


class FakeMcpTable:
    """A taut_mcp_servers table: rows land, reads list them back."""

    def __init__(self, rows=None):
        self.rows = rows or []
        self.upserts = []
        self.deletes = []

    def select(self, *_columns):
        return self

    def upsert(self, payload):
        self.upserts.append(payload)
        self.rows.append(payload)
        return self

    def delete(self):
        self.deletes.append(True)
        return self

    def order(self, *_args):
        return self

    def eq(self, *args):
        # delete().eq(email).eq(name): only name equality filters matter
        # for the fake; capture and filter naively below.
        self._eq_args = args
        return self

    def execute(self):
        data = self.rows
        if getattr(self, "_eq_args", None):
            # A delete() filtered on the server name: drop it from rows.
            name = self._eq_args[-1]
            data = [row for row in self.rows if row.get("name") != name]
            self.rows = data
            self._eq_args = None
        return SimpleNamespace(data=data)


def _fake_sup(*tables):
    by_name = dict(tables)
    defaults: dict[str, FakeMcpTable] = {}

    def table(name):
        if name in by_name:
            return by_name[name]
        if name not in defaults:
            defaults[name] = FakeMcpTable()
        return defaults[name]

    return SimpleNamespace(table=table)


class BrokenMcpTable:
    def upsert(self, *_args):
        raise RuntimeError("table missing")

    def select(self, *_args):
        raise RuntimeError("table missing")

    def delete(self):
        raise RuntimeError("table missing")


def _broken_sup():
    return SimpleNamespace(table=lambda _name: BrokenMcpTable())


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


def _reset_server_state():
    server_module._MCP_MEMORY.clear()
    server_module._MCP_TABLE_UNAVAILABLE = False
    server_module._MCP_AUTH_MEMORY.clear()
    server_module._MCP_AUTH_COLUMN_UNAVAILABLE = False
    mcp_client._tool_cache.clear()


class McpClientHelpersTests(unittest.TestCase):
    def test_url_normalization(self):
        self.assertEqual(
            mcp_client.normalize_server_url(" https://x.example/mcp "),
            "https://x.example/mcp",
        )
        for bad in ("", "  ", "ftp://x", "not a url", "https://"):
            with self.assertRaises(ValueError):
                mcp_client.normalize_server_url(bad)

    def test_prefixed_names_are_safe_and_stable(self):
        self.assertEqual(
            mcp_client.prefixed_tool_name("probe", "add"),
            "mcp__probe__add",
        )
        long = mcp_client.prefixed_tool_name(
            "A Very Long Server Name Indeed", "some/very long tool name!"
        )
        self.assertLessEqual(len(long), 64)
        self.assertRegex(long, r"^mcp__[A-Za-z0-9_-]+$")


class McpStorageTests(unittest.TestCase):
    def setUp(self):
        _reset_server_state()

    def test_table_roundtrip(self):
        table = FakeMcpTable()
        with patch.object(server_module, "sup", _fake_sup(
            ("taut_mcp_servers", table)
        )):
            server_module._save_mcp_server(EMAIL, "probe", SERVER_URL)
            servers = server_module._load_mcp_servers(EMAIL)
        self.assertEqual(servers, [{"name": "probe", "url": SERVER_URL}])
        self.assertEqual(table.upserts, [{
            "email": EMAIL, "name": "probe", "url": SERVER_URL,
        }])

    def test_memory_fallback_when_table_is_missing(self):
        with patch.object(server_module, "sup", _broken_sup()):
            server_module._save_mcp_server(EMAIL, "probe", SERVER_URL)
            self.assertTrue(server_module._MCP_TABLE_UNAVAILABLE)
            servers = server_module._load_mcp_servers(EMAIL)
        self.assertEqual(servers, [{"name": "probe", "url": SERVER_URL}])

    def test_delete_removes_from_memory(self):
        with patch.object(server_module, "sup", _broken_sup()):
            server_module._save_mcp_server(EMAIL, "a", SERVER_URL)
            server_module._save_mcp_server(EMAIL, "b", SERVER_URL)
            removed = server_module._delete_mcp_server(EMAIL, "a")
            self.assertTrue(removed)
            self.assertEqual(
                server_module._load_mcp_servers(EMAIL),
                [{"name": "b", "url": SERVER_URL}],
            )
            self.assertFalse(server_module._delete_mcp_server(EMAIL, "a"))


class McpEndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        _reset_server_state()

    async def test_requires_authentication(self):
        with self.assertRaises(server_module.HTTPException) as ctx:
            await server_module.add_mcp_server(
                McpServerRequest(name="x", url=SERVER_URL), _fake_request({})
            )
        self.assertEqual(ctx.exception.status_code, 401)

    async def test_bad_url_is_rejected(self):
        with (
            patch.object(server_module, "sup", _fake_sup()),
            self.assertRaises(server_module.HTTPException) as ctx,
        ):
            await server_module.add_mcp_server(
                McpServerRequest(name="x", url="ftp://nope"),
                _fake_request({"email": EMAIL}),
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("http", str(ctx.exception.detail))

    async def test_unreachable_server_is_rejected_with_the_reason(self):
        with (
            patch.object(server_module, "sup", _fake_sup()),
            self.assertRaises(server_module.HTTPException) as ctx,
        ):
            await server_module.add_mcp_server(
                McpServerRequest(name="dead", url="http://127.0.0.1:9/mcp"),
                _fake_request({"email": EMAIL}),
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Could not connect", str(ctx.exception.detail))

    async def test_add_lists_tools_and_stores_the_server(self):
        listing = AsyncMock(return_value=[{
            "name": "add",
            "description": "Add two numbers.",
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        }])
        table = FakeMcpTable()
        with (
            patch.object(server_module, "sup", _fake_sup(
                ("taut_mcp_servers", table)
            )),
            patch.object(mcp_client, "list_tools", listing),
        ):
            result = await server_module.add_mcp_server(
                McpServerRequest(name="probe", url=SERVER_URL),
                _fake_request({"email": EMAIL}),
            )
        listing.assert_awaited_once_with(SERVER_URL, force=True, auth=None)
        self.assertEqual(result["added"]["tools"], 1)
        self.assertEqual(
            result["servers"], [{"name": "probe", "url": SERVER_URL}]
        )

    async def test_duplicate_name_is_rejected(self):
        with (
            patch.object(server_module, "sup", _fake_sup()),
            patch.object(
                mcp_client, "list_tools",
                AsyncMock(return_value=[{"name": "t", "description": "", "inputSchema": {}}]),
            ),
        ):
            await server_module.add_mcp_server(
                McpServerRequest(name="probe", url=SERVER_URL),
                _fake_request({"email": EMAIL}),
            )
            with self.assertRaises(server_module.HTTPException) as ctx:
                await server_module.add_mcp_server(
                    McpServerRequest(name="probe", url=SERVER_URL),
                    _fake_request({"email": EMAIL}),
                )
        self.assertEqual(ctx.exception.status_code, 400)

    async def test_list_and_remove_endpoints(self):
        listing = AsyncMock(return_value=[])
        with (
            patch.object(server_module, "sup", _broken_sup()),
            patch.object(mcp_client, "list_tools", listing),
        ):
            await server_module.add_mcp_server(
                McpServerRequest(name="probe", url=SERVER_URL),
                _fake_request({"email": EMAIL}),
            )
            listed = server_module.list_mcp_servers(_fake_request({"email": EMAIL}))
        self.assertEqual(
            listed["servers"], [{"name": "probe", "url": SERVER_URL}]
        )
        with patch.object(server_module, "sup", _broken_sup()):
            removed = server_module.remove_mcp_server(
                "probe", _fake_request({"email": EMAIL})
            )
        self.assertEqual(removed["servers"], [])
        with (
            patch.object(server_module, "sup", _broken_sup()),
            self.assertRaises(server_module.HTTPException) as ctx,
        ):
            server_module.remove_mcp_server(
                "probe", _fake_request({"email": EMAIL})
            )
        self.assertEqual(ctx.exception.status_code, 404)


class ChatMcpFlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        _reset_server_state()
        # The chat flow stores servers in the memory lane (the fake
        # table path is covered by the storage tests).
        server_module._MCP_TABLE_UNAVAILABLE = True

    async def test_mcp_tools_join_the_chat_and_dispatch(self):
        # The connected server's tool joins this request's tool list
        # under its prefixed name; the model's call dispatches through
        # mcp_client.call_tool with the real server url and tool name.
        server_module._MCP_MEMORY[EMAIL] = [{"name": "probe", "url": SERVER_URL}]
        llm = FakeChatLLM([
            FakeStream([_tool_call_chunk(
                "call-1", "mcp__probe__add",
                '{"a": 2, "b": 40}',
            )]),
            FakeStream([_content_chunk("The answer is 42.")]),
        ])
        table = FakeChatTable()
        catalog = [{
            "name": "add",
            "description": "Add two numbers.",
            "inputSchema": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        }]
        call_tool = AsyncMock(return_value={
            "text": "42",
            "structured": {"result": 42},
            "is_error": False,
        })
        req = ChatRequest(
            chat_id=CHAT_ID, user_prompt="what is 2 + 40", effort="low",
        )
        request = _fake_request({"email": EMAIL, "provider": "github"})
        with (
            patch.object(server_module, "llm", llm),
            patch.object(server_module, "sup", _fake_sup(
                ("taut_chats", table)
            )),
            patch.object(mcp_client, "list_tools", AsyncMock(return_value=catalog)),
            patch.object(mcp_client, "call_tool", call_tool),
        ):
            response = await server_module.get_response(req, request)
            body = "".join([part async for part in response.body_iterator])
        events = _sse_events(body)

        offered = {tool["function"]["name"] for tool in llm.requests[0]["tools"]}
        self.assertIn("mcp__probe__add", offered)
        prompt = llm.requests[0]["messages"][0]["content"]
        self.assertIn("MCP server 'probe'", prompt)
        self.assertIn("mcp__probe__add", prompt)
        call_tool.assert_awaited_once_with(
            SERVER_URL, "add", {"a": 2, "b": 40}, auth=None
        )
        tool_message = next(
            message
            for message in llm.requests[1]["messages"]
            if message["role"] == "tool"
        )
        self.assertEqual(
            json.loads(tool_message["content"]),
            {"text": "42", "structured": {"result": 42}},
        )
        statuses = [event["text"] for event in events if event["type"] == "status"]
        self.assertIn("Running add...", statuses)
        self.assertIn("Ran add.", statuses)
        deltas = "".join(
            event["text"] for event in events if event["type"] == "delta"
        )
        self.assertEqual(deltas, "The answer is 42.")
        self.assertEqual(events[-1]["type"], "complete")

    async def test_same_slug_servers_keep_all_tools(self):
        # Two servers whose names slug identically must not silently
        # drop the second one's tools: the collision takes the next
        # free name variant instead.
        server_module._MCP_MEMORY[EMAIL] = [
            {"name": "image gen", "url": SERVER_URL},
            {"name": "image_gen", "url": "https://other.example/mcp"},
        ]
        llm = FakeChatLLM([FakeStream([_content_chunk("Both ready.")])])
        table = FakeChatTable()
        catalog = [{
            "name": "create",
            "description": "Make a picture.",
            "inputSchema": {"type": "object"},
        }]

        async def listing(url, force=False, auth=None):
            return catalog

        req = ChatRequest(chat_id=CHAT_ID, user_prompt="hi", effort="low")
        request = _fake_request({"email": EMAIL, "provider": "github"})
        with (
            patch.object(server_module, "llm", llm),
            patch.object(server_module, "sup", _fake_sup(
                ("taut_chats", table)
            )),
            patch.object(mcp_client, "list_tools", listing),
        ):
            response = await server_module.get_response(req, request)
            body = "".join([part async for part in response.body_iterator])
        offered = {tool["function"]["name"] for tool in llm.requests[0]["tools"]}
        self.assertIn("mcp__image_gen__create", offered)
        # The colliding tool takes the next free variant instead of
        # being silently dropped.
        self.assertIn("mcp__image_gen__create_2", offered)

    async def test_unreachable_server_skips_without_failing_the_chat(self):
        server_module._MCP_MEMORY[EMAIL] = [{"name": "probe", "url": SERVER_URL}]
        llm = FakeChatLLM([FakeStream([_content_chunk("Fine.")])])
        table = FakeChatTable()
        req = ChatRequest(
            chat_id=CHAT_ID, user_prompt="hi", effort="low",
        )
        request = _fake_request({"email": EMAIL, "provider": "github"})
        with (
            patch.object(server_module, "llm", llm),
            patch.object(server_module, "sup", _fake_sup(
                ("taut_chats", table)
            )),
            patch.object(
                mcp_client, "list_tools",
                AsyncMock(side_effect=mcp_client.McpConnectError("down")),
            ),
        ):
            response = await server_module.get_response(req, request)
            body = "".join([part async for part in response.body_iterator])
        events = _sse_events(body)
        offered = {tool["function"]["name"] for tool in llm.requests[0]["tools"]}
        self.assertNotIn("mcp__probe__add", offered)
        self.assertIn("unreachable", llm.requests[0]["messages"][0]["content"])
        self.assertEqual(events[-1]["type"], "complete")
        deltas = "".join(
            event["text"] for event in events if event["type"] == "delta"
        )
        self.assertEqual(deltas, "Fine.")
