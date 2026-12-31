"""Tests for the ask_user tool: the chat (and agent) model can ask the
user one clarifying question when the prompt is unclear or confusing.

The chat loop suspends the tool run, streams an ``ask_user`` SSE event
(the question + option pills), and waits on the shared registry
(agents.ask_user); the user's POSTed answer (/api/chat/{id}/answer)
becomes the tool result, so the model continues with the real answer.
The agent task executor (manager) uses the same registry keyed
agent:{agent_id}, with /api/agents/{id}/answer delivering the answer.
"""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agents import ask_user as ask_user_registry
from app import server as server_module
from app.server import AskUserAnswerRequest, ChatRequest
from fastapi import HTTPException


EMAIL = "user@example.test"
CHAT_ID = "chat-ask-1"
AGENT_ID = "agent-ask-1"


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


class FakeChatTable:
    def __init__(self, rows=None):
        self.rows = (
            rows if rows is not None else [{
                "chat_id": CHAT_ID,
                "chat_name": "Chat",
                "role": "user",
                "content": json.dumps([]),
            }]
        )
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


def _fake_sup(table):
    return SimpleNamespace(table=lambda _name: table)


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


async def _consume(body_iterator):
    return "".join([part async for part in body_iterator])


class AskUserRegistryTests(unittest.TestCase):
    def setUp(self):
        ask_user_registry._PENDING.clear()

    def test_submit_and_wait_roundtrip(self):
        queue = ask_user_registry.register(f"chat:{CHAT_ID}")
        self.assertTrue(ask_user_registry.is_waiting(f"chat:{CHAT_ID}"))
        self.assertTrue(ask_user_registry.submit(f"chat:{CHAT_ID}", "yes"))
        answer = asyncio.run(ask_user_registry.wait_for_answer(f"chat:{CHAT_ID}", 1))
        self.assertEqual(answer, "yes")
        self.assertFalse(ask_user_registry.is_waiting(f"chat:{CHAT_ID}"))

    def test_submit_without_registration_fails(self):
        self.assertFalse(ask_user_registry.submit("chat:none", "x"))

    def test_wait_times_out_and_unregisters(self):
        ask_user_registry.register(f"chat:{CHAT_ID}")
        with patch.object(ask_user_registry, "ASK_USER_TIMEOUT_SECONDS", 0.05):
            answer = asyncio.run(
                ask_user_registry.wait_for_answer(f"chat:{CHAT_ID}")
            )
        self.assertIsNone(answer)
        self.assertFalse(ask_user_registry.is_waiting(f"chat:{CHAT_ID}"))

    def test_parse_question(self):
        question, options = ask_user_registry.parse_question({
            "question": " Which file? ",
            "options": ["a", " ", "b", 5, None],
        })
        self.assertEqual(question, "Which file?")
        self.assertEqual(options, ["a", "b"])
        question, options = ask_user_registry.parse_question(None)
        self.assertEqual(question, "")
        self.assertEqual(options, [])


class ChatAskUserFlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        ask_user_registry._PENDING.clear()

    async def _run_stream_until(self, llm, table, stop_types):
        """Drive the chat stream manually until one of stop_types
        arrives (the ask_user question, for instance)."""
        req = ChatRequest(
            chat_id=CHAT_ID, user_prompt="rename the thing", effort="low",
        )
        request = _fake_request({"email": EMAIL, "provider": "github"})
        with (
            patch.object(server_module, "llm", llm),
            patch.object(server_module, "sup", _fake_sup(table)),
        ):
            response = await server_module.get_response(req, request)
            body = response.body_iterator
            collected = []
            while True:
                try:
                    chunk = await body.__anext__()
                except StopAsyncIteration:
                    break
                collected.append(chunk)
                event = json.loads(chunk[len("data: "):].strip())
                if event.get("type") in stop_types:
                    return response, event, collected
            return response, None, collected

    async def test_model_asks_and_the_answer_feeds_the_next_round(self):
        # Round 1: the model finds the prompt confusing and calls
        # ask_user; round 2: it answers with the user's real answer.
        llm = FakeChatLLM([
            FakeStream([_tool_call_chunk(
                "call-1", "ask_user",
                '{"question": "Which file should I rename?", '
                '"options": ["report.doc", "notes.txt"]}',
            )]),
            FakeStream([_content_chunk("Renamed report.doc.")]),
        ])
        table = FakeChatTable()

        async def drive():
            req = ChatRequest(
                chat_id=CHAT_ID, user_prompt="rename the thing", effort="low",
            )
            request = _fake_request({"email": EMAIL, "provider": "github"})
            with (
                patch.object(server_module, "llm", llm),
                patch.object(server_module, "sup", _fake_sup(table)),
            ):
                response = await server_module.get_response(req, request)
                return "".join(
                    [part async for part in response.body_iterator]
                )

        # Feed the answer from a side task once the question lands.
        async def answer_when_asked():
            for _ in range(400):
                if ask_user_registry.is_waiting(f"chat:{CHAT_ID}"):
                    await asyncio.sleep(0.01)
                    delivered = server_module.submit_chat_answer(
                        CHAT_ID,
                        AskUserAnswerRequest(answer="report.doc"),
                        _fake_request({"email": EMAIL}),
                    )
                    self.assertEqual(delivered, {"delivered": True})
                    return
                await asyncio.sleep(0.01)

        body, _pending = await asyncio.gather(drive(), answer_when_asked())
        events = _sse_events(body)
        ask_events = [
            event for event in events if event["type"] == "ask_user"
        ]
        self.assertEqual(len(ask_events), 1)
        self.assertEqual(
            ask_events[0]["question"], "Which file should I rename?"
        )
        self.assertEqual(
            ask_events[0]["options"], ["report.doc", "notes.txt"]
        )
        # The tool result carrying the user's answer reached the model.
        tool_message = next(
            message
            for message in llm.requests[1]["messages"]
            if message["role"] == "tool"
        )
        self.assertEqual(
            json.loads(tool_message["content"]), {"answer": "report.doc"}
        )
        # The status line flips to the answered state, and the reply
        # finishes normally with the answer woven in.
        statuses = [event["text"] for event in events if event["type"] == "status"]
        self.assertIn("Asking you...", statuses)
        self.assertIn("Answered.", statuses)
        deltas = "".join(
            event["text"] for event in events if event["type"] == "delta"
        )
        self.assertEqual(deltas, "Renamed report.doc.")
        self.assertEqual(events[-1]["type"], "complete")
        # ask_user appears in the offered tools.
        offered = {tool["function"]["name"] for tool in llm.requests[0]["tools"]}
        self.assertIn("ask_user", offered)

    async def test_timeout_returns_the_no_answer_error(self):
        llm = FakeChatLLM([
            FakeStream([_tool_call_chunk(
                "call-1", "ask_user", '{"question": "Which one?"}',
            )]),
            FakeStream([_content_chunk("I could not tell, so I stopped.")]),
        ])
        table = FakeChatTable()
        req = ChatRequest(
            chat_id=CHAT_ID, user_prompt="do the thing", effort="low",
        )
        request = _fake_request({"email": EMAIL, "provider": "github"})
        with (
            patch.object(server_module, "llm", llm),
            patch.object(server_module, "sup", _fake_sup(table)),
            patch.object(ask_user_registry, "ASK_USER_TIMEOUT_SECONDS", 0.05),
        ):
            response = await server_module.get_response(req, request)
            body = "".join(
                [part async for part in response.body_iterator]
            )
        events = _sse_events(body)
        self.assertEqual(len([e for e in events if e["type"] == "ask_user"]), 1)
        tool_message = next(
            message
            for message in llm.requests[1]["messages"]
            if message["role"] == "tool"
        )
        payload = json.loads(tool_message["content"])
        self.assertIn("error", payload)
        self.assertIn("did not answer", payload["error"])
        self.assertEqual(events[-1]["type"], "complete")

    async def test_questionless_call_errors_without_waiting(self):
        llm = FakeChatLLM([
            FakeStream([_tool_call_chunk(
                "call-1", "ask_user", '{"question": ""}',
            )]),
            FakeStream([_content_chunk("I asked nothing.")]),
        ])
        table = FakeChatTable()
        req = ChatRequest(
            chat_id=CHAT_ID, user_prompt="do the thing", effort="low",
        )
        request = _fake_request({"email": EMAIL, "provider": "github"})
        with (
            patch.object(server_module, "llm", llm),
            patch.object(server_module, "sup", _fake_sup(table)),
            patch.object(ask_user_registry, "ASK_USER_TIMEOUT_SECONDS", 5),
        ):
            response = await server_module.get_response(req, request)
            body = "".join(
                [part async for part in response.body_iterator]
            )
        events = _sse_events(body)
        # No question card, no wait: the tool errored immediately.
        self.assertEqual([e for e in events if e["type"] == "ask_user"], [])
        self.assertTrue(
            any(
                e["type"] == "tool_activity"
                and e.get("name") == "ask_user"
                and e.get("status") == "error"
                for e in events
            )
        )
        self.assertEqual(events[-1]["type"], "complete")


class ChatAnswerEndpointTests(unittest.TestCase):
    def setUp(self):
        ask_user_registry._PENDING.clear()

    def test_requires_authentication(self):
        with self.assertRaises(HTTPException) as ctx:
            server_module.submit_chat_answer(
                CHAT_ID, AskUserAnswerRequest(answer="x"), _fake_request({})
            )
        self.assertEqual(ctx.exception.status_code, 401)

    def test_unknown_chat_404s(self):
        table = FakeChatTable(rows=[])
        with (
            patch.object(server_module, "sup", _fake_sup(table)),
            self.assertRaises(HTTPException) as ctx,
        ):
            server_module.submit_chat_answer(
                CHAT_ID,
                AskUserAnswerRequest(answer="x"),
                _fake_request({"email": EMAIL}),
            )
        self.assertEqual(ctx.exception.status_code, 404)

    def test_empty_answer_400s(self):
        ask_user_registry.register(f"chat:{CHAT_ID}")
        table = FakeChatTable()
        with (
            patch.object(server_module, "sup", _fake_sup(table)),
            self.assertRaises(HTTPException) as ctx,
        ):
            server_module.submit_chat_answer(
                CHAT_ID,
                AskUserAnswerRequest(answer="   "),
                _fake_request({"email": EMAIL}),
            )
        self.assertEqual(ctx.exception.status_code, 400)

    def test_no_waiting_run_409s(self):
        table = FakeChatTable()
        with (
            patch.object(server_module, "sup", _fake_sup(table)),
            self.assertRaises(HTTPException) as ctx,
        ):
            server_module.submit_chat_answer(
                CHAT_ID,
                AskUserAnswerRequest(answer="x"),
                _fake_request({"email": EMAIL}),
            )
        self.assertEqual(ctx.exception.status_code, 409)


class AgentAnswerEndpointTests(unittest.TestCase):
    def setUp(self):
        ask_user_registry._PENDING.clear()

    def test_requires_authentication(self):
        with self.assertRaises(HTTPException) as ctx:
            server_module.submit_agent_answer(
                AGENT_ID, AskUserAnswerRequest(answer="x"), _fake_request({})
            )
        self.assertEqual(ctx.exception.status_code, 401)

    def test_unknown_agent_404s(self):
        with (
            patch.object(
                server_module.agent_manager,
                "_get_project",
                side_effect=KeyNotFoundError("gone"),
            ),
            self.assertRaises(HTTPException) as ctx,
        ):
            server_module.submit_agent_answer(
                AGENT_ID,
                AskUserAnswerRequest(answer="x"),
                _fake_request({"email": EMAIL}),
            )
        self.assertEqual(ctx.exception.status_code, 404)

    def test_answer_reaches_a_waiting_agent_run(self):
        ask_user_registry.register(f"agent:{AGENT_ID}")
        with patch.object(server_module.agent_manager, "_get_project"):
            delivered = server_module.submit_agent_answer(
                AGENT_ID,
                AskUserAnswerRequest(answer=" the blue one "),
                _fake_request({"email": EMAIL}),
            )
        self.assertEqual(delivered, {"delivered": True})
        answer = asyncio.run(
            ask_user_registry.wait_for_answer(f"agent:{AGENT_ID}", 1)
        )
        self.assertEqual(answer, "the blue one")


class KeyNotFoundError(Exception):
    pass
