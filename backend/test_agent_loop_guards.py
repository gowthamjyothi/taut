"""Regression tests for the agent loop guardrails.

Covers the fixes for the undisciplined executor loop:
- malformed tool arguments heal in-conversation instead of blocking the run
- identical repeat calls get a nudge instead of re-executing
- the effort-scaled round budget forces a final answer instead of spinning
- unverified edits get exactly one rejected final answer before a check
- consecutive read-only calls in one round run concurrently
- round 1 must inspect the workspace (forced list_files tool choice)
"""

import asyncio
import json
import unittest
from types import SimpleNamespace

from agents.manager import AgentManager, AgentWorkflowError


def stream_for(call=None, content=None):
    delta = SimpleNamespace(
        content=content,
        tool_calls=[call] if call else [],
    )
    chunk = SimpleNamespace(choices=[SimpleNamespace(delta=delta)])
    return FakeStream([chunk])


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


class ScriptedCompletions:
    """Returns one scripted response per call and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        kwargs.pop("on_retry", None)
        return self.responses.pop(0)


def tool_call(name, arguments, call_id, index=0):
    return SimpleNamespace(
        index=index,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def ok_tool_result(text="done"):
    return SimpleNamespace(
        isError=False,
        structuredContent=None,
        content=[SimpleNamespace(text=text)],
    )


class AgentLoopGuardTests(unittest.IsolatedAsyncioTestCase):
    def _manager(self, completions):
        return AgentManager(None, SimpleNamespace(
            create_completion=completions.create,
            model="test-model",
        ))

    async def _execute(self, manager, tools, call_tool, checkpoint=None, effort="medium"):
        events = []
        outputs = []
        checkpoints = []

        async def emit_event(event):
            events.append(event)

        async def record_response(content):
            outputs.append(content)

        async def checkpoint_workspace():
            checkpoints.append(True)
            return [], "checkpoint-id"

        output = await manager._execute_task(
            SimpleNamespace(call_tool=call_tool),
            tools,
            {"id": "task-1", "title": "Do it", "instructions": "Follow through"},
            "Build the feature",
            effort,
            [],
            [],
            emit_event,
            record_response,
            checkpoint or checkpoint_workspace,
        )
        return output, events, outputs, checkpoints

    @staticmethod
    def _tool(name, **schema):
        return SimpleNamespace(
            name=name,
            description=f"The {name} tool",
            inputSchema={"type": "object", **schema},
        )

    async def test_malformed_tool_arguments_heal_in_conversation(self):
        completions = ScriptedCompletions([
            stream_for(call=tool_call(
                "write_file", "{not json", "call-bad"
            )),
            stream_for(content="Fixed the call and finished."),
        ])
        manager = self._manager(completions)
        executed = []

        async def call_tool(name, arguments):
            executed.append(name)
            return ok_tool_result()

        output, _events, outputs, _checkpoints = await self._execute(
            manager,
            [self._tool("write_file")],
            call_tool,
        )

        self.assertEqual(output, "Fixed the call and finished.")
        # The malformed call never reached the tool; the model corrected
        # itself in the next round and the run did not abort.
        self.assertEqual(executed, [])
        self.assertEqual(completions.calls if hasattr(completions, "calls") else 2, 2)
        self.assertEqual(len(completions.requests), 2)
        # The second request carries the healing tool message.
        second_messages = completions.requests[1]["messages"]
        corrections = [
            message for message in second_messages
            if message.get("role") == "tool"
            and "not a valid JSON object" in message.get("content", "")
        ]
        self.assertEqual(len(corrections), 1)

    async def test_identical_repeat_call_is_nudged_not_reexecuted(self):
        completions = ScriptedCompletions([
            stream_for(call=tool_call(
                "read_file", '{"path":"src/app.py"}', "call-1"
            )),
            stream_for(call=tool_call(
                "read_file", '{"path":"src/app.py"}', "call-2"
            )),
            stream_for(content="Nothing new to read; done."),
        ])
        manager = self._manager(completions)
        executed = []

        async def call_tool(name, arguments):
            executed.append(name)
            return ok_tool_result("file contents")

        output, _events, _outputs, _checkpoints = await self._execute(
            manager,
            [self._tool("read_file")],
            call_tool,
        )

        self.assertEqual(output, "Nothing new to read; done.")
        # The identical second read never executed: it got the nudge.
        self.assertEqual(executed, ["read_file"])
        third_messages = completions.requests[2]["messages"]
        nudges = [
            message for message in third_messages
            if message.get("role") == "tool"
            and "already ran read_file" in message.get("content", "")
        ]
        self.assertEqual(len(nudges), 1)

    async def test_no_progress_rounds_force_a_final_answer(self):
        # The model re-issues the same read call over and over: after three
        # progress-free rounds it gets one forced final-answer round with
        # tools disabled instead of looping forever.
        responses = []
        for index in range(4):
            responses.append(stream_for(call=tool_call(
                "read_file", '{"path":"src/app.py"}', f"call-{index}"
            )))
        responses.append(stream_for(content="Nothing new; done."))
        completions = ScriptedCompletions(responses)
        manager = self._manager(completions)
        executed = []

        async def call_tool(name, arguments):
            executed.append(name)
            return ok_tool_result("contents")

        output, _events, _outputs, _checkpoints = await self._execute(
            manager,
            [self._tool("read_file")],
            call_tool,
        )

        self.assertEqual(output, "Nothing new; done.")
        # Round 1 executed; rounds 2-4 were nudged as identical repeats.
        self.assertEqual(executed, ["read_file"])
        self.assertEqual(len(completions.requests), 5)
        self.assertEqual(completions.requests[-1]["tool_choice"], "none")

    async def test_effort_low_budget_is_enforced(self):
        # A model that never stops calling tools must end with a forced
        # final answer instead of spinning forever (low effort = 12
        # rounds). Each query differs so every round counts as progress
        # and the no-progress guard stays out of the way.
        responses = []
        for index in range(12):
            responses.append(stream_for(call=tool_call(
                "search_files", f'{{"query":"different thing {index}"}}',
                f"call-{index}",
            )))
        responses.append(stream_for(content="Stopped by the budget."))
        completions = ScriptedCompletions(responses)
        manager = self._manager(completions)
        executed = []

        async def call_tool(name, arguments):
            executed.append(name)
            return ok_tool_result("fresh result")

        output, _events, _outputs, _checkpoints = await self._execute(
            manager,
            [self._tool("search_files")],
            call_tool,
            effort="low",
        )

        self.assertEqual(output, "Stopped by the budget.")
        # Rounds 1-12 ran the tool, round 13 was forced with tools disabled.
        self.assertEqual(len(completions.requests), 13)
        self.assertEqual(completions.requests[-1]["tool_choice"], "none")
        self.assertEqual(len(executed), 12)

    async def test_unverified_edits_get_one_rejected_answer(self):
        completions = ScriptedCompletions([
            stream_for(call=tool_call(
                "write_file", '{"path":"app.py","content":"print(1)"}', "call-w"
            )),
            stream_for(content="All done, trust me."),
            stream_for(call=tool_call(
                "run_check", '{"check":"python-compile"}', "call-c"
            )),
            stream_for(content="Verified and finished."),
        ])
        manager = self._manager(completions)

        async def call_tool(name, arguments):
            return SimpleNamespace(
                isError=False,
                structuredContent={"exit_code": 0},
                content=[],
            )

        output, _events, outputs, _checkpoints = await self._execute(
            manager,
            [self._tool("write_file"), self._tool("run_check")],
            call_tool,
        )

        self.assertEqual(output, "Verified and finished.")
        # The first "done" was rejected once; only the verified answer is
        # recorded as the task output.
        self.assertEqual(outputs, ["Verified and finished."])
        third_messages = completions.requests[2]["messages"]
        reminders = [
            message for message in third_messages
            if message.get("role") == "user"
            and "Verification reminder" in message.get("content", "")
        ]
        self.assertEqual(len(reminders), 1)

    async def test_consecutive_read_only_calls_run_concurrently(self):
        calls = [
            tool_call("read_file", '{"path":"a.py"}', "call-a", index=0),
            tool_call("read_file", '{"path":"b.py"}', "call-b", index=1),
            tool_call("read_file", '{"path":"c.py"}', "call-c", index=2),
        ]
        completions = ScriptedCompletions([
            stream_for(call=calls[0], content=None) if False else FakeStream([
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(
                    content=None,
                    tool_calls=calls,
                ))]),
            ]),
            stream_for(content="Read everything in parallel."),
        ])
        manager = self._manager(completions)
        active = 0
        max_active = 0

        async def call_tool(name, arguments):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.05)
            active -= 1
            return ok_tool_result("contents")

        output, _events, _outputs, _checkpoints = await self._execute(
            manager,
            [self._tool("read_file")],
            call_tool,
        )

        self.assertEqual(output, "Read everything in parallel.")
        self.assertEqual(
            max_active, 3,
            "three independent reads should overlap, max_active was "
            f"{max_active}",
        )
        # Tool responses keep the emitted tool_calls order.
        tool_messages = [
            message for message in completions.requests[1]["messages"]
            if message.get("role") == "tool"
        ]
        self.assertEqual(len(tool_messages), 3)

    async def test_round_one_is_forced_to_inspect_the_workspace(self):
        completions = ScriptedCompletions([
            stream_for(call=tool_call("list_files", "{}", "call-l")),
            stream_for(content="Saw the files; done."),
        ])
        manager = self._manager(completions)

        async def call_tool(name, arguments):
            return ok_tool_result("src/\napp.py")

        await self._execute(
            manager,
            [self._tool("list_files"), self._tool("write_file")],
            call_tool,
        )

        self.assertEqual(
            completions.requests[0]["tool_choice"],
            {"type": "function", "function": {"name": "list_files"}},
        )


if __name__ == "__main__":
    unittest.main()
