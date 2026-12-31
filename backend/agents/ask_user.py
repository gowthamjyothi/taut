"""The ask-user registry: the tool that lets the model pause and ask.

When a prompt is unclear, confusing, or missing a detail, the model calls
``ask_user`` with its question (and optional option pills). The tool
run suspends until the user answers in the chat / agent window — the
answer travels back through this registry and becomes the tool result,
so the model continues with the real answer instead of guessing.

One registry serves both lanes (same process):
* the main chat loop (app.server._chat_stream) — keyed ``chat:{chat_id}``
* the agent task executor (agents.manager._execute_task) — keyed
  ``agent:{agent_id}``

The frontend renders the question card from the ``ask_user`` SSE event
and POSTs the answer to /api/chat/{id}/answer or
/api/agents/{id}/answer, which submits it here.
"""

import asyncio

# How long a tool run waits for the user's answer before giving up (the
# tool then returns an error the model can relay). Long enough to step
# away for a coffee; short enough that a stream never hangs forever.
ASK_USER_TIMEOUT_SECONDS = 15 * 60

# One queue per waiting tool run, keyed by lane+id ("chat:<id>" /
# "agent:<id>").
_PENDING: dict[str, asyncio.Queue] = {}


def register(key: str) -> asyncio.Queue:
    """Register a waiting ask-user run; returns its answer queue."""
    queue: asyncio.Queue = asyncio.Queue()
    _PENDING[key] = queue
    return queue


def unregister(key: str) -> None:
    """Drop a waiting run (finished, timed out, or stream closed)."""
    _PENDING.pop(key, None)


def is_waiting(key: str) -> bool:
    return key in _PENDING


def submit(key: str, answer: str) -> bool:
    """Deliver the user's answer; False when no run is waiting."""
    queue = _PENDING.get(key)
    if queue is None:
        return False
    queue.put_nowait(answer)
    return True


async def wait_for_answer(key: str, timeout: float | None = None):
    """Await the user's answer (or None on timeout). Always unregisters.

    The timeout resolves at call time (not def time) so tests can patch
    ASK_USER_TIMEOUT_SECONDS and get a fast wait."""
    if timeout is None:
        timeout = ASK_USER_TIMEOUT_SECONDS
    queue = _PENDING.get(key)
    if queue is None:
        return None
    try:
        return await asyncio.wait_for(queue.get(), timeout)
    except asyncio.TimeoutError:
        return None
    finally:
        unregister(key)


def parse_question(arguments) -> tuple[str, list[str]]:
    """Pull (question, options) out of a model ask_user call."""
    arguments = arguments if isinstance(arguments, dict) else {}
    question = arguments.get("question")
    question = question.strip() if isinstance(question, str) else ""
    options = [
        option.strip()
        for option in (arguments.get("options") or [])
        if isinstance(option, str) and option.strip()
    ][:5]
    return question, options
