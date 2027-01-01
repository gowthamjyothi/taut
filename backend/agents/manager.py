import asyncio
import base64
import binascii
import difflib
import io
import json
import logging
import os
import posixpath
import re
import shutil
import sys
import tempfile
import time
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from fastapi import HTTPException
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import APIError
from mcp.shared.exceptions import McpError

from agents import ask_user as ask_user_registry
from agents import login_context
from agents.context import (
    AGENT_CONTEXT_WINDOW_TOKENS,
    MAX_TOOL_OUTPUT_CHARS,
    build_execution_context,
    fit_messages_to_budget,
    truncate_text,
)
from agents.browser_service import browser_service
from agents.planner import AgentPlanner, AgentPlanningError
from agents.tool_display import (
    extract_tool_images,
    extract_tool_videos,
    images_from_mcp_content,
    videos_from_mcp_content,
    summarize_tool_args,
    summarize_tool_result,
)
from app.github_app import catalog_plugin_ids
from agents.local_preview import LocalPreviewError, LocalPreviewManager
from agents.storage import WorkspaceStorage, WorkspaceStorageError
from taut_mcp.server.tools.files import resolve_path
from taut_mcp.server.tools.github import (
    GitHubClient,
    parse_repo_spec,
)


VALID_TASK_STATUSES = {
    "pending",
    "active",
    "blocked",
    "cancelled",
    "completed",
}

# --- Agent loop guardrails -------------------------------------------------
# The executor's tool loop used to be a bare `while True` with no ceiling
# ("There is no tool-call ceiling"), so a confused model could spin until
# the context overflowed or the user pressed Stop. These caps keep every
# run bounded: past its budget (or after several rounds with no new
# information) the model gets one forced final-answer round with tools
# disabled. Budgets are sized in wall-clock time: a round averages a
# few seconds (model call plus tool run), so LOW stays under a minute,
# and the default MEDIUM keeps a healthy task working for about two
# to three minutes; HIGH covers slower browser-heavy work beyond that.
AGENT_ROUND_BUDGETS = {"low": 12, "medium": 36, "high": 60}
AGENT_MAX_NO_PROGRESS_ROUNDS = 3
AGENT_MAX_CONSECUTIVE_TOOL_FAILURES = 5
AGENT_MIN_CHECKPOINT_INTERVAL_SECONDS = 20.0
# Tools that mutate the workspace: they arm the verification gate and the
# throttled workspace checkpoint.
AGENT_MUTATING_TOOLS = {
    "write_file",
    "write_file_bytes",
    "write_selected",
    "apply_patch",
    "delete_file",
    "github_pull",
    "github_push",
}
# Idempotent inspection tools: a round that emits several of them runs
# them concurrently instead of one at a time. Mutating tools (and anything
# not listed here, such as browser or plugin tools) keep strict order.
# The read-only Google tools join the batch: a round that searches Gmail
# and lists the calendar at once runs both calls together, while the
# mutating ones (gmail_send, tasks_create, calendar_create_event, ...) run
# strictly ordered by not being listed here.
AGENT_READ_ONLY_TOOLS = {
    "read_file",
    "read_selected",
    "search_files",
    "list_files",
    "report_progress",
    "github_status",
    "run_check",
    "gmail_search",
    "gmail_read",
    "tasks_list",
    "calendar_list_events",
}

# Plugin ids the agent window can enable per agent; they gate which optional
# MCP tools (for example web_search / web_read) are registered for the run.
# Derived from the plugin catalog so a new plugin needs no manager changes.
AGENT_PLUGIN_IDS = catalog_plugin_ids()
BACKEND_DIR = Path(__file__).resolve().parents[1]
WORKSPACES_DIR = BACKEND_DIR / "workspaces"
PREVIEW_IDLE_TIMEOUT_SECONDS = 10 * 60

# --- Browser agent (QA loop over the shared Chromium preview browser) ---
# A separate LLM lane with its own system prompt: it drives the running
# preview with the browser tools, reports the loopholes it finds, and ends
# with a FIX PROMPT the coding agent can execute. The browser agent never
# edits the workspace itself.
BROWSER_AGENT_SCAN_PROMPT = (
    "Find the loopholes in this preview. Exercise the page with the browser "
    "tools: read elements, click the main controls, fill and submit any "
    "forms, scroll through the whole page, and check the browser console "
    "errors. Then report what is broken and end with the FIX PROMPT line."
)
BROWSER_AGENT_MAX_HISTORY = 12
_FIX_PROMPT_RE = re.compile(r"(?im)^[^\S\n]*fix\s*prompt\s*:\s*(.+)$")


def _browser_agent_system_prompt(effort: str, preview_url: str) -> str:
    return (
        "You are TAUT's browser agent, a QA specialist separate from the "
        "coding agent. You drive a real Chromium browser tab that is already "
        f"showing this project's running preview at {preview_url}. "
        "Your tools: browser_read_elements lists the visible elements with "
        "their CSS selectors, browser_click clicks by selector, browser_fill "
        "types into inputs, browser_scroll scrolls by offsets or to the top "
        "or bottom, browser_navigate moves within the preview origin only, "
        "browser_inspect reads the page title, URL, and text, "
        "browser_console_errors returns JavaScript errors, and "
        "browser_screenshot captures the page. Use them to actually exercise "
        "the page: never guess how it behaves and never claim a check you "
        "did not run. You are an observer — do not try to use file tools or "
        "edit the project; you report findings for the coding agent to fix. "
        "Your default mission is to find loopholes: broken or dead controls, "
        "JavaScript console errors, missing or duplicated content, layout "
        "breakage, unhandled empty or error states, and obvious client-side "
        "mistakes visible in the page. Explore systematically: read the "
        "elements, click through the main flows, fill and submit forms, "
        "scroll the whole page, then read the console errors. "
        "When you finish, answer with: (1) two to four sentences on what you "
        "checked and the overall verdict; (2) a numbered list of concrete "
        "issues with evidence such as the selector, console error, or "
        "observed behavior; (3) a final line that starts exactly with "
        "FIX PROMPT: followed by one self-contained prompt the coding agent "
        "can execute to fix every issue found. If nothing is broken, say so "
        "plainly and end with FIX PROMPT: none. "
        f"The requested reasoning effort is {effort}; respect it. Keep the "
        "answer concise and user-facing."
    )


_BROWSER_TOOL_STATUS = {
    "browser_read_elements": "Reading the preview page elements...",
    "browser_click": "Clicking a preview element...",
    "browser_fill": "Typing into a preview input...",
    "browser_scroll": "Scrolling the preview page...",
    "browser_navigate": "Navigating the preview...",
    "browser_inspect": "Reading the preview page...",
    "browser_console_errors": "Reading the browser console errors...",
    "browser_screenshot": "Capturing a preview screenshot...",
}


def _browser_tool_status(tool_name: str) -> str:
    return _BROWSER_TOOL_STATUS.get(tool_name, f"Using {tool_name}...")


def _browser_tool_target(arguments: dict) -> str:
    for key in ("selector", "url", "to", "value"):
        value = arguments.get(key)
        if isinstance(value, str) and value:
            return truncate_text(value, 160)
    return ""


def _max_local_workspaces() -> int:
    """Local workspace cache cap (least-recently-used are evicted beyond it)."""
    try:
        return max(1, int(os.getenv("TAUT_MAX_LOCAL_WORKSPACES", "5")))
    except (TypeError, ValueError):
        return 5


MAX_LOCAL_WORKSPACES = _max_local_workspaces()
logger = logging.getLogger(__name__)


class AgentWorkflowError(RuntimeError):
    pass


class PreviewUnavailableError(AgentWorkflowError):
    pass


class AgentManager:
    def __init__(self, db, llm):
        self.db = db
        self.llm = llm
        self.planner = AgentPlanner(llm)
        self.workspace_storage = WorkspaceStorage(db)
        self.local_previews = LocalPreviewManager()
        self._agent_locks: dict[str, asyncio.Lock] = {}
        self._active_runs: dict[str, asyncio.Task] = {}
        self._preview_activity: dict[str, float] = {}
        self._preview_idle_tasks: dict[str, asyncio.Task] = {}
        # Chat-window browser agent lane: one run per chat at a time.
        self._chat_browser_locks: dict[str, asyncio.Lock] = {}
        self._chat_browser_runs: dict[str, asyncio.Task] = {}

    def sweep_local_workspaces(self) -> list[str]:
        """Startup cleanup: keep only the newest local workspaces.

        Called once when the server boots; at that point no runs or
        previews are active, so the least-recently-used directories beyond
        the cap are simply dropped (their checkpoints live in Supabase).
        """
        return self._evict_stale_local_workspaces()

    def _workspace_path(self, agent_id: str, *, create: bool = True):
        if not isinstance(agent_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,128}",
            agent_id,
        ):
            raise AgentWorkflowError("Agent ID is invalid for a local workspace")
        root = WORKSPACES_DIR.resolve()
        root.mkdir(parents=True, exist_ok=True)
        workspace = root / agent_id
        if not workspace.resolve().is_relative_to(root):
            raise AgentWorkflowError("Agent workspace path is outside the workspace root")
        if create:
            workspace.mkdir(parents=True, exist_ok=True)
            self._touch_local_workspace(workspace)
            self._evict_stale_local_workspaces(keep=agent_id)
        return workspace

    @staticmethod
    def _touch_local_workspace(workspace: Path):
        """Mark a workspace as most recently used (directory mtime)."""
        try:
            os.utime(workspace, None)
        except OSError:
            pass

    def _protected_workspace_agents(self) -> set[str]:
        """Agents whose local workspace is in use and must not be evicted."""
        protected = {
            agent_id
            for agent_id, lock in self._agent_locks.items()
            if lock.locked()
        }
        protected.update(
            agent_id
            for agent_id, task in self._active_runs.items()
            if task is not None and not task.done()
        )
        protected.update(self.local_previews.active_agent_ids())
        return protected

    def _evict_lru_workspaces(
        self,
        *,
        limit: int,
        keep: str | None = None,
        only_agent_ids: set[str] | None = None,
    ) -> list[str]:
        """Evict least-recently-used local workspaces beyond the limit.

        Local workspaces are only a cache: every checkpoint lives in
        Supabase and any evicted agent's workspace is restored from it on
        the next use, so eviction never loses work. Workspaces of running
        agents, in-flight operations, and live local previews are kept.
        """
        try:
            entries = [
                entry
                for entry in WORKSPACES_DIR.iterdir()
                if entry.is_dir()
                and (only_agent_ids is None or entry.name in only_agent_ids)
            ]
        except OSError:
            return []
        protected = self._protected_workspace_agents()
        if keep is not None:
            protected.add(keep)
        excess = len(entries) - limit
        if excess <= 0:
            return []

        def used_at(entry: Path) -> float:
            try:
                return entry.stat().st_mtime
            except OSError:
                return 0.0

        evicted = []
        for entry in sorted(
            (entry for entry in entries if entry.name not in protected),
            key=used_at,
        ):
            if excess <= 0:
                break
            try:
                shutil.rmtree(entry)
            except OSError as exc:
                logger.warning(
                    "Could not evict stale workspace %s: %s", entry.name, exc
                )
                continue
            evicted.append(entry.name)
            excess -= 1
        if evicted:
            logger.info("Evicted stale agent workspaces: %s", ", ".join(evicted))
        return evicted

    def _evict_stale_local_workspaces(self, keep: str | None = None) -> list[str]:
        """Keep the newest MAX_LOCAL_WORKSPACES local workspaces on disk."""
        return self._evict_lru_workspaces(limit=MAX_LOCAL_WORKSPACES, keep=keep)

    def _owned_agent_ids(self, email: str) -> set[str]:
        """Agent ids belonging to this user's email."""
        result = (
            self.db.table("taut_projects")
            .select("id")
            .eq("email", email)
            .execute()
        )
        return {row["id"] for row in (result.data or []) if row.get("id")}

    def list_local_workspaces(self, email: str):
        """Local workspace cache entries owned by this user."""
        owned = self._owned_agent_ids(email)
        protected = self._protected_workspace_agents()
        try:
            entries = [
                entry
                for entry in WORKSPACES_DIR.iterdir()
                if entry.is_dir() and entry.name in owned
            ]
        except OSError:
            entries = []
        workspaces = []
        for entry in entries:
            try:
                stat = entry.stat()
            except OSError:
                continue
            workspaces.append(
                {
                    "agent_id": entry.name,
                    "bytes": self._workspace_bytes(entry),
                    "last_used": datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(),
                    "protected": entry.name in protected,
                }
            )
        workspaces.sort(key=lambda item: item["last_used"], reverse=True)
        return {
            "max_local": MAX_LOCAL_WORKSPACES,
            "workspaces": workspaces,
        }

    def prune_local_workspaces(self, email: str, max_workspaces: int | None = None):
        """Evict this user's least-recently-used local workspaces.

        Keeps the newest `max_workspaces` (the instance-wide default when
        None, everything unused when 0); protected workspaces are never
        evicted. Evicted workspaces are restored from their Supabase
        checkpoint on the agent's next run.
        """
        limit = (
            MAX_LOCAL_WORKSPACES
            if max_workspaces is None
            else max(0, int(max_workspaces))
        )
        owned = self._owned_agent_ids(email)
        evicted = self._evict_lru_workspaces(
            limit=limit,
            only_agent_ids=owned,
        )
        try:
            remaining = sum(
                1
                for entry in WORKSPACES_DIR.iterdir()
                if entry.is_dir() and entry.name in owned
            )
        except OSError:
            remaining = 0
        return {
            "evicted": evicted,
            "remaining": remaining,
            "max_local": limit,
        }

    @staticmethod
    def _workspace_bytes(entry: Path) -> int:
        total = 0
        for path in entry.rglob("*"):
            try:
                if path.is_file():
                    total += path.stat().st_size
            except OSError:
                continue
        return total

    def _clear_local_workspace(self, agent_id: str):
        workspace = self._workspace_path(agent_id, create=False)
        if not workspace.exists():
            return
        try:
            shutil.rmtree(workspace)
        except OSError as exc:
            raise AgentWorkflowError(
                f"Workspace was saved to Supabase but could not be cleared: {exc}"
            ) from exc

    def _agent_lock(self, agent_id: str):
        if agent_id not in self._agent_locks:
            self._agent_locks[agent_id] = asyncio.Lock()
        return self._agent_locks[agent_id]

    def _is_agent_running(self, agent_id: str):
        task = self._active_runs.get(agent_id)
        return task is not None and not task.done()

    def _claim_active_run(self, agent_id: str):
        task = asyncio.current_task()
        if task is None:
            raise AgentWorkflowError("Agent execution has no active task")
        existing = self._active_runs.get(agent_id)
        if existing is not None and not existing.done():
            raise AgentWorkflowError("An operation is already running for this agent")
        self._active_runs[agent_id] = task
        return task

    @staticmethod
    def _mcp_environment():
        allowed = {
            "appdata",
            "comspec",
            "homedrive",
            "homepath",
            "home",
            "localappdata",
            "path",
            "pathext",
            "programfiles",
            "programfiles(x86)",
            "systemroot",
            "temp",
            "tmp",
            "userprofile",
        }
        return {
            key: value
            for key, value in os.environ.items()
            if key.casefold() in allowed
        }

    @staticmethod
    def _agent_plugins(responses: dict):
        """Known plugin ids enabled for this agent, deduplicated and sorted."""
        stored = responses.get("plugins")
        if not isinstance(stored, list):
            return []
        return sorted(
            {
                plugin_id
                for plugin_id in stored
                if isinstance(plugin_id, str) and plugin_id in AGENT_PLUGIN_IDS
            }
        )

    @staticmethod
    def _redact_mcp_stderr(output: str):
        redacted = output
        for key, value in os.environ.items():
            if (
                value
                and len(value) >= 6
                and any(
                    marker in key.casefold()
                    for marker in ("key", "token", "secret", "password")
                )
            ):
                redacted = redacted.replace(value, "[REDACTED]")
        return redacted[-4000:]

    @staticmethod
    def _summarize_mcp_stderr(output: str):
        markers = (
            "SandboxApiError:",
            "RuntimeError:",
            "ValueError:",
            "ModuleNotFoundError:",
            "ImportError:",
        )
        for line in reversed(output.splitlines()):
            for marker in markers:
                if marker in line:
                    return line.split(marker, 1)[1].strip()
        return ""

    def _get_project(self, agent_id: str, email: str):
        result = (
            self.db.table("taut_projects")
            .select("id, title, todos, responses")
            .eq("id", agent_id)
            .eq("email", email)
            .limit(1)
            .execute()
        )
        if not result.data:
            raise HTTPException(status_code=404, detail="Agent not found")
        return result.data[0]

    @staticmethod
    def _load_todos(project):
        raw_todos = project.get("todos")
        if raw_todos in (None, ""):
            return []
        try:
            todos = json.loads(raw_todos) if isinstance(raw_todos, str) else raw_todos
        except json.JSONDecodeError as exc:
            raise AgentWorkflowError("Stored agent todos are not valid JSON") from exc
        if not isinstance(todos, list):
            raise AgentWorkflowError("Stored agent todos must be a JSON array")

        for task in todos:
            if (
                not isinstance(task, dict)
                or not isinstance(task.get("id"), str)
                or not isinstance(task.get("title"), str)
                or not isinstance(task.get("instructions"), str)
                or task.get("status") not in VALID_TASK_STATUSES
            ):
                raise AgentWorkflowError("Stored agent todo has an invalid shape or status")
        return todos

    @staticmethod
    def _is_resume_prompt(user_prompt: str):
        normalized = re.sub(
            r"[^a-z0-9 ]+",
            " ",
            user_prompt.strip().casefold(),
        )
        normalized = " ".join(normalized.split())
        resume_phrases = {
            "continue",
            "continue the plan",
            "continue the saved plan",
            "continue where you left off",
            "continue from where we stopped",
            "continue tasks",
            "continue the tasks",
            "continue the unfinished tasks",
            "resume",
            "resume the plan",
            "resume the saved plan",
            "resume tasks",
            "resume the tasks",
            "finish",
            "finish the task",
            "finish the tasks",
            "finish tasks",
            "finish the work",
            "finish the remaining tasks",
            "complete the remaining tasks",
            "complete the task",
            "complete the tasks",
            "complete tasks",
            "complete and continue",
            "retry the remaining tasks",
        }
        return normalized in resume_phrases or (
            len(normalized.split()) <= 5
            and bool(difflib.get_close_matches(
                normalized,
                resume_phrases,
                n=1,
                cutoff=0.82,
            ))
        )

    @staticmethod
    def _request_needs_planning(user_prompt: str):
        prompt = user_prompt.casefold()
        complex_signals = (
            "backend",
            "dashboard",
            "api",
            "endpoint",
            "database",
            "authentication",
            "authorization",
            "full stack",
            "full-stack",
            "multi-page",
            "multiple pages",
            "integration",
            "integrate",
            "real-time",
            "realtime",
            "websocket",
            "deployment",
            "deploy",
            "payment",
            "workflow",
            "architecture",
            "supabase",
            "oauth",
        )
        return (
            any(
                re.search(rf"\b{re.escape(signal)}\b", prompt)
                for signal in complex_signals
            )
            or len(user_prompt) > 320
            or len(user_prompt.splitlines()) > 2
            or len(re.findall(r"\b(?:and|also|plus)\b", prompt)) >= 3
            or prompt.count(".html") > 1
            or prompt.count(".py") > 1
        )

    @staticmethod
    def _last_user_request(messages, fallback: str):
        for message in reversed(messages):
            content = message.get("content")
            if (
                message.get("role") == "user"
                and isinstance(content, str)
                and not AgentManager._is_resume_prompt(content)
            ):
                return content
        return fallback

    @staticmethod
    def _matching_saved_plan(todos, user_prompt: str, history: list[dict]):
        unfinished = [
            task for task in todos
            if task["status"] in {"pending", "blocked", "cancelled", "active"}
        ]
        matching = [
            task for task in unfinished
            if task.get("source_prompt") == user_prompt
        ]
        if matching:
            return [
                task for task in unfinished
                if task.get("source_prompt") == user_prompt
                or not task.get("source_prompt")
            ]
        if (
            unfinished
            and any(not task.get("source_prompt") for task in unfinished)
            and AgentManager._last_user_request(history, "") == user_prompt
        ):
            return unfinished
        return []

    @staticmethod
    def _make_quick_task(user_prompt: str):
        title = user_prompt.strip().splitlines()[0]
        title = truncate_text(title, 80)
        return {
            "id": str(uuid4()),
            "title": title or "Complete the requested change",
            "instructions": user_prompt.strip(),
            "source_prompt": user_prompt.strip(),
            "status": "pending",
        }

    @staticmethod
    def _task_title_key(title: str):
        return " ".join(re.findall(r"[a-z0-9]+", title.casefold()))

    @staticmethod
    def _load_responses(project):
        responses = project.get("responses")
        if responses is None or responses == []:
            return {
                "messages": [],
                "task_outputs": {},
                "events": [],
                "selected_files": [],
                "plugins": [],
                "workspace_snapshot": None,
                "preview": None,
            }
        if not isinstance(responses, dict):
            raise AgentWorkflowError("Stored agent responses must be a JSON object")

        normalized = {
            **responses,
            "messages": responses.get("messages", []),
            "task_outputs": responses.get("task_outputs", {}),
            "events": responses.get("events", []),
            "selected_files": responses.get("selected_files", []),
            "plugins": responses.get("plugins", []),
            "workspace_snapshot": responses.get("workspace_snapshot"),
            "preview": responses.get("preview"),
        }
        if (
            not isinstance(normalized["messages"], list)
            or not isinstance(normalized["task_outputs"], dict)
            or not isinstance(normalized["events"], list)
            or not isinstance(normalized["selected_files"], list)
            or not all(isinstance(path, str) for path in normalized["selected_files"])
        ):
            raise AgentWorkflowError("Stored agent response history has an invalid shape")
        return normalized

    def _save_state(self, agent_id: str, email: str, todos: list, responses: dict):
        result = (
            self.db.table("taut_projects")
            .update({
                "todos": json.dumps(todos, ensure_ascii=False),
                "responses": responses,
            })
            .eq("id", agent_id)
            .eq("email", email)
            .select("id")
            .execute()
        )
        if not result.data:
            raise HTTPException(status_code=404, detail="Agent not found")

    def _record_token_usage(self, agent_id: str, email: str, usage) -> None:
        """Best-effort bump of taut_projects.active_tokens for the dashboard.

        Never raises: a usage counter must not break an agent run, so any
        storage failure is only logged.
        """
        total = getattr(usage, "total_tokens", None)
        if not total:
            total = (
                getattr(usage, "prompt_tokens", None) or 0
            ) + (getattr(usage, "completion_tokens", None) or 0)
        try:
            total = int(total or 0)
        except (TypeError, ValueError):
            return
        if total <= 0:
            return
        try:
            current_row = (
                self.db.table("taut_projects")
                .select("active_tokens")
                .eq("id", agent_id)
                .eq("email", email)
                .limit(1)
                .execute()
            )
            current = 0
            if current_row.data:
                try:
                    current = int(current_row.data[0].get("active_tokens") or 0)
                except (TypeError, ValueError):
                    current = 0
            (
                self.db.table("taut_projects")
                .update({"active_tokens": current + total})
                .eq("id", agent_id)
                .eq("email", email)
                .execute()
            )
        except Exception:
            logger.warning(
                "Could not update active tokens for agent '%s'",
                agent_id,
                exc_info=True,
            )

    def _token_usage_recorder(self, agent_id: str, email: str):
        """Async callback that records LLM usage without blocking the loop."""
        async def record(usage):
            if usage is None:
                return
            await asyncio.to_thread(
                self._record_token_usage,
                agent_id,
                email,
                usage,
            )
        return record

    @staticmethod
    def _append_event(responses: dict, event_type: str, payload: dict):
        responses["events"].append({
            "type": event_type,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
        })

    @staticmethod
    def _github_connection(responses: dict):
        connection = responses.get("github")
        if not isinstance(connection, dict):
            return None
        repo = connection.get("repo")
        branch = connection.get("branch")
        token = connection.get("token")
        if not isinstance(repo, str) or not repo:
            return None
        if not isinstance(branch, str) or not branch:
            return None
        if not isinstance(token, str) or not token:
            return None
        return {"repo": repo, "branch": branch, "token": token}

    @staticmethod
    def _github_public_connection(responses: dict):
        connection = responses.get("github")
        if not isinstance(connection, dict):
            return None
        return {
            key: connection.get(key)
            for key in (
                "repo",
                "branch",
                "default_branch",
                "connected_at",
                "last_pull",
                "last_push",
            )
        }

    def _google_connection_env(self, email: str | None, enabled: bool) -> dict[str, str]:
        """TAUT_GOOGLE_* env vars for the MCP subprocess, or {} when this
        run must not carry the Google connection.

        The Google plugin is per agent, but the account it unlocks is the
        signed-in user's stored connection (taut_google_accounts) — the
        same row the chat's Google lane uses. All four gates must pass:
        the plugin is enabled, this login may use the stored connection
        (a Google sign-in inside a request; a provider-less background
        run falls back to the stored consent), the app has a Google
        OAuth client configured, and the account actually has a refresh
        token. Any failure returns an empty env, and the MCP server then
        registers no Google tools for the run.
        """
        if not enabled or not email:
            return {}
        if not login_context.google_connection_allowed():
            return {}
        client_id = (os.getenv("google_client_id") or "").strip()
        client_secret = (os.getenv("google_client_secret") or "").strip()
        if not client_id or not client_secret:
            return {}
        try:
            result = (
                self.db.table("taut_google_accounts")
                .select("refresh_token")
                .eq("email", email)
                .limit(1)
                .execute()
            )
        except Exception:
            # The table (or database) may be unavailable; the Google
            # tools simply stay out of this run.
            return {}
        rows = getattr(result, "data", None) or []
        refresh_token = (
            rows[0].get("refresh_token")
            if rows and isinstance(rows[0], dict)
            else None
        )
        if not refresh_token:
            return {}
        return {
            "TAUT_GOOGLE_CLIENT_ID": client_id,
            "TAUT_GOOGLE_CLIENT_SECRET": client_secret,
            "TAUT_GOOGLE_REFRESH_TOKEN": refresh_token,
            "TAUT_GOOGLE_ACCOUNT_EMAIL": email,
        }

    @asynccontextmanager
    async def _mcp_session(
        self,
        agent_id: str,
        responses: dict | None = None,
        browser_preview_url: str | None = None,
        restore_workspace: bool = True,
        email: str | None = None,
    ):
        responses = responses if responses is not None else {}
        workspace_path = self._workspace_path(agent_id)
        if restore_workspace:
            await self._restore_local_workspace(agent_id, responses)
        github_connection = self._github_connection(responses)
        web_enabled = "web" in self._agent_plugins(responses)
        # The Google tools (Gmail, Tasks, Calendar) run inside the coding
        # agent's MCP subprocess when the agent has the google plugin
        # enabled and the signed-in user may use the stored Google
        # connection (a Google sign-in, or a request-free background
        # run). The same tools also serve the main chat and the agent
        # window's Browser-tab lane; the browser agent itself filters
        # its tool list down to browser_* tools, so the extra
        # registrations never reach the QA model.
        google_env = self._google_connection_env(
            email, "google" in self._agent_plugins(responses)
        )
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "taut_mcp.server.server"],
            env={
                **self._mcp_environment(),
                "TAUT_PROJECT_ID": agent_id,
                "TAUT_WORKSPACE_PATH": str(workspace_path),
                "TAUT_SELECTED_FILES": json.dumps(
                    responses.get("selected_files", [])
                ),
                "TAUT_WEB_ENABLED": str(web_enabled).lower(),
                "TAUT_BROWSER_ENABLED": str(browser_preview_url is not None).lower(),
                "TAUT_BROWSER_PREVIEW_URL": browser_preview_url or "",
                # The shared Chromium daemon: whenever it is up, the agent
                # gets the full browser tool set (preview QA plus internet
                # browsing, search, and Gmail) on this same browser.
                **browser_service.connection_env(),
                **google_env,
                **(
                    {
                        "TAUT_GITHUB_REPO": github_connection["repo"],
                        "TAUT_GITHUB_BRANCH": github_connection["branch"],
                        "TAUT_GITHUB_TOKEN": github_connection["token"],
                    }
                    if github_connection
                    else {}
                ),
            },
            cwd=str(BACKEND_DIR),
        )
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stderr_capture:
            session_error = None
            try:
                async with stdio_client(
                    server_params,
                    errlog=stderr_capture,
                ) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        try:
                            yield session
                        except Exception as exc:
                            session_error = exc
                            raise
            except ExceptionGroup as exc:
                if session_error is not None:
                    raise session_error from exc
                details = []

                def collect_errors(group):
                    for error in group.exceptions:
                        if isinstance(error, ExceptionGroup):
                            collect_errors(error)
                        else:
                            details.append(
                                f"{type(error).__name__}: {error}"
                            )

                collect_errors(exc)
                detail = "; ".join(message for message in details if message)
                stderr_capture.flush()
                stderr_capture.seek(0)
                child_stderr = self._redact_mcp_stderr(
                    stderr_capture.read()
                ).strip()
                if child_stderr:
                    logger.error(
                        "MCP server startup output for agent %s:\n%s",
                        agent_id,
                        child_stderr,
                    )
                    startup_error = self._summarize_mcp_stderr(child_stderr)
                    detail = "; ".join(
                        part for part in (detail, startup_error) if part
                    )
                message = "MCP server session failed"
                if detail:
                    message = f"{message}: {detail}"
                raise AgentWorkflowError(message) from exc

    @staticmethod
    async def _list_workspace(session):
        result = await session.call_tool(
            "list_files",
            arguments={"path": ".", "recursive": True},
        )
        if result.isError:
            messages = [
                item.text for item in result.content
                if getattr(item, "text", None)
            ]
            detail = "\n".join(messages)
            message = "Could not list files in the agent workspace"
            if detail:
                message = f"{message}: {detail}"
            raise AgentWorkflowError(message)

        structured = result.structuredContent
        if isinstance(structured, dict):
            files = structured.get("result")
        else:
            files = structured
        if not isinstance(files, list) or not all(isinstance(path, str) for path in files):
            raise AgentWorkflowError("MCP returned an invalid workspace file listing")
        return files

    async def _detect_preview_command(self, session, workspace_files):
        files = set(workspace_files)
        manifests = [
            path
            for path in ("package.json", "frontend/package.json")
            if path in files
        ]
        for manifest_path in manifests:
            result = await session.call_tool(
                "read_file",
                arguments={"path": manifest_path},
            )
            try:
                package = json.loads(self._tool_value(result))
            except json.JSONDecodeError as exc:
                raise AgentWorkflowError(
                    f"Could not auto-start preview: {manifest_path} is invalid JSON"
                ) from exc
            scripts = package.get("scripts", {}) if isinstance(package, dict) else {}
            if not isinstance(scripts, dict):
                raise AgentWorkflowError(
                    f"Could not auto-start preview: {manifest_path} has invalid scripts"
                )

            package_directory = posixpath.dirname(manifest_path)
            npm_prefix = ["--prefix", package_directory] if package_directory else []
            dependencies = {}
            if isinstance(package, dict):
                for field in ("dependencies", "devDependencies"):
                    section = package.get(field, {})
                    if isinstance(section, dict):
                        dependencies.update(section)

            if "dev" in scripts:
                if "next" in dependencies:
                    port_args = ["--hostname", "{host}", "--port", "{port}"]
                else:
                    port_args = ["--host", "{host}", "--port", "{port}"]
                command = [
                    "npm",
                    *npm_prefix,
                    "run",
                    "dev",
                    "--",
                    *port_args,
                ]
            elif "start" in scripts:
                command = ["npm", *npm_prefix, "run", "start"]
            else:
                continue

            lockfile_path = posixpath.join(package_directory, "package-lock.json")
            install_command = [
                "npm",
                *npm_prefix,
                "ci" if lockfile_path in files else "install",
                "--no-audit",
                "--no-fund",
            ]
            return {
                "command": command,
                "install_command": install_command,
                "cwd": "/workspace",
            }

        for entry_point in (
            "main.py",
            "backend/main.py",
            "app/main.py",
            "src/main.py",
        ):
            if entry_point not in files:
                continue
            result = await session.call_tool(
                "read_file",
                arguments={"path": entry_point},
            )
            source = self._tool_value(result)
            if not isinstance(source, str):
                continue
            app_match = re.search(
                r"(?m)^\s*([A-Za-z_]\w*)\s*=\s*FastAPI\s*\(",
                source,
            )
            if not app_match or not re.search(
                r"\b(?:from\s+fastapi\s+import|import\s+fastapi\b)",
                source,
            ):
                continue
            app_directory = posixpath.dirname(entry_point)
            module = posixpath.splitext(posixpath.basename(entry_point))[0]
            return {
                "command": [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    f"{module}:{app_match.group(1)}",
                    "--host",
                    "{host}",
                    "--port",
                    "{port}",
                ],
                "install_command": None,
                "cwd": (
                    f"/workspace/{app_directory}"
                    if app_directory
                    else "/workspace"
                ),
            }

        static_directory = (
            "frontend"
            if "frontend/index.html" in files
            else ""
            if "index.html" in files
            else None
        )
        if static_directory is not None:
            command = ["python", "-m", "http.server", "{port}", "--bind", "{host}"]
            if static_directory:
                command.extend(["--directory", static_directory])
            return {
                "command": command,
                "install_command": None,
                "cwd": "/workspace",
            }
        return None

    @staticmethod
    def _tool_value(result):
        if result.isError:
            messages = [
                item.text for item in result.content
                if getattr(item, "text", None)
            ]
            raise AgentWorkflowError(
                "\n".join(messages) or "MCP file operation failed"
            )
        structured = result.structuredContent
        if isinstance(structured, dict) and "result" in structured:
            return structured["result"]
        if structured is not None:
            return structured
        return "\n".join(
            item.text for item in result.content
            if getattr(item, "text", None)
        )

    async def _workspace_contents(self, session):
        files = await self._list_workspace(session)
        contents = {}
        for path in files:
            if path.endswith("/"):
                continue
            result = await session.call_tool(
                "read_file_bytes",
                arguments={"path": path},
            )
            encoded = self._tool_value(result)
            if not isinstance(encoded, str):
                raise AgentWorkflowError(f"MCP returned invalid content for '{path}'")
            try:
                contents[path] = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise AgentWorkflowError(f"MCP returned invalid bytes for '{path}'") from exc
        return contents

    async def _restore_local_workspace(self, agent_id: str, responses: dict):
        try:
            return await self.workspace_storage.restore_local(
                self._workspace_path(agent_id),
                agent_id,
                responses.get("workspace_snapshot"),
            )
        except (WorkspaceStorageError, OSError) as exc:
            raise AgentWorkflowError(f"Could not restore agent workspace: {exc}") from exc

    async def _checkpoint_and_clear_workspace(self, agent_id: str, email: str):
        project = self._get_project(agent_id, email)
        todos = self._load_todos(project)
        responses = self._load_responses(project)
        if responses.get("preview"):
            return None

        workspace = self._workspace_path(agent_id, create=False)
        if not workspace.exists():
            return None
        async with self._mcp_session(
            agent_id,
            responses,
            restore_workspace=False,
            email=email,
        ) as session:
            try:
                checkpoint, files = await self._checkpoint_workspace(
                    session,
                    agent_id,
                    email,
                    todos,
                    responses,
                )
            except (AgentWorkflowError, WorkspaceStorageError) as exc:
                # Supabase Storage sits behind a WAF that sometimes rejects
                # an upload with an HTML block page. The work still lives in
                # the local workspace, so keep it on disk (do not clear) and
                # let the next checkpoint retry instead of failing the run.
                logger.warning(
                    "Workspace checkpoint failed for agent %s; keeping the "
                    "local workspace: %s",
                    agent_id,
                    exc,
                )
                return None
        self._clear_local_workspace(agent_id)
        return {"checkpoint": checkpoint, "files": files}

    async def _checkpoint_workspace(
        self,
        session,
        agent_id: str,
        email: str,
        todos: list,
        responses: dict,
    ):
        contents = await self._workspace_contents(session)
        try:
            checkpoint = await self.workspace_storage.create_checkpoint(
                agent_id,
                contents,
                responses.get("workspace_snapshot"),
            )
            files = await self.workspace_storage.list_files(agent_id, checkpoint)
        except WorkspaceStorageError as exc:
            raise AgentWorkflowError(f"Could not persist agent workspace: {exc}") from exc
        responses["workspace_snapshot"] = checkpoint
        self._append_event(
            responses,
            "workspace_checkpoint",
            checkpoint,
        )
        self._save_state(agent_id, email, todos, responses)
        return checkpoint, files

    async def _checkpoint_workspace_safe(
        self,
        session,
        agent_id: str,
        email: str,
        todos: list,
        responses: dict,
        emit_event=None,
    ):
        """Checkpoint the workspace without ever aborting the agent loop.

        Supabase Storage sits behind a WAF that sometimes rejects an upload
        with an HTML block page (Cloudflare 403). The agent's work still
        lives in the local workspace, so a persistence failure must not
        stop the run: report it, keep the previous snapshot, and let the
        next checkpoint retry the upload.

        Returns ``(files, checkpoint)``. ``checkpoint`` is None when nothing
        new was persisted; ``responses['workspace_snapshot']`` keeps the
        previous snapshot in that case.
        """
        try:
            checkpoint, files = await self._checkpoint_workspace(
                session, agent_id, email, todos, responses
            )
            return files, checkpoint
        except (AgentWorkflowError, WorkspaceStorageError) as exc:
            logger.warning(
                "Workspace checkpoint failed for agent %s; keeping the "
                "local workspace and continuing the run: %s",
                agent_id,
                exc,
            )
            if emit_event is not None:
                await emit_event(
                    {
                        "type": "workspace_checkpoint_failed",
                        "error": truncate_text(str(exc), MAX_TOOL_OUTPUT_CHARS),
                    }
                )
            try:
                files = [
                    path
                    for path in await self._list_workspace(session)
                    if not path.endswith("/")
                ]
            except (AgentWorkflowError, McpError):
                files = []
            return files, None

    @staticmethod
    def _tool_text(result):
        if result.isError:
            messages = [
                item.text for item in result.content
                if getattr(item, "text", None)
            ]
            text = "\n".join(messages) or "MCP tool reported an unspecified error"
            return truncate_text(f"Tool error: {text}", MAX_TOOL_OUTPUT_CHARS)
        if result.structuredContent is not None:
            text = json.dumps(result.structuredContent, ensure_ascii=False)
        else:
            text = "\n".join(
                item.text for item in result.content
                if getattr(item, "text", None)
            )
        return truncate_text(text, MAX_TOOL_OUTPUT_CHARS)

    async def _execute_task(
        self,
        session,
        tools,
        task,
        user_prompt,
        effort,
        previous_outputs,
        conversation_history,
        emit_event,
        record_response,
        checkpoint_workspace,
        plan_state=None,
        github_connection=None,
        record_token_usage=None,
        ask_user_key=None,
    ):
        github_guidance = ""
        if github_connection:
            github_guidance = (
                " GitHub plugin: this workspace is connected to the GitHub "
                f"repository {github_connection['repo']} on branch "
                f"{github_connection['branch']}. Use github_status to inspect the "
                "connection, github_pull to re-download repository files when the "
                "workspace is empty or stale, and github_push with a clear "
                "commit_message to publish finished workspace changes as one commit "
                "to that branch. Pull before implementing if the workspace does not "
                "match the repository, and push only when the overall request asks "
                "to publish, sync, or update the GitHub repository, after the work "
                "is verified with run_check or focused file reads. If the remote "
                "branch moved after the last pull, github_push fails; run "
                "github_pull first."
            )
        # The live tool list decides the guidance below: the Google tools
        # register per run (google plugin plus a usable stored connection),
        # not from the stored plugin selection alone.
        available_tool_names = {tool.name for tool in tools}
        run_check_available = "run_check" in available_tool_names
        google_guidance = ""
        if "gmail_search" in available_tool_names:
            google_guidance = (
                " Google plugin: this run has the connected Google account's "
                "Gmail, Tasks, and Calendar tools — gmail_search, gmail_read, "
                "gmail_send, gmail_reply, tasks_list, tasks_create, "
                "tasks_complete, calendar_list_events, and calendar_create_event. "
                "Use them whenever the request touches email, tasks, or the "
                "calendar: search and read before writing, send or reply mail "
                "only when the user clearly asked for it, and base every "
                "statement about a message or event on what a tool returned, "
                "never on a guess."
            )
        # --- Loop-guard state --------------------------------------------
        # The effort level maps to a real round budget (the prompt used to
        # say "There is no tool-call ceiling" — now there is one), identical
        # repeat calls are nudged instead of re-executed, and tool failures
        # heal in-conversation instead of aborting the run.
        round_budget = AGENT_ROUND_BUDGETS.get(effort, AGENT_ROUND_BUDGETS["medium"])
        round_number = 0
        no_progress_rounds = 0
        consecutive_tool_failures = 0
        dirty_since_check = False
        verification_nudge_sent = False
        workspace_version = 0
        seen_calls: dict[str, dict] = {}
        checkpointed_this_task = False
        last_checkpoint_time = time.monotonic()
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.inputSchema,
                },
            }
            for tool in tools
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "You are the implementation executor for a coding agent. Treat the "
                    "assigned task and overall user request as requirements to complete, "
                    "not suggestions. Inspect relevant workspace files before editing. "
                    "Prefer search_files and bounded read_file ranges for discovery, "
                    "read_selected for user-selected context, and apply_patch for unique "
                    "focused edits. Use write_file for new files or complete rewrites, "
                    "and run_check with exactly one of python-compile, python-unittest, "
                    "or pytest for supported verification. Use report_progress for brief "
                    "user-facing milestones before long operations; never put private "
                    "reasoning in these updates. When the user's request or the task "
                    "is unclear, confusing, or missing a detail that changes what you "
                    "would build, call ask_user with one clear question (option pills "
                    "for the likely answers) instead of guessing: the agent window "
                    "shows the question, the user's answer returns as the tool "
                    "result, and you continue with certainty — ask as many "
                    "questions, one at a time, as are genuinely needed, but never "
                    "ask what the task or plan already answers. Continue until "
                    f"the assigned task is actually complete. The requested reasoning "
                    f"effort is {effort}; respect it and do not take low-effort shortcuts. "
                    f"You have a budget of about {round_budget} tool rounds for this "
                    "task, so work efficiently and finish before the budget runs out. "
                    "Treat the saved plan as authoritative. Do not repeat completed tasks; "
                    "use their saved outputs as completed work and continue only the "
                    "assigned unfinished task. "
                    "Verify edits before declaring the task complete: run run_check on "
                    "the affected code, or re-read the changed files when a check does "
                    "not apply. The harness rejects a final answer that follows "
                    "unverified edits. Never claim to have run a test, "
                    "started a server, or changed a file unless a tool confirms it. If "
                    "a required step is blocked, report the exact blocker instead of "
                    "presenting incomplete work as successful. Work only in this agent's "
                    "local workspace, do not expand scope, and do not reveal private "
                    "chain-of-thought; stream only concise user-facing progress and "
                    "implementation results. The backend starts a detected project preview "
                    "after implementation; do not start arbitrary processes yourself. "
                    "When browser checking is requested, use the browser tools and keep "
                    "fixes narrowly scoped. Finish with a concise, evidence-based summary."
                    f"{github_guidance}"
                    f"{google_guidance}"
                ),
            },
            {
                "role": "user",
                "content": build_execution_context(
                    user_prompt,
                    task,
                    conversation_history,
                    previous_outputs,
                    plan_state,
                ),
            },
        ]

        tool_call_count = 0
        context_was_trimmed = False

        async def report_rate_limit_retry(attempt, total):
            await emit_event({
                "type": "status",
                "text": (
                    "A configured API key hit a temporary rate limit; "
                    f"retrying with another configured key ({attempt + 1}/{total})."
                ),
            })

        while True:
            round_number += 1

            # --- Loop guards ------------------------------------------------
            # Past the effort-scaled budget (or after several rounds with
            # no new information) the model gets one forced final-answer
            # round with tools disabled, so a confused model can no longer
            # spin forever.
            force_final_answer = False
            if round_number > round_budget:
                await emit_event({
                    "type": "status",
                    "text": (
                        f"Round budget ({round_budget} rounds) reached; asking the "
                        "agent for its final summary."
                    ),
                })
                force_final_answer = True
            elif no_progress_rounds >= AGENT_MAX_NO_PROGRESS_ROUNDS:
                await emit_event({
                    "type": "status",
                    "text": "No measurable progress in recent rounds; asking for the final summary.",
                })
                force_final_answer = True
            elif consecutive_tool_failures >= AGENT_MAX_CONSECUTIVE_TOOL_FAILURES:
                raise AgentWorkflowError(
                    "The agent could not produce a usable tool call after "
                    f"{AGENT_MAX_CONSECUTIVE_TOOL_FAILURES} corrections"
                )

            context_tokens, context_trimmed = fit_messages_to_budget(
                messages,
                openai_tools,
            )
            context_was_trimmed = context_was_trimmed or context_trimmed
            await emit_event({
                "type": "context_window",
                "estimated_tokens": context_tokens,
                "budget_tokens": AGENT_CONTEXT_WINDOW_TOKENS,
                "trimmed": context_was_trimmed,
                "task_id": task["id"],
            })
            await emit_event({
                "type": "status",
                "text": f"Working on task: {task['title']}",
            })
            # Round 1 must inspect the workspace before it edits: forcing
            # list_files kills the "rewrote the file from imagination"
            # failure mode. Some OpenAI-compatible providers reject a
            # forced tool choice, so a first failure falls back to auto.
            if force_final_answer:
                tool_choice = "none"
            elif round_number == 1 and "list_files" in available_tool_names:
                tool_choice = {"type": "function", "function": {"name": "list_files"}}
            else:
                tool_choice = "auto"
            completion_request = {
                "model": self.llm.model,
                "messages": messages,
                "tools": openai_tools,
                "tool_choice": tool_choice,
                "reasoning_effort": effort,
                "stream": True,
                "on_retry": report_rate_limit_retry,
            }
            try:
                stream = await self.llm.create_completion(**completion_request)
            except APIError:
                if not isinstance(tool_choice, dict):
                    raise
                completion_request["tool_choice"] = "auto"
                stream = await self.llm.create_completion(**completion_request)
            content_parts = []
            tool_calls_by_index = {}
            stream_usage = None
            try:
                async for chunk in stream:
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        stream_usage = usage
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        content_parts.append(delta.content)
                        await emit_event({
                            "type": "response_delta",
                            "task_id": task["id"],
                            "text": delta.content,
                        })
                    for call_delta in delta.tool_calls or []:
                        call = tool_calls_by_index.setdefault(
                            call_delta.index,
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if call_delta.id:
                            call["id"] = call_delta.id
                        if call_delta.function and call_delta.function.name:
                            call["function"]["name"] += call_delta.function.name
                        if call_delta.function and call_delta.function.arguments:
                            call["function"]["arguments"] += call_delta.function.arguments
            except asyncio.CancelledError:
                raise
            if record_token_usage is not None and stream_usage is not None:
                await record_token_usage(stream_usage)

            assistant_content = "".join(content_parts)
            tool_calls = [
                call for _, call in sorted(tool_calls_by_index.items())
            ]
            if force_final_answer and tool_calls:
                # The model kept calling tools after its budget: keep the
                # content it produced and drop the unexecuted calls.
                await emit_event({
                    "type": "status",
                    "text": "The agent ran past its round budget; taking its summary.",
                })
                tool_calls = []
            assistant_message = {
                "role": "assistant",
                "content": assistant_content or None,
            }
            if tool_calls:
                assistant_message["tool_calls"] = tool_calls
            messages.append(assistant_message)

            if not tool_calls:
                if not assistant_content:
                    if force_final_answer:
                        raise AgentWorkflowError(
                            "The agent hit its round budget without a final answer"
                        )
                    raise AgentWorkflowError("Task executor returned an empty response")
                if (
                    dirty_since_check
                    and run_check_available
                    and not verification_nudge_sent
                ):
                    # Verification gate: a final answer that follows unverified
                    # edits gets exactly one rejection, then the model must
                    # check (or explain why it cannot) before finishing.
                    verification_nudge_sent = True
                    await emit_event({
                        "type": "status",
                        "text": "Edits are not verified yet; requesting a check.",
                    })
                    messages.append({
                        "role": "user",
                        "content": (
                            "Verification reminder: you edited workspace files but "
                            "no run_check has passed since. Run run_check now "
                            "(python-compile, python-unittest, or pytest), or if this "
                            "project genuinely cannot be checked that way, state "
                            "that reason explicitly in your final answer."
                        ),
                    })
                    continue
                await record_response(assistant_content)
                return assistant_content

            tool_call_count += len(tool_calls)

            async def run_tool_call(tool_call, call_number):
                """Execute one tool call.

                Failures heal in-conversation instead of aborting the run
                (a malformed call used to block every remaining task), and
                an identical repeat of a call whose result cannot have
                changed is answered with a nudge instead of re-executed.
                """
                nonlocal consecutive_tool_failures, workspace_version
                tool_name = tool_call["function"]["name"]
                try:
                    parsed_arguments = json.loads(tool_call["function"]["arguments"])
                    if not isinstance(parsed_arguments, dict):
                        raise ValueError("arguments must be a JSON object")
                except (json.JSONDecodeError, ValueError, TypeError):
                    consecutive_tool_failures += 1
                    return {
                        "name": tool_name,
                        "text": (
                            "Tool error: the arguments were not a valid JSON object. "
                            "Re-emit this tool call with corrected JSON arguments."
                        ),
                        "is_error": True,
                        "repeat": False,
                        "mutating": False,
                    }
                arguments = parsed_arguments
                call_key = f"{tool_name}:{json.dumps(arguments, sort_keys=True)}"
                previous = seen_calls.get(call_key)
                if (
                    previous is not None
                    and previous["version"] == workspace_version
                    and tool_name != "report_progress"
                ):
                    previous["repeats"] += 1
                    return {
                        "name": tool_name,
                        "text": (
                            f"Tool error: you already ran {tool_name} with exactly "
                            "these arguments and the workspace has not changed, so "
                            "the result is the same. Do something different or "
                            "finish the task."
                        ),
                        "is_error": True,
                        "repeat": True,
                        "mutating": False,
                    }
                tool_status = {
                    "report_progress": truncate_text(
                        str(arguments.get("message", "Working on the task...")),
                        240,
                    ),
                    "search_files": "Searching relevant workspace files...",
                    "read_file": "Reading workspace file context...",
                    "read_selected": "Reading files selected by you...",
                    "apply_patch": "Applying a focused file patch...",
                    "write_file": "Writing a workspace file...",
                    "delete_file": "Removing a workspace file...",
                    "run_check": "Running a workspace compile or test check...",
                    "github_status": "Checking the connected GitHub repository...",
                    "github_pull": "Downloading files from the connected GitHub repository...",
                    "github_push": "Pushing workspace changes to the connected GitHub repository...",
                    "ask_user": "Asking you...",
                }.get(tool_name, f"Using {tool_name}...")
                await emit_event({"type": "status", "text": tool_status})
                activity = {
                    "type": "tool_activity",
                    "activity_id": f"{task['id']}:{call_number}",
                    "name": tool_name,
                    "target": truncate_text(
                        next(
                            (
                                arguments[key]
                                for key in (
                                    "path", "target", "check", "query", "repo",
                                    "commit_message",
                                )
                                if isinstance(arguments.get(key), str)
                            ),
                            "",
                        ),
                        160,
                    ),
                    "status": "running",
                }
                args_summary = summarize_tool_args(tool_name, arguments)
                if args_summary:
                    activity["args"] = args_summary
                await emit_event(activity)
                if tool_name == "ask_user":
                    # The task found an unclear or confusing detail: the
                    # run suspends, the agent window shows the question
                    # card, and the user's POSTed answer becomes the tool
                    # result — the same registry the chat loop uses.
                    question, options = ask_user_registry.parse_question(
                        arguments
                    )
                    if not question:
                        await emit_event({**activity, "status": "failed"})
                        consecutive_tool_failures += 1
                        return {
                            "name": tool_name,
                            "text": (
                                "Tool error: ask_user needs a question. "
                                "Ask one clear question or continue with "
                                "your best-supported interpretation."
                            ),
                            "is_error": True,
                            "repeat": False,
                            "mutating": False,
                        }
                    await emit_event({
                        **activity,
                        "type": "ask_user",
                        "question": question,
                        "options": options,
                        "status": "waiting",
                    })
                    answer = None
                    if ask_user_key:
                        ask_user_registry.register(ask_user_key)
                        answer = await ask_user_registry.wait_for_answer(
                            ask_user_key
                        )
                    await emit_event({**activity, "status": "completed"})
                    if answer is None:
                        return {
                            "name": tool_name,
                            "text": (
                                "The user did not answer in time. "
                                "Continue with your best-supported "
                                "interpretation, or finish and note "
                                "exactly what is still unclear."
                            ),
                            "is_error": False,
                            "repeat": False,
                            "mutating": False,
                        }
                    return {
                        "name": tool_name,
                        "text": (
                            f"The user answered: {truncate_text(answer, 2000)}"
                        ),
                        "is_error": False,
                        "repeat": False,
                        "mutating": False,
                    }
                try:
                    result = await session.call_tool(
                        tool_name,
                        arguments=arguments,
                    )
                except McpError as exc:
                    consecutive_tool_failures += 1
                    await emit_event({**activity, "status": "failed"})
                    return {
                        "name": tool_name,
                        "text": truncate_text(
                            f"Tool error: {exc}", MAX_TOOL_OUTPUT_CHARS
                        ),
                        "is_error": True,
                        "repeat": False,
                        "mutating": False,
                    }
                tool_text = self._tool_text(result)
                is_error = bool(result.isError)
                if is_error:
                    consecutive_tool_failures += 1
                else:
                    consecutive_tool_failures = 0
                structured = getattr(result, "structuredContent", None)
                outcome = {
                    "name": tool_name,
                    "text": tool_text,
                    "is_error": is_error,
                    "repeat": False,
                    "mutating": tool_name in AGENT_MUTATING_TOOLS,
                    "check_passed": (
                        tool_name == "run_check"
                        and not is_error
                        and isinstance(structured, dict)
                        and structured.get("exit_code") == 0
                    ),
                }
                seen_calls[call_key] = {
                    "digest": f"{len(tool_text)}:{tool_text[:80]}",
                    "version": workspace_version,
                    "repeats": 0,
                }
                finished_activity = {
                    **activity,
                    "status": "error" if is_error else "completed",
                }
                if not is_error:
                    result_summary = summarize_tool_result(tool_name, structured)
                    if result_summary:
                        finished_activity["result"] = result_summary
                    # Generated pictures (an MCP image tool, for
                    # example) render in the agent window's tool cards
                    # too — and generated videos play in theirs.
                    tool_media = {
                        "images": images_from_mcp_content(
                            getattr(result, "content", []) or []
                        ),
                        "structured": structured
                        if isinstance(structured, dict)
                        else None,
                    }
                    tool_images = extract_tool_images(tool_media)
                    if tool_images:
                        finished_activity["images"] = tool_images
                    # Hosted video URLs only in the agent window: there
                    # is no chat workspace to persist a base64 clip into
                    # here, and streaming megabytes of data URL over
                    # the event would swamp the UI. The model's own
                    # outcome is text-only either way.
                    tool_videos = [
                        src for src in extract_tool_videos(tool_media)
                        if src.startswith(("http://", "https://"))
                    ]
                    if tool_videos:
                        finished_activity["videos"] = tool_videos
                await emit_event(finished_activity)
                return outcome

            # Execute the round: runs of consecutive read-only tools (a
            # model inspecting four files at once) run concurrently, while
            # mutating tools keep strict order.
            outcomes = []
            position = 0
            while position < len(tool_calls):
                call_number_base = tool_call_count - len(tool_calls) + position + 1
                if (
                    tool_calls[position]["function"]["name"]
                    in AGENT_READ_ONLY_TOOLS
                ):
                    batch_end = position
                    while (
                        batch_end < len(tool_calls)
                        and tool_calls[batch_end]["function"]["name"]
                        in AGENT_READ_ONLY_TOOLS
                    ):
                        batch_end += 1
                    batch = [
                        (tool_call, call_number_base + offset)
                        for offset, tool_call in enumerate(
                            tool_calls[position:batch_end]
                        )
                    ]
                    if len(batch) == 1:
                        single_call, single_number = batch[0]
                        outcomes.append(
                            await run_tool_call(single_call, single_number)
                        )
                    else:
                        outcomes.extend(await asyncio.gather(*(
                            run_tool_call(batched_call, batched_number)
                            for batched_call, batched_number in batch
                        )))
                    position = batch_end
                else:
                    outcomes.append(await run_tool_call(
                        tool_calls[position],
                        call_number_base,
                    ))
                    position += 1

            # Tool responses must follow the assistant's tool_calls order.
            messages.extend({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": outcome["text"],
            } for tool_call, outcome in zip(tool_calls, outcomes))

            round_mutated = False
            for outcome in outcomes:
                if outcome["mutating"] and not outcome["is_error"]:
                    round_mutated = True
                    dirty_since_check = True
                    workspace_version += 1
                if outcome.get("check_passed"):
                    dirty_since_check = False

            # A round made progress if it mutated the workspace, passed a
            # check, or produced genuinely new information (not a repeat or
            # an error). Several progress-free rounds in a row end the loop.
            round_progress = any(
                (outcome["mutating"] and not outcome["is_error"])
                or outcome.get("check_passed")
                or (not outcome["is_error"] and not outcome["repeat"])
                for outcome in outcomes
            )
            no_progress_rounds = 0 if round_progress else no_progress_rounds + 1

            # Checkpoints are throttled: the whole workspace used to be
            # re-uploaded after every single write. The first mutation of
            # a task still checkpoints immediately (crash safety for the
            # common one-write task), later ones at most once per
            # interval, and the checkpoint that runs after _execute_task
            # returns remains the safety net.
            if round_mutated and (
                not checkpointed_this_task
                or time.monotonic() - last_checkpoint_time
                >= AGENT_MIN_CHECKPOINT_INTERVAL_SECONDS
            ):
                # The caller's checkpoint_workspace() emits its own
                # workspace_checkpoint event.
                await checkpoint_workspace()
                checkpointed_this_task = True
                last_checkpoint_time = time.monotonic()

    async def get_state(self, agent_id: str, email: str):
        if self._is_agent_running(agent_id):
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)
            checkpoint = responses.get("workspace_snapshot")
            if checkpoint:
                try:
                    files = await self.workspace_storage.list_files(
                        agent_id,
                        checkpoint,
                    )
                except WorkspaceStorageError as exc:
                    # Opening a running agent must survive a storage outage;
                    # the file list is cosmetic until the next checkpoint.
                    logger.warning(
                        "Could not list workspace files for '%s': %s",
                        agent_id,
                        exc,
                    )
                    files = []
            else:
                files = []
            return self._state_response(
                project,
                todos,
                responses,
                files,
                checkpoint,
                running=self._is_agent_running(agent_id),
            )
        async with self._agent_lock(agent_id):
            return await self._get_state(agent_id, email)

    @staticmethod
    def _state_response(project, todos, responses, files, checkpoint, running):
        return {
            "agent_id": project["id"],
            "agent_name": project.get("title") or "Agent",
            "todos": todos,
            "messages": responses["messages"],
            "task_outputs": responses["task_outputs"],
            "events": responses["events"],
            "files": files,
            "selected_files": responses["selected_files"],
            "plugins": AgentManager._agent_plugins(responses),
            "preview": responses["preview"],
            "workspace_snapshot": checkpoint,
            "github": AgentManager._github_public_connection(responses),
            "running": running,
        }

    async def _get_state(self, agent_id: str, email: str):
        project = self._get_project(agent_id, email)
        todos = self._load_todos(project)
        responses = self._load_responses(project)
        preview = responses.get("preview")
        if (
            preview
            and self.local_previews.get_port(agent_id) is None
        ):
            responses["preview"] = None
            self._append_event(responses, "preview_stopped", {})
            self._save_state(agent_id, email, todos, responses)
        checkpoint = responses.get("workspace_snapshot")

        if checkpoint:
            try:
                files = await self.workspace_storage.list_files(agent_id, checkpoint)
            except WorkspaceStorageError as exc:
                # Same best-effort rule: a blocked manifest download must
                # not break opening the agent or stop the running loop.
                logger.warning(
                    "Could not list workspace files for '%s': %s",
                    agent_id,
                    exc,
                )
                files = []
            workspace = self._workspace_path(agent_id, create=False)
            if not responses.get("preview") and workspace.exists():
                saved = await self._checkpoint_and_clear_workspace(agent_id, email)
                if saved:
                    checkpoint = saved["checkpoint"]
                    files = saved["files"]
                    responses["workspace_snapshot"] = checkpoint
        else:
            # Opening an agent whose workspace was never persisted: persist
            # it best effort. A blocked upload (Cloudflare 403 on Supabase)
            # must not 502 the openAgent call and stop the loop - keep the
            # local workspace and let the next checkpoint retry the upload.
            async with self._mcp_session(
                agent_id,
                responses,
                restore_workspace=False,
                email=email,
            ) as session:
                files, checkpoint = await self._checkpoint_workspace_safe(
                    session,
                    agent_id,
                    email,
                    todos,
                    responses,
                )
            if checkpoint is not None:
                self._clear_local_workspace(agent_id)

        return self._state_response(
            project,
            todos,
            responses,
            files,
            checkpoint,
            running=self._is_agent_running(agent_id),
        )

    async def save_file_selection(
        self,
        agent_id: str,
        email: str,
        selected_files: list[str],
    ):
        async with self._agent_lock(agent_id):
            return await self._save_file_selection(
                agent_id,
                email,
                selected_files,
            )

    async def _save_file_selection(
        self,
        agent_id: str,
        email: str,
        selected_files: list[str],
    ):
        project = self._get_project(agent_id, email)
        todos = self._load_todos(project)
        responses = self._load_responses(project)
        files = await self.workspace_storage.list_files(
            agent_id,
            responses.get("workspace_snapshot"),
        )
        selectable_files = {path for path in files if not path.endswith("/")}
        normalized = []
        for path in selected_files:
            try:
                target = resolve_path(path)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid selected file: {path}",
                ) from exc
            relative = posixpath.relpath(target, "/workspace")
            if relative != path or path not in selectable_files:
                raise HTTPException(status_code=400, detail=f"Invalid selected file: {path}")
            normalized.append(path)
        responses["selected_files"] = sorted(set(normalized))
        self._append_event(
            responses,
            "files_selected",
            {"paths": responses["selected_files"]},
        )
        self._save_state(agent_id, email, todos, responses)
        return {"selected_files": responses["selected_files"]}

    async def get_plugins(self, agent_id: str, email: str):
        """Report the plugins currently enabled for this agent."""
        project = self._get_project(agent_id, email)
        responses = self._load_responses(project)
        return {"plugins": self._agent_plugins(responses)}

    async def save_plugins(self, agent_id: str, email: str, plugins):
        """Store the plugin selection for this agent and report it back.

        Plugin ids outside the catalog are dropped silently: retired
        or renamed plugins stay saved on old agents, and those stale
        selections must not brick the agent's next run.
        """
        if not isinstance(plugins, list) or not all(
            isinstance(plugin_id, str) for plugin_id in plugins
        ):
            raise HTTPException(
                status_code=400,
                detail="plugins must be a list of plugin ids",
            )
        plugins = [
            plugin_id for plugin_id in plugins
            if plugin_id in AGENT_PLUGIN_IDS
        ]
        async with self._agent_lock(agent_id):
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)
            responses["plugins"] = sorted(set(plugins))
            self._append_event(
                responses,
                "plugins_changed",
                {"plugins": responses["plugins"]},
            )
            self._save_state(agent_id, email, todos, responses)
            return {"plugins": responses["plugins"]}

    async def connect_github(
        self,
        agent_id: str,
        email: str,
        repo: str,
        token: str,
        branch: str | None = None,
    ):
        """Validate a GitHub repository connection, store it, and pull its files."""

        if self._is_agent_running(agent_id):
            raise AgentWorkflowError("Stop the running agent before connecting GitHub")
        try:
            repo = parse_repo_spec(repo)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not isinstance(token, str) or not token.strip():
            raise HTTPException(
                status_code=400,
                detail="A GitHub access token is required; sign in again with repo "
                "access or paste a personal access token",
            )
        token = token.strip()

        async with self._agent_lock(agent_id):
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)
            try:
                async with GitHubClient(token, repo) as client:
                    info = await client.repo_info()
                    permissions = info.get("permissions") or {}
                    if not permissions.get("push"):
                        raise HTTPException(
                            status_code=400,
                            detail="This token cannot push to the repository; grant "
                            "the GitHub App Contents read & write permission on the "
                            "repository, or connect with a personal access token "
                            "that has repo scope",
                        )
                    selected_branch = (
                        branch.strip()
                        if isinstance(branch, str) and branch.strip()
                        else (info.get("default_branch") or "main")
                    )
                    await client.branch_sha(selected_branch)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Could not connect to GitHub repository: {exc}",
                ) from exc

            responses["github"] = {
                "repo": repo,
                "branch": selected_branch,
                "token": token,
                "default_branch": info.get("default_branch") or "main",
                "connected_at": datetime.now(timezone.utc).isoformat(),
                "last_pull": None,
                "last_push": None,
            }
            self._append_event(
                responses,
                "github_connected",
                {"repo": repo, "branch": selected_branch},
            )
            self._save_state(agent_id, email, todos, responses)

        pull_result = await self.github_pull(agent_id, email)
        return {
            "connection": pull_result["connection"],
            "pull": pull_result["pull"],
            "files": pull_result["files"],
        }

    async def disconnect_github(self, agent_id: str, email: str):
        """Remove the stored GitHub connection for this agent."""

        if self._is_agent_running(agent_id):
            raise AgentWorkflowError("Stop the running agent before disconnecting GitHub")
        async with self._agent_lock(agent_id):
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)
            if not responses.get("github"):
                return {"connected": False}
            responses.pop("github", None)
            self._append_event(responses, "github_disconnected", {})
            self._save_state(agent_id, email, todos, responses)
        return {"connected": False}

    async def github_status(self, agent_id: str, email: str):
        """Return the stored GitHub connection without the token."""

        project = self._get_project(agent_id, email)
        responses = self._load_responses(project)
        return self._github_public_connection(responses)

    async def github_pull(self, agent_id: str, email: str):
        """Load the connected repository's files into the agent workspace."""

        if self._is_agent_running(agent_id):
            raise AgentWorkflowError(
                "GitHub pull is unavailable while the agent is running"
            )
        async with self._agent_lock(agent_id):
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)
            if not self._github_connection(responses):
                raise AgentWorkflowError("Connect a GitHub repository first")
            async with self._mcp_session(
                agent_id, responses, email=email
            ) as session:
                result = await session.call_tool(
                    "github_pull",
                    arguments={"strategy": "replace"},
                )
                pull = self._tool_value(result)
                if not isinstance(pull, dict):
                    raise AgentWorkflowError("GitHub pull returned an invalid result")
                connection = responses.get("github") or {}
                connection["last_pull"] = {
                    "commit_sha": pull.get("commit_sha"),
                    "file_count": pull.get("file_count"),
                    "pulled_at": datetime.now(timezone.utc).isoformat(),
                }
                self._save_state(agent_id, email, todos, responses)
                files, _checkpoint = await self._checkpoint_workspace(
                    session,
                    agent_id,
                    email,
                    todos,
                    responses,
                )
            if not responses.get("preview"):
                self._clear_local_workspace(agent_id)
            self._append_event(
                responses,
                "github_pulled",
                {
                    "repo": pull.get("repo"),
                    "branch": pull.get("branch"),
                    "file_count": pull.get("file_count"),
                },
            )
            self._save_state(agent_id, email, todos, responses)
        return {
            "connection": self._github_public_connection(responses),
            "files": files,
            "pull": pull,
        }

    async def github_push(self, agent_id: str, email: str, commit_message: str):
        """Commit workspace changes to the connected GitHub repository."""

        if self._is_agent_running(agent_id):
            raise AgentWorkflowError(
                "GitHub push is unavailable while the agent is running"
            )
        async with self._agent_lock(agent_id):
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)
            if not self._github_connection(responses):
                raise AgentWorkflowError("Connect a GitHub repository first")
            message = (commit_message or "").strip()
            if not message:
                raise AgentWorkflowError("A commit message is required to push")
            async with self._mcp_session(
                agent_id, responses, email=email
            ) as session:
                result = await session.call_tool(
                    "github_push",
                    arguments={"commit_message": message},
                )
                push = self._tool_value(result)
                if not isinstance(push, dict):
                    raise AgentWorkflowError("GitHub push returned an invalid result")
                connection = responses.get("github") or {}
                connection["last_push"] = {
                    "committed": push.get("committed"),
                    "commit": push.get("commit"),
                    "changed": push.get("changed"),
                    "added": push.get("added"),
                    "deleted": push.get("deleted"),
                    "pushed_at": datetime.now(timezone.utc).isoformat(),
                }
                self._save_state(agent_id, email, todos, responses)
                files, _checkpoint = await self._checkpoint_workspace(
                    session,
                    agent_id,
                    email,
                    todos,
                    responses,
                )
            if not responses.get("preview"):
                self._clear_local_workspace(agent_id)
            self._append_event(
                responses,
                "github_pushed",
                {
                    "committed": push.get("committed"),
                    "commit_sha": (push.get("commit") or {}).get("sha"),
                },
            )
            self._save_state(agent_id, email, todos, responses)
        return {
            "connection": self._github_public_connection(responses),
            "files": files,
            "push": push,
        }

    async def create_checkpoint(self, agent_id: str, email: str):
        async with self._agent_lock(agent_id):
            return await self._create_checkpoint(agent_id, email)

    async def _create_checkpoint(self, agent_id: str, email: str):
        project = self._get_project(agent_id, email)
        todos = self._load_todos(project)
        responses = self._load_responses(project)
        async with self._mcp_session(
            agent_id, responses, email=email
        ) as session:
            files, checkpoint = await self._checkpoint_workspace_safe(
                session,
                agent_id,
                email,
                todos,
                responses,
            )
        if checkpoint is None:
            # The upload failed and was reported as an event; keep the
            # local workspace so the next checkpoint retries it.
            return {
                "checkpoint": None,
                "files": files,
                "persisted": False,
            }
        if not responses.get("preview"):
            self._clear_local_workspace(agent_id)
        return {"checkpoint": checkpoint, "files": files}

    async def read_saved_file(self, agent_id: str, email: str, path: str):
        async with self._agent_lock(agent_id):
            return await self._read_saved_file(agent_id, email, path)

    async def _read_saved_file(self, agent_id: str, email: str, path: str):
        project = self._get_project(agent_id, email)
        responses = self._load_responses(project)
        try:
            content = await self.workspace_storage.read_file(
                agent_id,
                responses.get("workspace_snapshot"),
                path,
            )
        except WorkspaceStorageError as exc:
            raise AgentWorkflowError(f"Could not read saved file: {exc}") from exc
        if content is None:
            raise HTTPException(status_code=404, detail="File not found")
        return content

    async def read_checkpoint_file(
        self,
        agent_id: str,
        email: str,
        checkpoint_id: str,
        path: str,
    ):
        async with self._agent_lock(agent_id):
            return await self._read_checkpoint_file(
                agent_id,
                email,
                checkpoint_id,
                path,
            )

    async def _read_checkpoint_file(
        self,
        agent_id: str,
        email: str,
        checkpoint_id: str,
        path: str,
    ):
        project = self._get_project(agent_id, email)
        responses = self._load_responses(project)
        try:
            checkpoint_uuid = str(UUID(checkpoint_id))
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Checkpoint not found") from exc
        checkpoint_exists = any(
            event.get("type") == "workspace_checkpoint"
            and isinstance(event.get("payload"), dict)
            and event["payload"].get("id") == checkpoint_uuid
            for event in responses["events"]
            if isinstance(event, dict)
        )
        if not checkpoint_exists:
            raise HTTPException(status_code=404, detail="Checkpoint not found")

        try:
            content = await self.workspace_storage.read_file(
                agent_id,
                {
                    "manifest_key": (
                        f"agents/{agent_id}/checkpoints/{checkpoint_uuid}.json"
                    )
                },
                path,
            )
        except WorkspaceStorageError as exc:
            raise AgentWorkflowError(f"Could not read checkpoint file: {exc}") from exc
        if content is None:
            raise HTTPException(status_code=404, detail="File not found")
        return content

    async def download_workspace_zip(self, agent_id: str, email: str):
        """Zip every file of the agent's saved workspace for download."""
        async with self._agent_lock(agent_id):
            return await self._download_workspace_zip(agent_id, email)

    async def _download_workspace_zip(self, agent_id: str, email: str):
        project = self._get_project(agent_id, email)
        responses = self._load_responses(project)
        checkpoint = responses.get("workspace_snapshot")
        if not checkpoint:
            raise HTTPException(
                status_code=404,
                detail="Workspace has no saved files yet",
            )
        try:
            files = await self.workspace_storage.read_all_files(agent_id, checkpoint)
        except WorkspaceStorageError as exc:
            raise AgentWorkflowError(f"Could not read workspace files: {exc}") from exc
        if not files:
            raise HTTPException(
                status_code=404,
                detail="Workspace has no saved files yet",
            )
        archive = await asyncio.to_thread(self._build_workspace_zip, files)
        return archive, self._workspace_zip_name(agent_id)

    @staticmethod
    def _build_workspace_zip(files: dict[str, bytes]):
        """Pack {path: bytes} into a ZIP archive in a worker thread."""
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(files):
                archive.writestr(path, files[path])
        return buffer.getvalue()

    @staticmethod
    def _workspace_zip_name(agent_id: str):
        safe = re.sub(r"[^A-Za-z0-9._-]+", "-", str(agent_id)).strip("-") or "workspace"
        return f"{safe}-workspace.zip"

    async def ensure_preview(self, agent_id: str, email: str):
        async with self._agent_lock(agent_id):
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)
            preview_state = responses.get("preview")
            if preview_state:
                if self.local_previews.get_port(agent_id) is not None:
                    return preview_state
                responses["preview"] = None
                self._append_event(responses, "preview_stopped", {})
                self._save_state(agent_id, email, todos, responses)
            if not responses.get("workspace_snapshot"):
                await self._create_checkpoint(agent_id, email)
                project = self._get_project(agent_id, email)
                todos = self._load_todos(project)
                responses = self._load_responses(project)

            async with self._mcp_session(
                agent_id, responses, email=email
            ) as session:
                workspace_files = await self._list_workspace(session)
                preview = await self._detect_preview_command(
                    session,
                    workspace_files,
                )
            if preview is None:
                raise AgentWorkflowError(
                    "No runnable package.json script or index.html was found"
                )
            return await self._start_preview(
                agent_id,
                email,
                preview["command"],
                install_command=preview["install_command"],
                cwd=preview["cwd"],
            )

    def get_preview_redirect_url(self, agent_id: str, email: str):
        """The proxy URL that serves this agent's live preview."""
        project = self._get_project(agent_id, email)
        preview = self._load_responses(project).get("preview")
        if not isinstance(preview, dict) or self.local_previews.get_port(agent_id) is None:
            raise HTTPException(status_code=404, detail="Preview not found")
        return f"/preview/{agent_id}/"

    async def _start_preview(
        self,
        agent_id: str,
        email: str,
        command_args: list[str],
        *,
        install_command: list[str] | None = None,
        cwd: str = "/workspace",
    ):
        if (
            not command_args
            or len(command_args) > 64
            or not all(
                isinstance(arg, str) and arg for arg in command_args
            )
            or sum(len(argument) for argument in command_args) > 4096
        ):
            raise HTTPException(status_code=400, detail="Preview command must be a non-empty argument list")
        if install_command is not None and (
            not install_command
            or not all(isinstance(arg, str) and arg for arg in install_command)
        ):
            raise AgentWorkflowError("Automatic preview install command is invalid")
        project = self._get_project(agent_id, email)
        todos = self._load_todos(project)
        responses = self._load_responses(project)
        if responses.get("preview"):
            raise AgentWorkflowError("Stop the current preview before starting another")
        if not responses.get("workspace_snapshot"):
            await self._create_checkpoint(agent_id, email)
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)

        preview = None
        try:
            await self._restore_local_workspace(agent_id, responses)
            preview = await self.local_previews.start(
                agent_id,
                self._workspace_path(agent_id),
                command_args,
                install_command=install_command,
                cwd=cwd,
            )
            preview["runner"] = "local"
            # Serve the preview through TAUT's own domain (works on any
            # host, including cloud deploys) instead of exposing the
            # localhost port.
            preview["local_url"] = preview["url"]
            preview["url"] = f"/preview/{agent_id}/"
            responses["preview"] = preview
            self._append_event(responses, "preview_started", preview)
            await self._open_preview_in_browser(agent_id, preview)
            try:
                self._save_state(agent_id, email, todos, responses)
            except Exception:
                await self._stop_preview_runtime(agent_id, preview)
                responses["preview"] = None
                raise
        except WorkspaceStorageError as exc:
            raise AgentWorkflowError(f"Could not restore preview workspace: {exc}") from exc
        except LocalPreviewError as exc:
            if preview is not None:
                await self.local_previews.stop(agent_id)
            raise AgentWorkflowError(str(exc)) from exc
        except AgentWorkflowError:
            if preview is not None:
                await self.local_previews.stop(agent_id)
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return preview

    async def _stop_preview_runtime(self, agent_id: str, preview: dict):
        return await self.local_previews.stop(agent_id)

    async def _open_preview_in_browser(self, agent_id: str, preview: dict):
        """Open (or reuse) the preview tab in the shared Chromium browser.

        Best effort: the preview works without the browser, and a daemon
        that is down or not yet started never blocks a preview start.
        """
        local_url = self.local_previews.get_local_url(agent_id) or preview.get(
            "local_url"
        )
        if not local_url:
            return
        try:
            if not await browser_service.ensure_started():
                return
            await browser_service.open_preview(agent_id, local_url)
        except Exception:
            logger.warning(
                "Could not open the preview browser tab for agent %s",
                agent_id,
                exc_info=True,
            )

    async def stop_preview(self, agent_id: str, email: str):
        async with self._agent_lock(agent_id):
            return await self._stop_preview(agent_id, email)

    async def preview_activity(self, agent_id: str, email: str):
        return {"ok": True}

    def _mark_preview_activity(self, agent_id: str, email: str):
        self._preview_activity[agent_id] = asyncio.get_running_loop().time()
        task = self._preview_idle_tasks.get(agent_id)
        if task is None or task.done():
            self._preview_idle_tasks[agent_id] = asyncio.create_task(
                self._stop_preview_when_idle(agent_id, email)
            )

    async def _stop_preview_when_idle(self, agent_id: str, email: str):
        loop = asyncio.get_running_loop()
        try:
            while True:
                await asyncio.sleep(PREVIEW_IDLE_TIMEOUT_SECONDS)
                last_activity = self._preview_activity.get(agent_id)
                if last_activity is None:
                    return
                remaining = PREVIEW_IDLE_TIMEOUT_SECONDS - (loop.time() - last_activity)
                if remaining > 0:
                    await asyncio.sleep(remaining)
                    continue
                await self.stop_preview(agent_id, email)
                return
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Could not stop idle preview for agent %s", agent_id)
        finally:
            current = asyncio.current_task()
            if self._preview_idle_tasks.get(agent_id) is current:
                self._preview_idle_tasks.pop(agent_id, None)
                self._preview_activity.pop(agent_id, None)

    async def _stop_preview(self, agent_id: str, email: str):
        task = self._preview_idle_tasks.pop(agent_id, None)
        if task and task is not asyncio.current_task():
            task.cancel()
        self._preview_activity.pop(agent_id, None)
        project = self._get_project(agent_id, email)
        todos = self._load_todos(project)
        responses = self._load_responses(project)
        if responses.get("preview"):
            try:
                stopped = await self._stop_preview_runtime(
                    agent_id,
                    responses["preview"],
                )
            except LocalPreviewError as exc:
                raise AgentWorkflowError(str(exc)) from exc
            if not stopped:
                responses["preview"] = None
                self._append_event(responses, "preview_stopped", {})
                self._save_state(agent_id, email, todos, responses)
                await self._checkpoint_and_clear_workspace(agent_id, email)
                return {"preview": None}
            responses["preview"] = None
            self._append_event(responses, "preview_stopped", {})
            self._save_state(agent_id, email, todos, responses)
            await self._checkpoint_and_clear_workspace(agent_id, email)
        return {"preview": None}

    @staticmethod
    def _browser_check_requested(prompt: str):
        lowered = prompt.casefold()
        return any(
            phrase in lowered
            for phrase in (
                "browser",
                "click through",
                "screenshot",
                "visual check",
                "visually check",
                "check the ui",
                "test the ui",
                "render the page",
            )
        )

    async def _run_browser_check(
        self,
        agent_id: str,
        email: str,
        user_prompt: str,
        effort: str,
        preview: dict,
        on_event,
    ):
        project = self._get_project(agent_id, email)
        todos = self._load_todos(project)
        responses = self._load_responses(project)
        task = {
            "id": str(uuid4()),
            "title": "Checking the project in the browser",
            "instructions": (
                f"Use the Chromium browser MCP tools to inspect the running project at "
                f"{self.local_previews.get_local_url(agent_id) or preview['url']}. "
                "Check the rendered page, relevant interactions, "
                "and browser console errors requested by the user. Navigate only "
                "within this project's preview. Fix only clear, directly related "
                "issues using the workspace file tools, then inspect the affected "
                "page again. Do not claim a visual or interaction check unless the "
                "browser tools confirmed it. If the page cannot be loaded or a check "
                "cannot be completed, report that exact limitation."
            ),
            "source_prompt": user_prompt,
            "status": "pending",
        }
        todos.append(task)
        self._save_state(agent_id, email, todos, responses)

        async def emit_browser_event(event):
            event_type = event.get("type")
            if event_type not in {
                "status",
                "response_delta",
                "workspace_checkpoint",
                "context_window",
                "tool_activity",
                # ask_user is transient: the question card is only live
                # while a run actually waits for the answer.
                "ask_user",
            }:
                payload = {
                    key: value
                    for key, value in event.items()
                    if key != "type"
                }
                self._append_event(responses, event_type, payload)
                self._save_state(agent_id, email, todos, responses)
            if on_event is not None:
                await on_event(event)

        await emit_browser_event({"type": "plan", "todos": todos})
        task["status"] = "active"
        self._save_state(agent_id, email, todos, responses)
        await emit_browser_event({"type": "task_status", "task": task})

        async with self._mcp_session(
            agent_id,
            responses,
            # The daemon lives on the backend host, so it reaches the
            # preview through its loopback URL, not the public proxy path.
            browser_preview_url=preview.get("local_url") or preview["url"],
            email=email,
        ) as session:
            tools_response = await session.list_tools()
            agent_tools = [
                tool for tool in tools_response.tools
                if tool.name not in {"read_file_bytes", "write_file_bytes"}
            ]

            async def record_response(content):
                responses["messages"].append({
                    "role": "assistant",
                    "content": content,
                })
                self._save_state(agent_id, email, todos, responses)
                await emit_browser_event({
                    "type": "assistant_message",
                    "content": content,
                })

            async def checkpoint_workspace():
                files, checkpoint = await self._checkpoint_workspace_safe(
                    session,
                    agent_id,
                    email,
                    todos,
                    responses,
                    emit_browser_event,
                )
                await emit_browser_event({
                    "type": "workspace_checkpoint",
                    "files": files,
                    "checkpoint": checkpoint,
                })
                return files, checkpoint

            try:
                output = await self._execute_task(
                    session,
                    agent_tools,
                    task,
                    user_prompt,
                    effort,
                    [],
                    responses["messages"][-12:],
                    emit_browser_event,
                    record_response,
                    checkpoint_workspace,
                    todos,
                    github_connection=self._github_connection(responses),
                    record_token_usage=self._token_usage_recorder(agent_id, email),
                    ask_user_key=f"agent:{agent_id}",
                )
                files, checkpoint = await checkpoint_workspace()
            except (AgentWorkflowError, APIError, McpError, ValueError) as exc:
                task["status"] = "blocked"
                task["error"] = str(exc)
                self._save_state(agent_id, email, todos, responses)
                await emit_browser_event({"type": "task_status", "task": task})
                raise AgentWorkflowError(
                    f"Browser verification failed: {exc}"
                ) from exc

        task["status"] = "completed"
        task_output = {"title": task["title"], "output": output}
        responses["task_outputs"][task["id"]] = task_output
        self._save_state(agent_id, email, todos, responses)
        await emit_browser_event({"type": "task_status", "task": task})
        return output, files, checkpoint

    @staticmethod
    def _extract_fix_prompt(content: str) -> str | None:
        """Pull the FIX PROMPT line (plus anything after it) out of a
        browser-agent reply, so the UI can offer it as one click."""
        match = _FIX_PROMPT_RE.search(content or "")
        if match is None:
            return None
        prompt = match.group(1).strip()
        tail = content[match.end():].strip()
        if tail:
            prompt = f"{prompt}\n{tail}"
        return prompt or None

    def _browser_agent_conversation(self, responses: dict) -> list[dict]:
        """Return (creating if needed) the browser agent's saved chat."""
        conversation = responses.get("browser_agent")
        if not isinstance(conversation, dict):
            conversation = {}
        messages = conversation.get("messages")
        if not isinstance(messages, list):
            messages = []
        conversation["messages"] = [
            message for message in messages if isinstance(message, dict)
        ]
        responses["browser_agent"] = conversation
        return conversation["messages"]

    async def browser_agent_state(self, agent_id: str, email: str):
        """The saved browser agent conversation for the preview panel."""
        project = self._get_project(agent_id, email)
        responses = self._load_responses(project)
        conversation = responses.get("browser_agent")
        raw = conversation.get("messages") if isinstance(conversation, dict) else None
        if not isinstance(raw, list):
            raw = []
        messages = []
        for message in raw:
            if not isinstance(message, dict):
                continue
            entry = {
                "role": message.get("role") if message.get("role") in {"user", "assistant"} else "assistant",
                "content": message.get("content") or "",
            }
            if isinstance(message.get("fix_prompt"), str) and message["fix_prompt"]:
                entry["fix_prompt"] = message["fix_prompt"]
            messages.append(entry)
        return {"messages": messages}

    async def run_browser_agent(
        self,
        agent_id: str,
        email: str,
        user_prompt: str,
        effort: str,
        on_event=None,
    ):
        """Run the QA browser agent against the agent's live preview.

        A separate LLM lane from the coding agent: the system prompt turns
        the model into an observer that drives the Chromium preview browser
        (read elements, click, fill, scroll, console errors, screenshots),
        reports the loopholes it finds, and ends with a FIX PROMPT the
        coding agent can execute. Conversation history is saved per agent.
        """
        async with self._agent_lock(agent_id):
            if self._is_agent_running(agent_id):
                raise AgentWorkflowError(
                    "Wait for the agent to finish before running the browser agent"
                )
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)
            preview = responses.get("preview")
            if not isinstance(preview, dict) or not preview.get("url"):
                raise AgentWorkflowError(
                    "Start the project preview before running the browser agent"
                )
            conversation = self._browser_agent_conversation(responses)
            conversation.append({"role": "user", "content": user_prompt})
            self._save_state(agent_id, email, todos, responses)

            async def emit(event):
                if on_event is not None:
                    await on_event(event)

            await emit({
                "type": "status",
                "text": "Starting the Chromium browser agent on the preview...",
            })
            await emit({
                "type": "browser_agent_started",
                "url": preview["url"],
            })

            openai_tools: list[dict] = []
            async with self._mcp_session(
                agent_id,
                responses,
                browser_preview_url=preview.get("local_url") or preview["url"],
                email=email,
            ) as session:
                tools_response = await session.list_tools()
                # The browser agent observes only: every other MCP tool
                # (file edits, GitHub, web) stays out of its hands.
                browser_tools = [
                    tool for tool in tools_response.tools
                    if tool.name.startswith("browser_")
                ]
                openai_tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description or "",
                            "parameters": tool.inputSchema,
                        },
                    }
                    for tool in browser_tools
                ]
                if not openai_tools:
                    raise AgentWorkflowError("No browser tools are available")

                messages = [
                    {
                        "role": "system",
                        "content": _browser_agent_system_prompt(
                            effort,
                            preview.get("local_url") or preview["url"],
                        ),
                    },
                    *conversation[-BROWSER_AGENT_MAX_HISTORY:],
                ]

                async def report_rate_limit_retry(attempt, total):
                    await emit({
                        "type": "status",
                        "text": (
                            "A configured API key hit a temporary rate limit; "
                            f"retrying with another configured key "
                            f"({attempt + 1}/{total})."
                        ),
                    })

                record_token_usage = self._token_usage_recorder(agent_id, email)
                tool_call_count = 0
                assistant_content = ""
                while True:
                    _tokens, _trimmed = fit_messages_to_budget(
                        messages,
                        openai_tools,
                    )
                    stream = await self.llm.create_completion(
                        model=self.llm.model,
                        messages=messages,
                        tools=openai_tools,
                        tool_choice="auto",
                        reasoning_effort=effort,
                        stream=True,
                        on_retry=report_rate_limit_retry,
                    )
                    content_parts: list[str] = []
                    tool_calls_by_index: dict[int, dict] = {}
                    stream_usage = None
                    async for chunk in stream:
                        usage = getattr(chunk, "usage", None)
                        if usage is not None:
                            stream_usage = usage
                        if not chunk.choices:
                            continue
                        delta = chunk.choices[0].delta
                        if delta.content:
                            content_parts.append(delta.content)
                            await emit({
                                "type": "browser_agent_delta",
                                "text": delta.content,
                            })
                        for call_delta in delta.tool_calls or []:
                            call = tool_calls_by_index.setdefault(
                                call_delta.index,
                                {
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if call_delta.id:
                                call["id"] = call_delta.id
                            if call_delta.function and call_delta.function.name:
                                call["function"]["name"] += call_delta.function.name
                            if call_delta.function and call_delta.function.arguments:
                                call["function"]["arguments"] += (
                                    call_delta.function.arguments
                                )
                    if record_token_usage is not None and stream_usage is not None:
                        await record_token_usage(stream_usage)

                    assistant_content = "".join(content_parts)
                    tool_calls = [
                        call for _, call in sorted(tool_calls_by_index.items())
                    ]
                    assistant_message = {
                        "role": "assistant",
                        "content": assistant_content or None,
                    }
                    if tool_calls:
                        assistant_message["tool_calls"] = tool_calls
                    messages.append(assistant_message)

                    if not tool_calls:
                        if not assistant_content:
                            raise AgentWorkflowError(
                                "Browser agent returned an empty response"
                            )
                        break

                    tool_call_count += len(tool_calls)
                    for tool_call in tool_calls:
                        try:
                            arguments = json.loads(
                                tool_call["function"]["arguments"]
                            )
                        except json.JSONDecodeError as exc:
                            raise AgentWorkflowError(
                                "LLM returned invalid browser tool arguments"
                            ) from exc
                        if not isinstance(arguments, dict):
                            raise AgentWorkflowError(
                                "Browser tool arguments must be a JSON object"
                            )
                        tool_name = tool_call["function"]["name"]
                        await emit({
                            "type": "status",
                            "text": _browser_tool_status(tool_name),
                        })
                        activity = {
                            "type": "tool_activity",
                            "activity_id": f"browser-agent:{tool_call_count}",
                            "name": tool_name,
                            "target": _browser_tool_target(arguments),
                            "status": "running",
                        }
                        await emit(activity)
                        result = await session.call_tool(
                            tool_name,
                            arguments=arguments,
                        )
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "content": self._tool_text(result),
                        })
                        await emit({
                            **activity,
                            "status": "error" if result.isError else "completed",
                        })

            fix_prompt = self._extract_fix_prompt(assistant_content)
            reply: dict = {"role": "assistant", "content": assistant_content}
            if fix_prompt:
                reply["fix_prompt"] = fix_prompt
            conversation.append(reply)
            self._save_state(agent_id, email, todos, responses)
            await emit({
                "type": "browser_agent_message",
                "content": assistant_content,
                "fix_prompt": fix_prompt or "",
            })
            return {"content": assistant_content, "fix_prompt": fix_prompt or ""}

    def _chat_browser_lock(self, chat_id: str):
        if chat_id not in self._chat_browser_locks:
            self._chat_browser_locks[chat_id] = asyncio.Lock()
        return self._chat_browser_locks[chat_id]

    def _chat_browser_running(self, chat_id: str) -> bool:
        task = self._chat_browser_runs.get(chat_id)
        return task is not None and not task.done()

    async def run_chat_browser_agent(
        self,
        chat_id: str,
        email: str,
        user_prompt: str,
        effort: str,
        on_event=None,
        load_history=None,
        save_history=None,
    ):
        """Run the chat window's browser agent on the shared Chromium.

        The same browser toolset as the agent lane, but chat-scoped: no
        agent workspace, no preview, no origin lock — the user can send
        any URL or instruction and the agent drives the real browser the
        Browser tab shows. Conversation history is owned by the caller
        (``load_history`` / ``save_history`` persist it to taut_chats
        under the same chat uuid with role='browser').
        """
        task = asyncio.current_task()
        # Check before the lock too: a second browser-agent request for
        # the same chat should fail fast instead of queueing silently.
        if self._chat_browser_running(chat_id):
            raise AgentWorkflowError(
                "The browser agent is already running for this chat"
            )
        async with self._chat_browser_lock(chat_id):
            if self._chat_browser_running(chat_id):
                raise AgentWorkflowError(
                    "The browser agent is already running for this chat"
                )
            if task is not None:
                self._chat_browser_runs[chat_id] = task
            try:
                return await self._run_chat_browser_agent_locked(
                    chat_id, email, user_prompt, effort,
                    on_event=on_event,
                    load_history=load_history,
                    save_history=save_history,
                )
            finally:
                if task is not None:
                    self._chat_browser_runs.pop(chat_id, None)

    async def _run_chat_browser_agent_locked(
        self,
        chat_id: str,
        email: str,
        user_prompt: str,
        effort: str,
        on_event=None,
        load_history=None,
        save_history=None,
    ):
        from agents.chat_browser_agent import (
            CHAT_BROWSER_AGENT_MAX_HISTORY,
            CHAT_BROWSER_AGENT_MAX_TOOL_ROUNDS,
            CHAT_BROWSER_AGENT_REPEAT_LIMIT,
            CHAT_BROWSER_AGENT_TOOL_RESULT_CHARS,
            CHAT_BROWSER_TOOLS,
            chat_browser_agent_system_prompt,
            execute_chat_browser_tool,
        )

        async def emit(event):
            if on_event is None:
                return
            # Async handlers (the route's SSE emitter) are awaited; plain
            # sync handlers (tests, future callers) just run.
            result = on_event(event)
            if asyncio.iscoroutine(result):
                await result

        history: list[dict] = []
        if load_history is not None:
            try:
                loaded = load_history()
            except Exception as exc:
                logger.warning(
                    "Could not load the chat browser history for %s: %s",
                    chat_id, exc,
                )
                loaded = None
            if isinstance(loaded, list):
                history = [
                    message for message in loaded
                    if isinstance(message, dict)
                    and message.get("role") in {"user", "assistant"}
                    and isinstance(message.get("content"), str)
                    and message["content"]
                ]
        conversation = history + [{"role": "user", "content": user_prompt}]
        if save_history is not None:
            self._persist_chat_browser_history(save_history, conversation)

        await emit({
            "type": "status",
            "text": "Starting the browser agent on the shared Chromium...",
        })
        await emit({"type": "browser_agent_started"})

        messages = [
            {
                "role": "system",
                "content": chat_browser_agent_system_prompt(effort),
            },
            *conversation[-CHAT_BROWSER_AGENT_MAX_HISTORY:],
        ]

        async def report_rate_limit_retry(attempt, total):
            await emit({
                "type": "status",
                "text": (
                    "A configured API key hit a temporary rate limit; "
                    f"retrying with another configured key "
                    f"({attempt + 1}/{total})."
                ),
            })

        tool_call_count = 0
        assistant_content = ""
        # Deterministic loop-breaker bookkeeping: how many times each exact
        # (tool, arguments) pair has run this turn. At REPEAT_LIMIT the tools
        # are taken away, so the next round can only produce a final answer —
        # the prompt forbids loops, this guard makes them impossible.
        repeat_counts: dict[str, int] = {}
        forced_answer = False
        for _round in range(CHAT_BROWSER_AGENT_MAX_TOOL_ROUNDS + 1):
            _tokens, _trimmed = fit_messages_to_budget(
                messages,
                CHAT_BROWSER_TOOLS,
            )
            completion_request = {
                "model": self.llm.model,
                "messages": messages,
                "reasoning_effort": effort,
                "stream": True,
                "on_retry": report_rate_limit_retry,
            }
            if not forced_answer:
                completion_request["tools"] = CHAT_BROWSER_TOOLS
                completion_request["tool_choice"] = "auto"
            stream = await self.llm.create_completion(**completion_request)
            content_parts: list[str] = []
            tool_calls_by_index: dict[int, dict] = {}
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    content_parts.append(delta.content)
                    await emit({
                        "type": "browser_agent_delta",
                        "text": delta.content,
                    })
                for call_delta in delta.tool_calls or []:
                    call = tool_calls_by_index.setdefault(
                        call_delta.index,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if call_delta.id:
                        call["id"] = call_delta.id
                    if call_delta.function and call_delta.function.name:
                        call["function"]["name"] += call_delta.function.name
                    if call_delta.function and call_delta.function.arguments:
                        call["function"]["arguments"] += (
                            call_delta.function.arguments
                        )

            assistant_content = "".join(content_parts)
            tool_calls = [
                call for _, call in sorted(tool_calls_by_index.items())
            ]
            assistant_message = {
                "role": "assistant",
                "content": assistant_content or None,
            }
            if tool_calls:
                assistant_message["tool_calls"] = tool_calls
            messages.append(assistant_message)

            if not tool_calls:
                if not assistant_content:
                    raise AgentWorkflowError(
                        "Browser agent returned an empty response"
                    )
                break

            tool_call_count += len(tool_calls)
            for tool_call in tool_calls:
                try:
                    arguments = json.loads(
                        tool_call["function"]["arguments"]
                    )
                except json.JSONDecodeError as exc:
                    raise AgentWorkflowError(
                        "LLM returned invalid browser tool arguments"
                    ) from exc
                tool_name = tool_call["function"]["name"]
                await emit({
                    "type": "status",
                    "text": _browser_tool_status(tool_name),
                })
                activity = {
                    "type": "tool_activity",
                    "activity_id": f"chat-browser-agent:{tool_call_count}",
                    "name": tool_name,
                    "target": _browser_tool_target(arguments),
                    "status": "running",
                }
                args_summary = summarize_tool_args(tool_name, arguments)
                if args_summary:
                    activity["args"] = args_summary
                await emit(activity)
                result = await execute_chat_browser_tool(tool_name, arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": json.dumps(result, ensure_ascii=False)[
                        :CHAT_BROWSER_AGENT_TOOL_RESULT_CHARS
                    ],
                })
                signature = (
                    f"{tool_name}:"
                    + json.dumps(
                        arguments, sort_keys=True, ensure_ascii=False
                    )
                )
                repeats = repeat_counts.get(signature, 0) + 1
                repeat_counts[signature] = repeats
                if repeats >= CHAT_BROWSER_AGENT_REPEAT_LIMIT:
                    # The model is stuck repeating the exact same action:
                    # take the tools away and tell it to answer now, right
                    # inside the tool result it is about to read.
                    forced_answer = True
                    if messages and messages[-1]["role"] == "tool":
                        messages[-1]["content"] += (
                            " | You already ran this exact action "
                            f"{repeats} times. Stop calling tools and answer "
                            "the user now, in one short line: say what you "
                            "did and what is still missing."
                        )
                    await emit({
                        "type": "status",
                        "text": (
                            "The browser agent repeated the same action; "
                            "wrapping up with an answer..."
                        ),
                    })
                finished_activity = {
                    **activity,
                    "status": "error" if isinstance(result, dict) and "error" in result else "completed",
                }
                result_summary = summarize_tool_result(tool_name, result)
                if result_summary:
                    finished_activity["result"] = result_summary
                await emit(finished_activity)

        # The tool-round cap can exhaust with the last round still calling
        # tools and no final answer: refuse to save an empty reply.
        if not assistant_content:
            raise AgentWorkflowError(
                "Browser agent returned an empty response"
            )

        conversation.append({"role": "assistant", "content": assistant_content})
        if save_history is not None:
            self._persist_chat_browser_history(save_history, conversation)
        await emit({
            "type": "browser_agent_message",
            "content": assistant_content,
        })
        return {"content": assistant_content}

    @staticmethod
    def _persist_chat_browser_history(save_history, conversation):
        """Best effort: the chat keeps working when persistence hiccups.

        A shallow copy is passed so handlers that keep the list (tests,
        future callers) are not aliased to the still-growing conversation.
        """
        try:
            save_history(list(conversation))
        except Exception as exc:
            logger.warning("Could not save the chat browser history: %s", exc)

    # --- Google apps lane for the agent window (the Browser tab's Gmail /
    # Tasks / Calendar agent). The main chat now carries the Google tools
    # as normal chat tools (app.server._chat_stream), and the coding
    # agent's own MCP subprocess stays Google-free; this lane runs the
    # Gmail MCP server's own toolset via execute_chat_google_tool and
    # never opens Gmail in the browser. ---

    @staticmethod
    def _persist_chat_google_history(save_history, conversation):
        """Best effort persistence for the agent's Google apps lane."""
        try:
            save_history(list(conversation))
        except Exception as exc:
            logger.warning("Could not save the chat Google history: %s", exc)

    async def _run_google_lane(
        self,
        email: str,
        user_prompt: str,
        effort: str,
        google_client,
        on_event=None,
        load_history=None,
        save_history=None,
        activity_prefix: str = "google-agent",
        record_token_usage=None,
    ):
        """The shared Google apps tool loop (chat window and agent window).

        Mirrors the chat browser lane's shape: bounded tool rounds, a
        deterministic repeat breaker, streamed deltas, and one final
        message event.
        """
        from agents.chat_google_agent import (
            CHAT_GOOGLE_AGENT_MAX_HISTORY,
            CHAT_GOOGLE_AGENT_MAX_TOOL_ROUNDS,
            CHAT_GOOGLE_AGENT_REPEAT_LIMIT,
            CHAT_GOOGLE_AGENT_TOOL_RESULT_CHARS,
            CHAT_GOOGLE_TOOLS,
            chat_google_agent_system_prompt,
            execute_chat_google_tool,
            google_tool_status,
        )

        async def emit(event):
            if on_event is None:
                return
            result = on_event(event)
            if asyncio.iscoroutine(result):
                await result

        history: list[dict] = []
        if load_history is not None:
            try:
                loaded = load_history()
            except Exception as exc:
                logger.warning(
                    "Could not load the Google lane history for %s: %s",
                    email, exc,
                )
                loaded = None
            if isinstance(loaded, list):
                history = [
                    message for message in loaded
                    if isinstance(message, dict)
                    and message.get("role") in {"user", "assistant"}
                    and isinstance(message.get("content"), str)
                    and message["content"]
                ]
        conversation = history + [{"role": "user", "content": user_prompt}]
        if save_history is not None:
            self._persist_chat_google_history(save_history, conversation)

        await emit({
            "type": "status",
            "text": "Starting the Google apps agent...",
        })
        await emit({"type": "google_agent_started"})

        messages = [
            {
                "role": "system",
                "content": chat_google_agent_system_prompt(effort),
            },
            *conversation[-CHAT_GOOGLE_AGENT_MAX_HISTORY:],
        ]

        async def report_rate_limit_retry(attempt, total):
            await emit({
                "type": "status",
                "text": (
                    "A configured API key hit a temporary rate limit; "
                    f"retrying with another configured key "
                    f"({attempt + 1}/{total})."
                ),
            })

        tool_call_count = 0
        assistant_content = ""
        repeat_counts: dict[str, int] = {}
        forced_answer = False
        for _round in range(CHAT_GOOGLE_AGENT_MAX_TOOL_ROUNDS + 1):
            _tokens, _trimmed = fit_messages_to_budget(
                messages,
                CHAT_GOOGLE_TOOLS,
            )
            completion_request = {
                "model": self.llm.model,
                "messages": messages,
                "reasoning_effort": effort,
                "stream": True,
                "on_retry": report_rate_limit_retry,
            }
            if not forced_answer:
                completion_request["tools"] = CHAT_GOOGLE_TOOLS
                completion_request["tool_choice"] = "auto"
            stream = await self.llm.create_completion(**completion_request)
            content_parts: list[str] = []
            tool_calls_by_index: dict[int, dict] = {}
            stream_usage = None
            async for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    stream_usage = usage
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    content_parts.append(delta.content)
                    await emit({
                        "type": "google_agent_delta",
                        "text": delta.content,
                    })
                for call_delta in delta.tool_calls or []:
                    call = tool_calls_by_index.setdefault(
                        call_delta.index,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if call_delta.id:
                        call["id"] = call_delta.id
                    if call_delta.function and call_delta.function.name:
                        call["function"]["name"] += call_delta.function.name
                    if call_delta.function and call_delta.function.arguments:
                        call["function"]["arguments"] += (
                            call_delta.function.arguments
                        )
            if record_token_usage is not None and stream_usage is not None:
                await record_token_usage(stream_usage)

            assistant_content = "".join(content_parts)
            tool_calls = [
                call for _, call in sorted(tool_calls_by_index.items())
            ]
            assistant_message = {
                "role": "assistant",
                "content": assistant_content or None,
            }
            if tool_calls:
                assistant_message["tool_calls"] = tool_calls
            messages.append(assistant_message)

            if not tool_calls:
                if not assistant_content:
                    raise AgentWorkflowError(
                        "Google apps agent returned an empty response"
                    )
                break

            tool_call_count += len(tool_calls)
            for tool_call in tool_calls:
                try:
                    arguments = json.loads(
                        tool_call["function"]["arguments"]
                    )
                except json.JSONDecodeError as exc:
                    raise AgentWorkflowError(
                        "LLM returned invalid Google tool arguments"
                    ) from exc
                if not isinstance(arguments, dict):
                    raise AgentWorkflowError(
                        "Google tool arguments must be a JSON object"
                    )
                tool_name = tool_call["function"]["name"]
                await emit({
                    "type": "status",
                    "text": google_tool_status(tool_name),
                })
                activity = {
                    "type": "tool_activity",
                    "activity_id": f"{activity_prefix}:{tool_call_count}",
                    "name": tool_name,
                    "target": "",
                    "status": "running",
                }
                args_summary = summarize_tool_args(tool_name, arguments)
                if args_summary:
                    activity["args"] = args_summary
                await emit(activity)
                result = await execute_chat_google_tool(
                    tool_name, arguments, google_client
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": json.dumps(result, ensure_ascii=False)[
                        :CHAT_GOOGLE_AGENT_TOOL_RESULT_CHARS
                    ],
                })
                signature = (
                    f"{tool_name}:"
                    + json.dumps(
                        arguments, sort_keys=True, ensure_ascii=False
                    )
                )
                repeats = repeat_counts.get(signature, 0) + 1
                repeat_counts[signature] = repeats
                if repeats >= CHAT_GOOGLE_AGENT_REPEAT_LIMIT:
                    forced_answer = True
                    if messages and messages[-1]["role"] == "tool":
                        messages[-1]["content"] += (
                            " | You already ran this exact action "
                            f"{repeats} times. Stop calling tools and answer "
                            "the user now, in one short line."
                        )
                    await emit({
                        "type": "status",
                        "text": (
                            "The Google apps agent repeated the same action; "
                            "wrapping up with an answer..."
                        ),
                    })
                finished_activity = {
                    **activity,
                    "status": "error" if isinstance(result, dict) and "error" in result else "completed",
                }
                result_summary = summarize_tool_result(tool_name, result)
                if result_summary:
                    finished_activity["result"] = result_summary
                await emit(finished_activity)

        # The tool-round cap can exhaust with no final answer: refuse to
        # save an empty reply.
        if not assistant_content:
            raise AgentWorkflowError(
                "Google apps agent returned an empty response"
            )

        conversation.append({"role": "assistant", "content": assistant_content})
        if save_history is not None:
            self._persist_chat_google_history(save_history, conversation)
        await emit({
            "type": "google_agent_message",
            "content": assistant_content,
        })
        return {"content": assistant_content}

    # --- Agent-window Google apps lane (same toolset, per-agent
    # history saved next to the browser agent's conversation) ---

    def _google_agent_conversation(self, responses: dict) -> list[dict]:
        """Return (creating if needed) the agent's Google lane chat."""
        conversation = responses.get("google_agent")
        if not isinstance(conversation, dict):
            conversation = {}
        messages = conversation.get("messages")
        if not isinstance(messages, list):
            messages = []
        conversation["messages"] = [
            message for message in messages if isinstance(message, dict)
        ]
        responses["google_agent"] = conversation
        return conversation["messages"]

    async def google_agent_state(self, agent_id: str, email: str):
        """The saved Google apps lane conversation for this agent."""
        project = self._get_project(agent_id, email)
        responses = self._load_responses(project)
        conversation = responses.get("google_agent")
        raw = conversation.get("messages") if isinstance(conversation, dict) else None
        if not isinstance(raw, list):
            raw = []
        messages = []
        for message in raw:
            if not isinstance(message, dict):
                continue
            entry = {
                "role": message.get("role")
                if message.get("role") in {"user", "assistant"}
                else "assistant",
                "content": message.get("content") or "",
            }
            messages.append(entry)
        return {"messages": messages}

    async def run_agent_google_agent(
        self,
        agent_id: str,
        email: str,
        user_prompt: str,
        effort: str,
        google_client,
        on_event=None,
    ):
        """Run the agent window's Google apps lane (Browser tab).

        Same lane as the chat window's, but its conversation is saved in
        the agent's state next to the browser agent's. The coding agent
        must not be mid-run (its lock is held while it works).
        """
        async with self._agent_lock(agent_id):
            if self._is_agent_running(agent_id):
                raise AgentWorkflowError(
                    "Wait for the agent to finish before running the "
                    "Google apps agent"
                )
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)
            conversation = self._google_agent_conversation(responses)
            conversation.append({"role": "user", "content": user_prompt})
            self._save_state(agent_id, email, todos, responses)

            def load_history():
                return list(conversation[:-1])

            def save_history(updated):
                conversation[:] = [
                    message for message in updated
                    if isinstance(message, dict)
                ]
                self._save_state(agent_id, email, todos, responses)

            return await self._run_google_lane(
                email,
                user_prompt,
                effort,
                google_client,
                on_event=on_event,
                load_history=load_history,
                save_history=save_history,
                activity_prefix=f"agent-google-agent:{agent_id}",
                record_token_usage=self._token_usage_recorder(agent_id, email),
            )

    async def create_plan(
        self,
        agent_id: str,
        email: str,
        user_prompt: str,
        effort: str,
        on_event=None,
    ):
        async def emit(event):
            if on_event is not None:
                await on_event(event)

        active_task = self._claim_active_run(agent_id)
        try:
            async with self._agent_lock(agent_id):
                project = self._get_project(agent_id, email)
                todos = self._load_todos(project)
                responses = self._load_responses(project)
                history = list(responses["messages"])
                responses["messages"].append({
                    "role": "user",
                    "content": user_prompt,
                })
                self._save_state(agent_id, email, todos, responses)

                async with self._mcp_session(
                    agent_id, responses, email=email
                ) as session:
                    await emit({
                        "type": "status",
                        "text": "Inspecting the saved workspace...",
                    })
                    files = await self._list_workspace(session)
                    await emit({
                        "type": "status",
                        "text": "Planning the implementation tasks...",
                    })

                    async def report_context(token_estimate, trimmed):
                        await emit({
                            "type": "context_window",
                            "estimated_tokens": token_estimate,
                            "budget_tokens": AGENT_CONTEXT_WINDOW_TOKENS,
                            "trimmed": trimmed,
                            "stage": "planning",
                        })

                    async def report_retry(attempt, total):
                        await emit({
                            "type": "status",
                            "text": (
                                "A configured API key hit a temporary rate limit; "
                                f"retrying with another configured key ({attempt + 1}/{total})."
                            ),
                        })

                    saved_plan = self._matching_saved_plan(
                        todos,
                        user_prompt,
                        history,
                    )
                    reused_saved_plan = bool(saved_plan)
                    if reused_saved_plan:
                        tasks = saved_plan
                        for task in tasks:
                            if not task.get("source_prompt"):
                                task["source_prompt"] = user_prompt
                    else:
                        tasks = await self.planner.create_plan(
                            user_prompt,
                            files,
                            history,
                            effort,
                            on_context=report_context,
                            on_retry=report_retry,
                            saved_plan=todos,
                            previous_outputs=list(
                                responses["task_outputs"].values()
                            ),
                            github=self._github_connection(responses),
                            on_usage=self._token_usage_recorder(agent_id, email),
                        )

                if not reused_saved_plan:
                    for task in tasks:
                        task["source_prompt"] = user_prompt
                    todos.extend(tasks)
                plan_heading = "Saved plan:" if reused_saved_plan else "Plan:"
                plan_text = plan_heading + "\n" + "\n".join(
                    f"{index}. {task['title']}"
                    for index, task in enumerate(tasks, 1)
                )
                responses["messages"].append({
                    "role": "assistant",
                    "content": plan_text,
                })
                self._save_state(agent_id, email, todos, responses)
                await emit({"type": "plan", "todos": todos, "text": plan_text})
                saved = await self._checkpoint_and_clear_workspace(agent_id, email)
                if saved:
                    await emit({
                        "type": "workspace_checkpoint",
                        "files": saved["files"],
                        "checkpoint": saved["checkpoint"],
                    })
                project = self._get_project(agent_id, email)
                todos = self._load_todos(project)
                responses = self._load_responses(project)
                result = {
                    "agent_id": agent_id,
                    "todos": todos,
                    "messages": responses["messages"],
                    "files": await self.workspace_storage.list_files(
                        agent_id,
                        responses.get("workspace_snapshot"),
                    ),
                    "selected_files": responses["selected_files"],
                    "workspace_snapshot": responses["workspace_snapshot"],
                }
                await emit({"type": "complete", "result": result})
                return result
        except asyncio.CancelledError:
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)
            message = "Planning was stopped."
            responses["messages"].append({
                "role": "assistant",
                "content": message,
            })
            self._save_state(agent_id, email, todos, responses)
            try:
                await self._checkpoint_and_clear_workspace(agent_id, email)
            except Exception as checkpoint_error:
                logger.exception(
                    "Could not checkpoint workspace after stopping planning %s",
                    agent_id,
                )
                raise AgentWorkflowError(
                    "Planning was stopped, but the workspace could not be saved."
                ) from checkpoint_error
            result = {"stopped": True, "message": message}
            await emit({"type": "stopped", **result})
            return result
        except Exception:
            try:
                await self._checkpoint_and_clear_workspace(agent_id, email)
            except Exception:
                logger.exception(
                    "Could not checkpoint workspace after planning failure %s",
                    agent_id,
                )
            raise
        finally:
            if self._active_runs.get(agent_id) is active_task:
                del self._active_runs[agent_id]

    async def run_prompt(
        self,
        agent_id: str,
        email: str,
        user_prompt: str,
        effort: str,
        on_event=None,
    ):
        task = self._claim_active_run(agent_id)
        try:
            async with self._agent_lock(agent_id):
                return await self._run_prompt(
                    agent_id,
                    email,
                    user_prompt,
                    effort,
                    on_event,
                )
        except asyncio.CancelledError as exc:
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)
            for todo in todos:
                if todo["status"] in {"active", "pending"}:
                    todo["status"] = "cancelled"
            message = str(exc) or "Agent execution was stopped."
            responses["messages"].append({
                "role": "assistant",
                "content": message,
            })
            self._append_event(
                responses,
                "stopped",
                {"message": message, "todos": todos},
            )
            self._save_state(agent_id, email, todos, responses)
            try:
                saved = await self._checkpoint_and_clear_workspace(agent_id, email)
            except Exception as checkpoint_error:
                logger.exception(
                    "Could not checkpoint workspace after stopping agent %s",
                    agent_id,
                )
                raise AgentWorkflowError(
                    "Agent execution was stopped, but the workspace could not be saved."
                ) from checkpoint_error
            else:
                if saved and on_event is not None:
                    await on_event({
                        "type": "workspace_checkpoint",
                        "files": saved["files"],
                        "checkpoint": saved["checkpoint"],
                    })
            if on_event is not None:
                await on_event({
                    "type": "stopped",
                    "message": message,
                    "todos": todos,
                    "messages": responses["messages"],
                })
            return {"stopped": True}
        except Exception:
            try:
                await self._checkpoint_and_clear_workspace(agent_id, email)
            except Exception:
                logger.exception(
                    "Could not checkpoint workspace after agent failure %s",
                    agent_id,
                )
            raise
        finally:
            if self._active_runs.get(agent_id) is task:
                del self._active_runs[agent_id]

    async def stop_run(self, agent_id: str, email: str):
        self._get_project(agent_id, email)
        task = self._active_runs.get(agent_id)
        if task is None or task.done():
            return {"stopping": False}
        task.cancel("Stopped by user")
        return {"stopping": True}

    async def _run_prompt(
        self,
        agent_id: str,
        email: str,
        user_prompt: str,
        effort: str,
        on_event=None,
    ):
        project = self._get_project(agent_id, email)
        todos = self._load_todos(project)
        responses = self._load_responses(project)
        conversation_history = list(responses["messages"])
        browser_check_requested = self._browser_check_requested(user_prompt)
        resumable_statuses = {"pending", "blocked", "cancelled", "active"}
        resumable_tasks = [
            task for task in todos
            if task["status"] in resumable_statuses
        ]
        resume_command = self._is_resume_prompt(user_prompt)
        matching_saved_plan = self._matching_saved_plan(
            todos,
            user_prompt,
            conversation_history,
        )
        resume_requested = (
            bool(resumable_tasks)
            and (resume_command or bool(matching_saved_plan))
        )
        has_resumable_tasks = bool(resumable_tasks)
        responses["messages"].append({"role": "user", "content": user_prompt})
        self._save_state(agent_id, email, todos, responses)
        preview_action_taken = False

        async def emit_event(event):
            nonlocal preview_action_taken
            event_type = event.get("type")
            if event_type in {"preview_started", "preview_stopped"}:
                preview_action_taken = True
            # Live delivery first: the queue put is instant, while the
            # database write no longer sits between the agent and the
            # client's stream.
            if on_event is not None:
                await on_event(event)
            # Transient events (status, response_delta, tool_activity,
            # context_window, workspace_checkpoint) only ever go over the
            # live stream: they used to cost one Supabase UPDATE per token,
            # and replaying thousands of delta events made reconnects
            # slower each run. Anything the UI needs after the fact
            # (assistant messages, plans, task status, previews, the
            # terminal result) is persisted below.
            if event_type in {
                "status",
                "response_delta",
                "tool_activity",
                "context_window",
                "workspace_checkpoint",
                "heartbeat",
            }:
                return
            payload = {
                key: value
                for key, value in event.items()
                if key != "type"
            }
            self._append_event(responses, event_type, payload)
            self._save_state(agent_id, email, todos, responses)

        if resume_command and not has_resumable_tasks:
            message = "The saved plan is already complete; there are no tasks to resume."
            responses["messages"].append({
                "role": "assistant",
                "content": message,
            })
            self._save_state(agent_id, email, todos, responses)
            await emit_event({
                "type": "assistant_message",
                "content": message,
            })
            result = {
                "Response": message,
                "messages": responses["messages"],
                "todos": todos,
                "files": await self.workspace_storage.list_files(
                    agent_id,
                    responses.get("workspace_snapshot"),
                ),
                "selected_files": responses["selected_files"],
                "workspace_snapshot": responses["workspace_snapshot"],
                "events": responses["events"],
                "preview": responses.get("preview"),
            }
            await emit_event({"type": "complete", "result": result})
            return result

        try:
            preview_configuration = None
            preview_detection_error = None
            await emit_event({
                "type": "status",
                "text": "Restoring the saved agent workspace...",
            })
            async with self._mcp_session(
                agent_id, responses, email=email
            ) as session:
                workspace_files = await self._list_workspace(session)

                async def report_context(token_estimate, trimmed):
                    await emit_event({
                        "type": "context_window",
                        "estimated_tokens": token_estimate,
                        "budget_tokens": AGENT_CONTEXT_WINDOW_TOKENS,
                        "trimmed": trimmed,
                        "stage": "planning",
                    })

                async def report_retry(attempt, total):
                    await emit_event({
                        "type": "status",
                        "text": (
                            "A configured API key hit a temporary rate limit; "
                            f"retrying with another configured key ({attempt + 1}/{total})."
                        ),
                    })

                if resume_requested:
                    await emit_event({
                        "type": "status",
                        "text": "Resuming the saved plan from its first unfinished task...",
                    })
                    completed_by_title = {
                        self._task_title_key(task["title"]): task
                        for task in todos
                        if task["status"] == "completed"
                    }
                    for task in todos:
                        if task["status"] in resumable_statuses:
                            completed_match = completed_by_title.get(
                                self._task_title_key(task["title"])
                            )
                            if (
                                completed_match
                                and (
                                    not task.get("source_prompt")
                                    or not completed_match.get("source_prompt")
                                    or task["source_prompt"]
                                    == completed_match["source_prompt"]
                                )
                            ):
                                task["status"] = "completed"
                                task["duplicate_of"] = completed_match["id"]
                                task.pop("error", None)
                                task.pop("blocked_by", None)
                                continue
                        if task["status"] in {"active", "blocked", "cancelled"}:
                            task["status"] = "pending"
                            task.pop("error", None)
                            task.pop("blocked_by", None)
                        if task["status"] == "pending" and not task.get("source_prompt"):
                            task["source_prompt"] = self._last_user_request(
                                conversation_history,
                                user_prompt,
                            )
                    resume_task_ids = {
                        task["id"] for task in matching_saved_plan
                    }
                    tasks_to_execute = [
                        task for task in todos
                        if task["status"] == "pending"
                        and (resume_command or task["id"] in resume_task_ids)
                    ]
                    resume_sources = {
                        task.get("source_prompt")
                        for task in tasks_to_execute
                    }
                    completed_outputs = [
                        output
                        for task in todos
                        if task["status"] == "completed"
                        and (
                            not task.get("source_prompt")
                            or task.get("source_prompt") in resume_sources
                        )
                        and (
                            output := responses["task_outputs"].get(task["id"])
                        )
                    ]
                    self._save_state(agent_id, email, todos, responses)
                    await emit_event({"type": "plan", "todos": todos})
                elif self._request_needs_planning(user_prompt):
                    await emit_event({
                        "type": "status",
                        "text": "Building a detailed plan for this multi-part request...",
                    })
                    try:
                        new_tasks = await self.planner.create_plan(
                            user_prompt,
                            workspace_files,
                            conversation_history,
                            effort,
                            on_context=report_context,
                            on_retry=report_retry,
                            saved_plan=todos,
                            previous_outputs=list(
                                responses["task_outputs"].values()
                            ),
                            on_usage=self._token_usage_recorder(agent_id, email),
                        )
                    except AgentPlanningError as exc:
                        message = f"Could not create an agent plan: {exc}"
                        responses["messages"].append({
                            "role": "assistant",
                            "content": message,
                        })
                        self._append_event(responses, "error", {"message": message})
                        self._save_state(agent_id, email, todos, responses)
                        raise
                    for task in new_tasks:
                        task["source_prompt"] = user_prompt
                    todos.extend(new_tasks)
                    tasks_to_execute = new_tasks
                    completed_outputs = list(
                        responses["task_outputs"].values()
                    )[-12:]
                    plan_text = "Plan:\n" + "\n".join(
                        f"{index}. {task['title']}"
                        for index, task in enumerate(new_tasks, 1)
                    )
                    responses["messages"].append({
                        "role": "assistant",
                        "content": plan_text,
                    })
                    self._save_state(agent_id, email, todos, responses)
                    await emit_event({
                        "type": "plan",
                        "todos": todos,
                        "text": plan_text,
                    })
                else:
                    await emit_event({
                        "type": "status",
                        "text": "Using a focused one-step plan for this small request...",
                    })
                    quick_task = self._make_quick_task(user_prompt)
                    todos.append(quick_task)
                    tasks_to_execute = [quick_task]
                    completed_outputs = list(
                        responses["task_outputs"].values()
                    )[-12:]
                    plan_text = (
                        "Quick plan:\n"
                        f"1. {quick_task['title']}"
                    )
                    responses["messages"].append({
                        "role": "assistant",
                        "content": plan_text,
                    })
                    self._save_state(agent_id, email, todos, responses)
                    await emit_event({
                        "type": "plan",
                        "todos": todos,
                        "text": plan_text,
                    })

                tools_response = await session.list_tools()
                agent_tools = [
                    tool for tool in tools_response.tools
                    if tool.name not in {"read_file_bytes", "write_file_bytes"}
                ]

                async def checkpoint_workspace():
                    files, checkpoint = await self._checkpoint_workspace_safe(
                        session,
                        agent_id,
                        email,
                        todos,
                        responses,
                        emit_event,
                    )
                    await emit_event({
                        "type": "workspace_checkpoint",
                        "files": files,
                        "checkpoint": checkpoint,
                    })
                    return files, checkpoint

                async def record_response(content):
                    responses["messages"].append({
                        "role": "assistant",
                        "content": content,
                    })
                    self._save_state(agent_id, email, todos, responses)
                    await emit_event({
                        "type": "assistant_message",
                        "content": content,
                    })

                for index, task in enumerate(tasks_to_execute):
                    task["status"] = "active"
                    self._save_state(agent_id, email, todos, responses)
                    await emit_event({"type": "task_status", "task": task})
                    try:
                        output = await self._execute_task(
                            session,
                            agent_tools,
                            task,
                            task.get("source_prompt") or user_prompt,
                            effort,
                            completed_outputs,
                            conversation_history[-12:],
                            emit_event,
                            record_response,
                            checkpoint_workspace,
                            todos,
                            github_connection=self._github_connection(responses),
                            record_token_usage=self._token_usage_recorder(agent_id, email),
                            ask_user_key=f"agent:{agent_id}",
                        )
                        files, checkpoint = await checkpoint_workspace()
                    except (AgentWorkflowError, APIError, McpError, ValueError) as exc:
                        task["status"] = "blocked"
                        task["error"] = str(exc)
                        for waiting_task in tasks_to_execute[index + 1:]:
                            waiting_task["status"] = "blocked"
                            waiting_task["blocked_by"] = task["id"]
                        responses["messages"].append({
                            "role": "assistant",
                            "content": f"Execution stopped at '{task['title']}': {exc}",
                        })
                        self._save_state(agent_id, email, todos, responses)
                        await emit_event({"type": "plan", "todos": todos})
                        raise AgentWorkflowError(
                            f"Task '{task['title']}' failed: {exc}"
                        ) from exc

                    task["status"] = "completed"
                    task_output = {
                        "title": task["title"],
                        "output": output,
                    }
                    responses["task_outputs"][task["id"]] = task_output
                    completed_outputs.append(task_output)
                    self._save_state(agent_id, email, todos, responses)
                    await emit_event({"type": "task_status", "task": task})

                final_response = "\n\n".join(
                    f"{item['title']}: {item['output']}"
                    for item in completed_outputs
                )
                try:
                    preview_configuration = await self._detect_preview_command(
                        session,
                        files if tasks_to_execute else workspace_files,
                    )
                except AgentWorkflowError as exc:
                    preview_detection_error = str(exc)
                result = {
                    "Response": final_response,
                    "messages": responses["messages"],
                    "todos": todos,
                    "files": files if tasks_to_execute else workspace_files,
                    "selected_files": responses["selected_files"],
                    "workspace_snapshot": responses["workspace_snapshot"],
                    "events": responses["events"],
                }

            if responses.get("preview"):
                result["preview"] = responses["preview"]
            elif preview_configuration and not preview_action_taken:
                await emit_event({
                    "type": "status",
                    "text": "Starting the completed project preview",
                })
                try:
                    preview = await self._start_preview(
                        agent_id,
                        email,
                        preview_configuration["command"],
                        install_command=preview_configuration["install_command"],
                        cwd=preview_configuration["cwd"],
                    )
                except (
                    AgentWorkflowError,
                    WorkspaceStorageError,
                    APIError,
                    McpError,
                    ValueError,
                    RuntimeError,
                    OSError,
                    TimeoutError,
                ) as exc:
                    result["preview"] = None
                    await emit_event({
                        "type": "preview_error",
                        "message": f"Project work is complete, but preview startup failed: {exc}",
                    })
                else:
                    responses["preview"] = preview
                    result["preview"] = preview
                    await emit_event({
                        "type": "preview_started",
                        "preview": preview,
                    })
            elif preview_detection_error and not preview_action_taken:
                result["preview"] = None
                await emit_event({
                    "type": "preview_error",
                    "message": preview_detection_error,
                })
            elif not preview_action_taken:
                result["preview"] = None
                await emit_event({
                    "type": "preview_unavailable",
                    "message": (
                        "No package.json start script or index.html was found. "
                        "Select the Browser tab to retry a detected local preview."
                    ),
                })
            else:
                result["preview"] = None

            if browser_check_requested:
                preview = result.get("preview")
                if preview:
                    await emit_event({
                        "type": "status",
                        "text": "Checking the running project with browser tools",
                    })
                    try:
                        browser_output, files, checkpoint = await self._run_browser_check(
                            agent_id,
                            email,
                            user_prompt,
                            effort,
                            preview,
                            on_event,
                        )
                    except (
                        AgentWorkflowError,
                        WorkspaceStorageError,
                        APIError,
                        McpError,
                        ValueError,
                        RuntimeError,
                        OSError,
                        TimeoutError,
                    ) as exc:
                        project = self._get_project(agent_id, email)
                        todos = self._load_todos(project)
                        responses = self._load_responses(project)
                        for task in reversed(todos):
                            if (
                                task.get("title") == "Checking the project in the browser"
                                and task.get("status") == "active"
                            ):
                                task["status"] = "blocked"
                                task["error"] = str(exc)
                                await emit_event({
                                    "type": "task_status",
                                    "task": task,
                                })
                                break
                        message = f"Browser verification could not complete: {exc}"
                        responses["messages"].append({
                            "role": "assistant",
                            "content": message,
                        })
                        self._save_state(agent_id, email, todos, responses)
                        await emit_event({
                            "type": "assistant_message",
                            "content": message,
                        })
                    else:
                        project = self._get_project(agent_id, email)
                        todos = self._load_todos(project)
                        responses = self._load_responses(project)
                        result["Response"] += (
                            "\n\nBrowser verification: " + browser_output
                        )
                        result["files"] = files
                        result["workspace_snapshot"] = checkpoint
                else:
                    await emit_event({
                        "type": "browser_error",
                        "message": (
                            "Browser checks were requested, but no project preview "
                            "could be started."
                        ),
                    })

            if not responses.get("preview"):
                saved = await self._checkpoint_and_clear_workspace(
                    agent_id,
                    email,
                )
                if saved:
                    result["files"] = saved["files"]
                    result["workspace_snapshot"] = saved["checkpoint"]
                    await emit_event({
                        "type": "workspace_checkpoint",
                        "files": saved["files"],
                        "checkpoint": saved["checkpoint"],
                    })

            result["preview"] = responses.get("preview")
            result["messages"] = responses["messages"]
            result["todos"] = todos
            result["selected_files"] = responses["selected_files"]
            result["workspace_snapshot"] = responses["workspace_snapshot"]
            result["events"] = responses["events"]
            await emit_event({"type": "complete", "result": result})
            return result
        except AgentPlanningError as exc:
            raise AgentWorkflowError(f"Could not create an agent plan: {exc}") from exc

    async def run_task(
        self,
        agent_id: str,
        email: str,
        task_id: str,
        effort: str,
        on_event=None,
    ):
        active_task = self._claim_active_run(agent_id)
        try:
            async with self._agent_lock(agent_id):
                return await self._run_single_task(
                    agent_id,
                    email,
                    task_id,
                    effort,
                    on_event,
                )
        except asyncio.CancelledError as exc:
            project = self._get_project(agent_id, email)
            todos = self._load_todos(project)
            responses = self._load_responses(project)
            task = next((item for item in todos if item["id"] == task_id), None)
            if task and task["status"] == "active":
                task["status"] = "cancelled"
            message = str(exc) or "Agent task was stopped."
            responses["messages"].append({
                "role": "assistant",
                "content": message,
            })
            self._append_event(
                responses,
                "stopped",
                {"message": message, "todos": todos},
            )
            self._save_state(agent_id, email, todos, responses)
            try:
                await self._checkpoint_and_clear_workspace(agent_id, email)
            except Exception as checkpoint_error:
                logger.exception(
                    "Could not checkpoint workspace after stopping task %s",
                    task_id,
                )
                raise AgentWorkflowError(
                    "Task was stopped, but the workspace could not be saved."
                ) from checkpoint_error
            if on_event is not None:
                await on_event({
                    "type": "stopped",
                    "message": message,
                    "todos": todos,
                    "messages": responses["messages"],
                })
            return {"stopped": True}
        except Exception:
            try:
                await self._checkpoint_and_clear_workspace(agent_id, email)
            except Exception:
                logger.exception(
                    "Could not checkpoint workspace after task failure %s",
                    task_id,
                )
            raise
        finally:
            if self._active_runs.get(agent_id) is active_task:
                del self._active_runs[agent_id]

    async def _run_single_task(
        self,
        agent_id: str,
        email: str,
        task_id: str,
        effort: str,
        on_event=None,
    ):
        project = self._get_project(agent_id, email)
        todos = self._load_todos(project)
        responses = self._load_responses(project)
        task = next((item for item in todos if item["id"] == task_id), None)
        if task is None:
            raise HTTPException(status_code=404, detail="Agent task not found")
        if task["status"] not in {"pending", "blocked", "cancelled"}:
            raise AgentWorkflowError("Only pending or stopped tasks can be run")
        user_prompt = task.get("source_prompt")
        if not isinstance(user_prompt, str) or not user_prompt:
            user_prompt = self._last_user_request(
                responses["messages"],
                "",
            )
        if not user_prompt:
            raise AgentWorkflowError("This task has no associated user request")
        history = list(responses["messages"])
        previous_outputs = [
            output
            for other in todos
            if other["status"] == "completed"
            and (output := responses["task_outputs"].get(other["id"]))
        ]

        async def emit_event(event):
            event_type = event.get("type")
            if event_type not in {
                "status",
                "response_delta",
                "workspace_checkpoint",
                "context_window",
                "tool_activity",
                # ask_user is transient: the question card is only live
                # while a run actually waits for the answer.
                "ask_user",
            }:
                self._append_event(
                    responses,
                    event_type,
                    {key: value for key, value in event.items() if key != "type"},
                )
                self._save_state(agent_id, email, todos, responses)
            if on_event is not None:
                await on_event(event)

        async def record_response(content):
            responses["messages"].append({
                "role": "assistant",
                "content": content,
            })
            self._save_state(agent_id, email, todos, responses)
            await emit_event({
                "type": "assistant_message",
                "content": content,
            })

        task["status"] = "active"
        task.pop("error", None)
        task.pop("blocked_by", None)
        self._save_state(agent_id, email, todos, responses)
        await emit_event({"type": "task_status", "task": task})
        await emit_event({"type": "status", "text": f"Running task: {task['title']}"})

        async with self._mcp_session(
            agent_id, responses, email=email
        ) as session:
            tools = await session.list_tools()
            agent_tools = [
                tool for tool in tools.tools
                if tool.name not in {"read_file_bytes", "write_file_bytes"}
            ]

            async def checkpoint_workspace():
                files, checkpoint = await self._checkpoint_workspace_safe(
                    session,
                    agent_id,
                    email,
                    todos,
                    responses,
                    emit_event,
                )
                await emit_event({
                    "type": "workspace_checkpoint",
                    "files": files,
                    "checkpoint": checkpoint,
                })
                return files, checkpoint

            try:
                output = await self._execute_task(
                    session,
                    agent_tools,
                    task,
                    user_prompt,
                    effort,
                    previous_outputs,
                    history[-12:],
                    emit_event,
                    record_response,
                    checkpoint_workspace,
                    todos,
                    github_connection=self._github_connection(responses),
                    record_token_usage=self._token_usage_recorder(agent_id, email),
                    ask_user_key=f"agent:{agent_id}",
                )
                files, checkpoint = await checkpoint_workspace()
            except (AgentWorkflowError, APIError, McpError, ValueError) as exc:
                task["status"] = "blocked"
                task["error"] = str(exc)
                self._save_state(agent_id, email, todos, responses)
                await emit_event({"type": "task_status", "task": task})
                raise AgentWorkflowError(
                    f"Task '{task['title']}' failed: {exc}"
                ) from exc

            task["status"] = "completed"
            task_output = {"title": task["title"], "output": output}
            responses["task_outputs"][task_id] = task_output
            self._save_state(agent_id, email, todos, responses)
            await emit_event({"type": "task_status", "task": task})
            preview_configuration = None
            if not any(
                item["status"] == "pending"
                for item in todos
                if item["id"] != task_id
            ):
                preview_configuration = await self._detect_preview_command(
                    session,
                    files,
                )

        if preview_configuration and not responses.get("preview"):
            try:
                preview = await self._start_preview(
                    agent_id,
                    email,
                    preview_configuration["command"],
                    install_command=preview_configuration["install_command"],
                    cwd=preview_configuration["cwd"],
                )
            except (AgentWorkflowError, ValueError, OSError, TimeoutError) as exc:
                await emit_event({
                    "type": "preview_error",
                    "message": f"Task completed, but preview startup failed: {exc}",
                })
            else:
                responses["preview"] = preview
                await emit_event({"type": "preview_started", "preview": preview})

        if not responses.get("preview"):
            saved = await self._checkpoint_and_clear_workspace(agent_id, email)
            if saved:
                files = saved["files"]
                checkpoint = saved["checkpoint"]
                await emit_event({
                    "type": "workspace_checkpoint",
                    "files": files,
                    "checkpoint": checkpoint,
                })

        project = self._get_project(agent_id, email)
        todos = self._load_todos(project)
        responses = self._load_responses(project)
        result = {
            "Response": output,
            "messages": responses["messages"],
            "todos": todos,
            "files": files,
            "selected_files": responses["selected_files"],
            "workspace_snapshot": responses["workspace_snapshot"],
            "events": responses["events"],
            "preview": responses["preview"],
        }
        await emit_event({"type": "complete", "result": result})
        return result
