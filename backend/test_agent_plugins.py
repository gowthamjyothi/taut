"""Regression tests for the per-agent plugin wiring.

The plugin picker in the agent window sends a `plugins` list with run
requests, and the enabled plugins decide which optional MCP tools the
TAUT MCP server registers (web_search / web_read for the "web" plugin).
These tests pin the wiring end to end:

1. `_agent_plugins` normalizes the stored selection.
2. `save_plugins` persists it and rejects unknown ids.
3. `get_state` reports it so the UI can restore the picker.
4. `_mcp_session` forwards `TAUT_WEB_ENABLED` to the MCP server.
5. The real MCP server registers web tools only when the plugin is on.
"""

import asyncio
import shutil
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from agents.manager import AGENT_PLUGIN_IDS, AgentManager, WORKSPACES_DIR
from agents.local_preview import LocalPreviewManager


def _manager_without_init():
    """An AgentManager instance that skipped heavy __init__ dependencies."""
    manager = object.__new__(AgentManager)
    manager._agent_locks = {}
    manager._active_runs = {}
    manager.local_previews = LocalPreviewManager()
    return manager


class AgentPluginsNormalizationTests(unittest.TestCase):
    def test_agent_plugins_filters_unknown_ids_and_sorts(self):
        responses = {"plugins": ["web", "nope", "github", "web", 7]}
        self.assertEqual(
            AgentManager._agent_plugins(responses),
            ["github", "web"],
        )

    def test_agent_plugins_defaults_to_empty(self):
        self.assertEqual(AgentManager._agent_plugins({}), [])
        self.assertEqual(AgentManager._agent_plugins({"plugins": "web"}), [])
        self.assertEqual(AgentManager._agent_plugins({"plugins": None}), [])

    def test_load_responses_defaults_plugins(self):
        for project in ({"responses": None}, {"responses": []}, {"responses": {}}):
            normalized = AgentManager._load_responses(project)
            self.assertEqual(normalized["plugins"], [])

    def test_load_responses_round_trips_stored_plugins(self):
        project = {"responses": {"plugins": ["web"]}}
        self.assertEqual(
            AgentManager._load_responses(project)["plugins"],
            ["web"],
        )

    def test_known_plugin_ids_cover_catalog(self):
        # The catalog from app.github_app.plugin_catalog() uses these ids;
        # keep the accepted set in sync with it.
        from app.github_app import plugin_catalog

        catalog_ids = {plugin["id"] for plugin in plugin_catalog()}
        self.assertEqual(catalog_ids, AGENT_PLUGIN_IDS)


class SavePluginsTests(unittest.IsolatedAsyncioTestCase):
    async def test_save_plugins_drops_retired_or_unknown_ids(self):
        # Retired plugins (google moved to the Browser tab's Google apps
        # lane) and unknown ids are dropped silently instead of being
        # rejected: a stale selection saved before a retirement must
        # not brick the agent's next run.
        manager = _manager_without_init()
        loaded = {"messages": [], "events": [], "plugins": []}
        with (
            patch.object(
                AgentManager,
                "_get_project",
                return_value={"id": "agent-1"},
            ),
            patch.object(AgentManager, "_load_todos", return_value=[]),
            patch.object(
                AgentManager, "_load_responses", return_value=loaded
            ),
            patch.object(AgentManager, "_save_state"),
        ):
            result = await manager.save_plugins(
                "agent-1", "user@example.test",
                ["web", "google", "nope"],
            )
        self.assertEqual(result, {"plugins": ["web"]})

    async def test_save_plugins_still_rejects_non_lists(self):
        manager = _manager_without_init()
        with self.assertRaises(HTTPException) as raised:
            await manager.save_plugins(
                "agent-1", "user@example.test", "web"
            )
        self.assertEqual(raised.exception.status_code, 400)

    async def test_save_plugins_persists_normalized_selection(self):
        manager = _manager_without_init()
        loaded = {"messages": [], "events": [], "plugins": []}
        saved = {}

        with (
            patch.object(
                AgentManager,
                "_get_project",
                return_value={"id": "agent-1"},
            ),
            patch.object(
                AgentManager, "_load_todos", return_value=[]
            ) as load_todos,
            patch.object(
                AgentManager, "_load_responses", return_value=loaded
            ) as load_responses,
            patch.object(
                AgentManager, "_save_state"
            ) as save_state,
        ):
            result = await manager.save_plugins(
                "agent-1", "user@example.test", ["web", "github", "web"]
            )

        self.assertEqual(result, {"plugins": ["github", "web"]})
        self.assertEqual(loaded["plugins"], ["github", "web"])
        save_state.assert_called_once()
        # A plugins_changed event is recorded so reconnecting UIs see it.
        event = loaded["events"][-1]
        self.assertEqual(event["type"], "plugins_changed")
        self.assertEqual(event["payload"], {"plugins": ["github", "web"]})

    def test_state_response_reports_plugins(self):
        responses = {
            "messages": [],
            "task_outputs": {},
            "events": [],
            "selected_files": [],
            "plugins": ["web"],
            "preview": None,
            "workspace_snapshot": None,
        }
        state = AgentManager._state_response(
            {"id": "agent-1", "title": "Agent"},
            [],
            responses,
            [],
            None,
            running=False,
        )
        self.assertEqual(state["plugins"], ["web"])


class CapturedParams:
    """Stand-in for StdioServerParameters that records the spawn env."""

    last = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        CapturedParams.last = self


@asynccontextmanager
async def _fake_stdio_client(server_params, errlog=None):
    yield SimpleNamespace(), SimpleNamespace()


class _FakeSession:
    def __init__(self, read, write):
        self.read = read
        self.write = write

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def initialize(self):
        return None


class McpSpawnEnvTests(unittest.IsolatedAsyncioTestCase):
    async def _spawn_env(self, responses):
        manager = _manager_without_init()
        workspace = Path("/tmp/workspaces") / "agent-plugins-env"
        with (
            patch.object(
                AgentManager,
                "_restore_local_workspace",
                new=AsyncMock(),
            ),
            patch.object(
                AgentManager, "_workspace_path", return_value=workspace
            ),
            patch("agents.manager.StdioServerParameters", CapturedParams),
            patch("agents.manager.stdio_client", _fake_stdio_client),
            patch("agents.manager.ClientSession", _FakeSession),
        ):
            async with manager._mcp_session(
                "agent-plugins-env", responses
            ) as session:
                self.assertIsNotNone(session)
        return CapturedParams.last.kwargs["env"]

    async def test_web_plugin_enables_web_tools_env(self):
        env = await self._spawn_env({"plugins": ["web"]})
        self.assertEqual(env["TAUT_WEB_ENABLED"], "true")

    async def test_disabled_web_plugin_disables_web_tools_env(self):
        env = await self._spawn_env({"plugins": ["github"]})
        self.assertEqual(env["TAUT_WEB_ENABLED"], "false")

    async def test_no_plugins_disables_web_tools_env(self):
        env = await self._spawn_env({})
        self.assertEqual(env["TAUT_WEB_ENABLED"], "false")


class McpServerWebToolsIntegrationTests(unittest.IsolatedAsyncioTestCase):
    """Spawn the real MCP server and list its tools for both states."""

    AGENT_ID = "agent-plugins-itest"

    async def _list_tool_names(self, responses):
        manager = _manager_without_init()
        workspace = WORKSPACES_DIR / self.AGENT_ID
        try:
            with patch.object(
                AgentManager,
                "_restore_local_workspace",
                new=AsyncMock(),
            ):
                async with manager._mcp_session(
                    self.AGENT_ID, responses
                ) as session:
                    listing = await session.list_tools()
            return {tool.name for tool in listing.tools}
        finally:
            if workspace.exists():
                shutil.rmtree(workspace, ignore_errors=True)

    async def test_web_tools_registered_when_plugin_enabled(self):
        tools = await self._list_tool_names({"plugins": ["web"]})
        self.assertIn("web_search", tools)
        self.assertIn("web_read", tools)

    async def test_web_tools_absent_when_plugin_disabled(self):
        tools = await self._list_tool_names({"plugins": ["github"]})
        self.assertNotIn("web_search", tools)
        self.assertNotIn("web_read", tools)
        # File tools stay registered either way: the agent loop must work.
        self.assertIn("list_files", tools)


class _FakeGoogleTable:
    def __init__(self, rows=None):
        self.rows = rows if rows is not None else []

    def select(self, *_columns):
        return self

    def eq(self, *_args):
        return self

    def limit(self, _count):
        return self

    def execute(self):
        return SimpleNamespace(data=self.rows)


class McpServerGoogleToolsIntegrationTests(unittest.IsolatedAsyncioTestCase):
    """Spawn the real MCP server and list its tools.

    The google plugin is retired: the coding agent's MCP subprocess must
    never expose the Gmail / Tasks / Calendar tools anymore — that
    capability moved to the Browser tab's Google apps lane. Even a
    legacy agent with "google" still saved, a configured client, and a
    stored refresh token registers nothing.
    """

    AGENT_ID = "agent-google-itest"

    async def _list_tool_names(self, responses, google_rows=None):
        manager = _manager_without_init()
        manager.db = SimpleNamespace(
            table=lambda _name: _FakeGoogleTable(google_rows)
        )
        workspace = WORKSPACES_DIR / self.AGENT_ID
        try:
            with (
                patch.object(
                    AgentManager,
                    "_restore_local_workspace",
                    new=AsyncMock(),
                ),
                patch.dict(
                    "os.environ",
                    {
                        "google_client_id": "cid",
                        "google_client_secret": "csecret",
                    },
                    clear=False,
                ),
            ):
                async with manager._mcp_session(
                    self.AGENT_ID, responses, email="user@example.test"
                ) as session:
                    listing = await session.list_tools()
            return {tool.name for tool in listing.tools}
        finally:
            if workspace.exists():
                shutil.rmtree(workspace, ignore_errors=True)

    async def test_google_tools_absent_even_for_legacy_plugin_and_login(self):
        tools = await self._list_tool_names(
            {"plugins": ["google", "web"]},
            google_rows=[{"email": "user@example.test", "refresh_token": "rt"}],
        )
        for name in (
            "gmail_search",
            "gmail_read",
            "gmail_send",
            "gmail_reply",
            "tasks_list",
            "tasks_create",
            "tasks_complete",
            "calendar_list_events",
            "calendar_create_event",
        ):
            self.assertNotIn(name, tools)
        # The coding agent's real tools still register.
        self.assertIn("web_search", tools)

    async def test_web_tools_register_when_the_plugin_is_on(self):
        tools = await self._list_tool_names(
            {"plugins": ["web"]},
            google_rows=[{"email": "user@example.test", "refresh_token": "rt"}],
        )
        self.assertIn("web_search", tools)
        self.assertIn("web_read", tools)
        self.assertNotIn("gmail_search", tools)


if __name__ == "__main__":
    unittest.main()
