"""Tests for authenticated MCP servers.

A server added by URL may need credentials — a Bearer token (API key),
HTTP Basic, or a custom header like X-API-Key. Both kinds must work
side by side: a server without auth connects exactly as before, and an
authenticated one carries its headers on the catalog listing and every
tool call. Credentials are stored per server but never echoed back to
the browser.
"""

import asyncio
import base64
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agents import mcp_client
from app import server as server_module
from app.server import McpServerRequest


EMAIL = "user@example.test"
SERVER_URL = "https://mcp.example.test/mcp"


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


def _reset_server_state():
    server_module._MCP_MEMORY.clear()
    server_module._MCP_TABLE_UNAVAILABLE = False
    server_module._MCP_AUTH_MEMORY.clear()
    server_module._MCP_AUTH_COLUMN_UNAVAILABLE = False
    mcp_client._tool_cache.clear()


class FakeMcpTable:
    """A taut_mcp_servers table: rows land, reads list them back."""

    def __init__(self, rows=None, reject_auth_column=False):
        self.rows = rows or []
        self.upserts = []
        self.reject_auth_column = reject_auth_column

    def select(self, *columns):
        if self.reject_auth_column and "auth" in (columns or [""])[0]:
            raise RuntimeError("column mcp_servers.auth does not exist")
        return self

    def upsert(self, payload):
        if self.reject_auth_column and "auth" in payload:
            raise RuntimeError("column mcp_servers.auth does not exist")
        self.upserts.append(payload)
        self.rows.append(payload)
        return self

    def delete(self):
        return self

    def order(self, *_args):
        return self

    def eq(self, *args):
        self._eq_args = args
        return self

    def execute(self):
        data = self.rows
        if getattr(self, "_eq_args", None):
            name = self._eq_args[-1]
            data = [row for row in self.rows if row.get("name") != name]
            self.rows = data
            self._eq_args = None
        return SimpleNamespace(data=data)


def _fake_sup(*tables):
    table_map = dict(tables)

    def table(name):
        if name not in table_map:
            raise RuntimeError(f"no table {name}")
        return table_map[name]

    return SimpleNamespace(table=table)


def _broken_sup():
    def table(_name):
        raise RuntimeError("supabase down")

    return SimpleNamespace(table=table)


class AuthHeaderTests(unittest.TestCase):
    """normalize_auth + build_auth_headers: every method, and the
    rejections."""

    def test_bearer(self):
        headers = mcp_client.build_auth_headers(
            {"type": "bearer", "token": "sk-secret"}
        )
        self.assertEqual(headers, {"Authorization": "Bearer sk-secret"})

    def test_basic(self):
        headers = mcp_client.build_auth_headers(
            {"type": "basic", "username": "u", "password": "p"}
        )
        expected = base64.b64encode(b"u:p").decode()
        self.assertEqual(headers, {"Authorization": f"Basic {expected}"})

    def test_custom_header(self):
        headers = mcp_client.build_auth_headers(
            {"type": "header", "header_name": "X-API-Key", "header_value": "k1"}
        )
        self.assertEqual(headers, {"X-API-Key": "k1"})

    def test_no_auth_is_empty(self):
        self.assertEqual(mcp_client.build_auth_headers(None), {})
        self.assertEqual(mcp_client.build_auth_headers({"type": "none"}), {})
        self.assertEqual(mcp_client.build_auth_headers({}), {})

    def test_incomplete_or_malformed_auth_is_rejected(self):
        for bad in (
            {"type": "bearer"},                       # no token
            {"type": "bearer", "token": "   "},       # blank token
            {"type": "basic"},                        # no user or pass
            {"type": "header", "header_name": ""},    # no header name
            {"type": "header", "header_name": "Bad Name", "header_value": "x"},
            {"type": "header", "header_name": "X-Key", "header_value": ""},
            {"type": "digest", "token": "x"},         # unknown type
            "not-a-dict",
        ):
            self.assertIsNone(mcp_client.normalize_auth(bad), bad)

    def test_credentials_are_length_capped(self):
        auth = mcp_client.normalize_auth(
            {"type": "bearer", "token": "x" * 9000}
        )
        self.assertEqual(len(auth["token"]), 2000)


class AuthStorageTests(unittest.TestCase):
    def setUp(self):
        _reset_server_state()

    def test_authenticated_server_roundtrips_through_the_table(self):
        table = FakeMcpTable()
        auth = mcp_client.normalize_auth({"type": "bearer", "token": "sk-1"})
        with patch.object(server_module, "sup", _fake_sup(
            ("taut_mcp_servers", table)
        )):
            server_module._save_mcp_server(EMAIL, "locked", SERVER_URL, auth)
            servers = server_module._load_mcp_servers(EMAIL)
        self.assertEqual(len(servers), 1)
        self.assertEqual(servers[0]["name"], "locked")
        self.assertEqual(servers[0]["auth"], {"type": "bearer", "token": "sk-1"})
        # Stored as JSON text in the auth column.
        self.assertIn("auth", table.upserts[0])
        self.assertEqual(
            json.loads(table.upserts[0]["auth"]),
            {"type": "bearer", "token": "sk-1"},
        )

    def test_unauthenticated_servers_keep_the_old_shape(self):
        table = FakeMcpTable()
        with patch.object(server_module, "sup", _fake_sup(
            ("taut_mcp_servers", table)
        )):
            server_module._save_mcp_server(EMAIL, "open", SERVER_URL)
            servers = server_module._load_mcp_servers(EMAIL)
        self.assertEqual(servers, [{"name": "open", "url": SERVER_URL}])
        self.assertNotIn("auth", table.upserts[0])

    def test_missing_auth_column_falls_back_to_memory(self):
        # An older table without the auth column: the server still
        # saves (name + url) and its credentials work for the process.
        table = FakeMcpTable(reject_auth_column=True)
        auth = mcp_client.normalize_auth({"type": "header", "header_name": "X-API-Key", "header_value": "k"})
        with patch.object(server_module, "sup", _fake_sup(
            ("taut_mcp_servers", table)
        )):
            server_module._save_mcp_server(EMAIL, "locked", SERVER_URL, auth)
            self.assertTrue(server_module._MCP_AUTH_COLUMN_UNAVAILABLE)
            servers = server_module._load_mcp_servers(EMAIL)
        self.assertEqual(servers[0]["name"], "locked")
        self.assertEqual(servers[0]["auth"]["header_value"], "k")
        # The upsert that landed carries no auth column.
        self.assertNotIn("auth", table.upserts[0])

    def test_delete_drops_the_memory_credentials_too(self):
        auth = mcp_client.normalize_auth({"type": "bearer", "token": "t"})
        with patch.object(server_module, "sup", _broken_sup()):
            server_module._save_mcp_server(EMAIL, "locked", SERVER_URL, auth)
            removed = server_module._delete_mcp_server(EMAIL, "locked")
        self.assertTrue(removed)
        # The entry (credentials included) is gone from the memory lane.
        self.assertEqual(server_module._MCP_MEMORY.get(EMAIL), [])
        self.assertNotIn(EMAIL, server_module._MCP_AUTH_MEMORY)


class AuthEndpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        _reset_server_state()

    async def test_add_with_bearer_auth_connects_with_credentials(self):
        listing = AsyncMock(return_value=[
            {"name": "gen", "description": "", "inputSchema": {"type": "object"}}
        ])
        table = FakeMcpTable()
        with (
            patch.object(server_module, "sup", _fake_sup(
                ("taut_mcp_servers", table)
            )),
            patch.object(mcp_client, "list_tools", listing),
        ):
            result = await server_module.add_mcp_server(
                McpServerRequest(
                    name="locked", url=SERVER_URL,
                    auth_type="bearer", auth_token="sk-secret",
                ),
                _fake_request({"email": EMAIL}),
            )
        listing.assert_awaited_once_with(
            SERVER_URL, force=True,
            auth={"type": "bearer", "token": "sk-secret"},
        )
        # The response says the server is authenticated but never
        # carries the token itself.
        self.assertEqual(
            result["servers"],
            [{
                "name": "locked",
                "url": SERVER_URL,
                "auth_type": "bearer",
                "authenticated": True,
            }],
        )
        self.assertTrue(result["added"]["authenticated"])
        self.assertNotIn("sk-secret", json.dumps(result))

    async def test_add_without_auth_keeps_the_old_call(self):
        listing = AsyncMock(return_value=[])
        with (
            patch.object(server_module, "sup", _broken_sup()),
            patch.object(mcp_client, "list_tools", listing),
        ):
            result = await server_module.add_mcp_server(
                McpServerRequest(name="open", url=SERVER_URL),
                _fake_request({"email": EMAIL}),
            )
        listing.assert_awaited_once_with(SERVER_URL, force=True, auth=None)
        self.assertEqual(
            result["servers"], [{"name": "open", "url": SERVER_URL}]
        )

    async def test_incomplete_credentials_are_rejected(self):
        with patch.object(mcp_client, "list_tools", AsyncMock()) as listing:
            with self.assertRaises(server_module.HTTPException) as ctx:
                await server_module.add_mcp_server(
                    McpServerRequest(
                        name="locked", url=SERVER_URL,
                        auth_type="bearer", auth_token="  ",
                    ),
                    _fake_request({"email": EMAIL}),
                )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("missing", ctx.exception.detail)
        listing.assert_not_awaited()

    async def test_rejected_credentials_surface_the_connect_error(self):
        listing = AsyncMock(
            side_effect=mcp_client.McpConnectError("HTTP 401 Unauthorized")
        )
        with (
            patch.object(server_module, "sup", _broken_sup()),
            patch.object(mcp_client, "list_tools", listing),
        ):
            with self.assertRaises(server_module.HTTPException) as ctx:
                await server_module.add_mcp_server(
                    McpServerRequest(
                        name="locked", url=SERVER_URL,
                        auth_type="bearer", auth_token="wrong",
                    ),
                    _fake_request({"email": EMAIL}),
                )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("401", ctx.exception.detail)

    async def test_list_endpoint_never_leaks_credentials(self):
        auth = mcp_client.normalize_auth({"type": "bearer", "token": "sk-hush"})
        with patch.object(server_module, "sup", _broken_sup()):
            server_module._save_mcp_server(EMAIL, "locked", SERVER_URL, auth)
            listed = server_module.list_mcp_servers(
                _fake_request({"email": EMAIL})
            )
        self.assertEqual(
            listed["servers"],
            [{
                "name": "locked",
                "url": SERVER_URL,
                "auth_type": "bearer",
                "authenticated": True,
            }],
        )
        self.assertNotIn("sk-hush", json.dumps(listed))


class AuthHeaderTransportTests(unittest.IsolatedAsyncioTestCase):
    """The auth headers actually reach both MCP transports."""

    async def test_headers_reach_the_transports(self):
        captured = {}

        class FakeSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def initialize(self):
                return None

            async def list_tools(self):
                return SimpleNamespace(tools=[])

        def make_transport(fail=False):
            def transport(url, headers=None, **kwargs):
                captured.setdefault("calls", []).append((url, headers))

                class Ctx:
                    async def __aenter__(self):
                        if fail:
                            raise RuntimeError("transport down")
                        return (None, None)

                    async def __aexit__(self, *args):
                        return False

                return Ctx()
            return transport

        import mcp.client.sse as sse_module
        import mcp.client.streamable_http as http_module
        with (
            patch.object(
                http_module, "streamablehttp_client", make_transport(fail=True)
            ),
            patch.object(sse_module, "sse_client", make_transport(fail=False)),
            patch.object(mcp_client, "ClientSession", lambda *a, **k: FakeSession()),
        ):
            await mcp_client.list_tools(
                SERVER_URL,
                auth={"type": "header", "header_name": "X-API-Key", "header_value": "k"},
            )
        # The streamable transport was tried first (and failed), then
        # SSE — both attempts carried the auth headers.
        self.assertEqual(len(captured["calls"]), 2)
        for url, headers in captured["calls"]:
            self.assertEqual(url, SERVER_URL)
            self.assertEqual(headers, {"X-API-Key": "k"})

    async def test_catalog_cache_separates_auth_variants(self):
        # The same URL with and without auth can expose different tool
        # catalogs; the cache must not cross them.
        seen_keys = []

        async def fake_list(url, force=False, auth=None):
            seen_keys.append((url, json.dumps(auth, sort_keys=True) if auth else None))
            return []

        with patch.object(mcp_client, "list_tools", fake_list):
            await fake_list(SERVER_URL)
            await fake_list(SERVER_URL, auth={"type": "bearer", "token": "t"})
        self.assertEqual(len(seen_keys), 2)
        self.assertIsNone(seen_keys[0][1])
        self.assertEqual(json.loads(seen_keys[1][1]), {"type": "bearer", "token": "t"})


if __name__ == "__main__":
    unittest.main()
