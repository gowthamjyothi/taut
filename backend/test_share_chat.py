"""Tests for response times and the public share view.

Coverage:
- chat_row_entries keeps the per-entry created_at the chat stream saves
  (the time each response was stored in the database).
- _chat_stream stamps every saved entry: old entries keep their stored
  time, fresh ones get now, and the complete event carries the reply's
  save time so the live page stamps the database value.
- create_share_chat upserts the share record; POST /api/share/{id}
  demands the owner's login and a chat or agent under their email.
- GET /api/share/{id} serves the conversation (username, messages with
  times and image panels) to ANYONE - no session is consulted; an agent
  share adds the read-only file list, and the share file / zip
  endpoints gate on the share record alone.
- The pages: share.html is the public read-only view (the shared
  markdown renderer, no composer), and the app carries the Share
  buttons, the response meta row, and the extracted markdown.js.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app import server as server_module

EMAIL = "user@example.test"
OTHER_EMAIL = "someone-else@example.test"
CHAT_ID = "chat-1"


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


class MemoryTable:
    """A tiny in-memory Supabase table: eq() really filters (so the
    ownership joins the share flow relies on actually run), update()
    rewrites the matched rows at execute(), upsert() refreshes by
    (chat_id, kind) - the share record's unique key."""

    def __init__(self, rows=None):
        self.rows = rows if rows is not None else []
        self.updates = []
        self.upserts = []
        self._filters = {}
        self._pending_update = None
        self._upsert_result = None

    def select(self, *_columns):
        self._filters = {}
        return self

    def eq(self, column, value):
        self._filters[column] = value
        return self

    def limit(self, _count):
        return self

    def _matched(self):
        return [
            row for row in self.rows
            if all(
                row.get(key) == value
                for key, value in self._filters.items()
            )
        ]

    def update(self, payload):
        self._pending_update = payload
        return self

    def upsert(self, payload, on_conflict=None):
        self.upserts.append(
            {"payload": dict(payload), "on_conflict": on_conflict}
        )
        key = (payload.get("chat_id"), payload.get("kind"))
        self.rows = [
            row for row in self.rows
            if (row.get("chat_id"), row.get("kind")) != key
        ]
        self.rows.append(dict(payload))
        self._upsert_result = [dict(payload)]
        return self

    def execute(self):
        try:
            if self._upsert_result is not None:
                data, self._upsert_result = self._upsert_result, None
                return SimpleNamespace(data=data)
            matched = self._matched()
            if self._pending_update is not None:
                for row in matched:
                    row.update(self._pending_update)
                self.updates.append(
                    {
                        "payload": self._pending_update,
                        "matched": len(matched),
                    }
                )
                self._pending_update = None
            return SimpleNamespace(data=matched)
        finally:
            self._filters = {}


class FakeSup:
    """Routes table() calls; any table the test does not stock comes
    back empty, so BYOK and Google lookups quietly find nothing."""

    def __init__(self, tables=None):
        self.tables = tables or {}

    def table(self, name):
        return self.tables.get(name) or MemoryTable()


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class _FakeLLM:
    model = "test-model"

    def __init__(self, streams):
        self.streams = list(streams)

    async def create_completion(self, **_kwargs):
        return self.streams.pop(0)


def _content_chunk(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(content=text, tool_calls=None),
        )],
    )


def _sse_events(body):
    events = []
    for line in body.split("\n\n"):
        line = line.strip()
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


# --- The response times ----------------------------------------------------


class ChatRowEntriesTests(unittest.TestCase):
    def test_created_at_is_kept_for_saved_messages(self):
        row = {"content": json.dumps([
            {"role": "user", "content": "hi",
             "created_at": "2026-01-01T10:00:00+00:00"},
            {"role": "assistant", "content": "hello",
             "created_at": "2026-01-01T10:00:05+00:00"},
            {"role": "assistant", "content": "old, untimed reply"},
        ])}
        entries = server_module.chat_row_entries(row)
        self.assertEqual(
            entries[0]["created_at"], "2026-01-01T10:00:00+00:00"
        )
        self.assertEqual(
            entries[1]["created_at"], "2026-01-01T10:00:05+00:00"
        )
        # An old reply saved before times existed renders without one.
        self.assertNotIn("created_at", entries[2])

    def test_bad_created_at_is_dropped_not_crashed(self):
        row = {"content": json.dumps([
            {"role": "user", "content": "hi", "created_at": 12345},
            {"role": "assistant", "content": "hello"},
        ])}
        entries = server_module.chat_row_entries(row)
        self.assertNotIn("created_at", entries[0])
        self.assertEqual(entries[1]["role"], "assistant")


class ResponseTimeTests(unittest.IsolatedAsyncioTestCase):
    async def _run_chat(self, chat_table, history):
        from app.server import ChatRequest

        chat_table.rows = [{
            "chat_id": CHAT_ID,
            "chat_name": "Chat",
            "role": "user",
            "content": json.dumps(history),
            "email": EMAIL,
        }]
        llm = _FakeLLM([_FakeStream([_content_chunk("fresh answer")])])
        request = _fake_request({"email": EMAIL, "provider": "github"})
        req = ChatRequest(
            chat_id=CHAT_ID, user_prompt="new prompt", effort="low"
        )
        sup = FakeSup({"taut_chats": chat_table})
        with (
            patch.object(server_module, "llm", llm),
            patch.object(server_module, "sup", sup),
        ):
            response = await server_module.get_response(req, request)
            body = "".join(
                [part async for part in response.body_iterator]
            )
        return _sse_events(body)

    def _saved_entries(self, chat_table):
        self.assertTrue(chat_table.updates)
        payload = chat_table.updates[0]["payload"]
        return json.loads(payload["content"])

    async def test_every_saved_entry_is_stamped(self):
        chat_table = MemoryTable()
        history = [
            {"role": "user", "content": "old prompt",
             "created_at": "2026-01-01T10:00:00+00:00"},
            {"role": "assistant", "content": "old answer",
             "created_at": "2026-01-01T10:00:05+00:00"},
            {"role": "assistant", "content": "untimed old reply"},
        ]
        events = await self._run_chat(chat_table, history)

        entries = self._saved_entries(chat_table)
        self.assertEqual(
            [entry["role"] for entry in entries],
            ["user", "assistant", "assistant", "user", "assistant"],
        )
        # The old messages keep exactly the times they were saved with.
        self.assertEqual(
            entries[0]["created_at"], "2026-01-01T10:00:00+00:00"
        )
        self.assertEqual(
            entries[1]["created_at"], "2026-01-01T10:00:05+00:00"
        )
        # The untimed old reply, the new prompt and the new response all
        # get a fresh stamp - a real ISO time, not an empty string.
        for index in (2, 3, 4):
            self.assertTrue(entries[index]["created_at"])
            self.assertIn("T", entries[index]["created_at"])

        # The complete event carries the reply's save time so the live
        # bubble is stamped with the database value.
        self.assertEqual(events[-1]["type"], "complete")
        self.assertEqual(
            events[-1].get("created_at"), entries[4]["created_at"]
        )

    async def test_image_panels_keep_their_place_between_messages(self):
        chat_table = MemoryTable()
        panel = {
            "topic": "KEVY",
            "queries": ["kevy hair care"],
            "provider": "web",
            "images": [{
                "url": "https://img.example/kevy.jpg",
                "alt": "KEVY", "source_url": "https://img.example",
                "source_name": "img",
            }],
            "sites": [],
        }
        history = [
            {"role": "user", "content": "old prompt"},
            {"role": "image", "content": "", "panel": panel},
            {"role": "assistant", "content": "old answer"},
        ]
        events = await self._run_chat(chat_table, history)

        entries = self._saved_entries(chat_table)
        self.assertEqual(
            [entry["role"] for entry in entries],
            ["user", "image", "assistant", "user", "assistant"],
        )
        self.assertEqual(entries[1]["panel"]["topic"], "KEVY")
        self.assertEqual(events[-1]["type"], "complete")


# --- The share record and its endpoints ------------------------------------


def _chat_row(history=None, email=EMAIL):
    return [{
        "chat_id": CHAT_ID,
        "chat_name": "My chat",
        "role": "user",
        "content": json.dumps(history or []),
        "email": email,
    }]


def _share_row(kind="chat"):
    return {
        "chat_id": CHAT_ID,
        "kind": kind,
        "email": EMAIL,
        "username": "Kartheek",
    }


class ShareChatTests(unittest.IsolatedAsyncioTestCase):
    def _sup(self, chat_rows=None, project_rows=None, share_rows=None):
        return FakeSup({
            "taut_chats": MemoryTable(chat_rows or []),
            "taut_projects": MemoryTable(project_rows or []),
            "taut_share_chats": MemoryTable(share_rows or []),
        })

    async def test_sharing_requires_a_login(self):
        with patch.object(server_module, "sup", self._sup()):
            with self.assertRaises(server_module.HTTPException) as raised:
                server_module.share_chat(CHAT_ID, _fake_request())
        self.assertEqual(raised.exception.status_code, 401)

    async def test_only_the_owner_can_share(self):
        sup = self._sup(chat_rows=_chat_row())
        request = _fake_request({"email": OTHER_EMAIL})
        with patch.object(server_module, "sup", sup):
            with self.assertRaises(server_module.HTTPException) as raised:
                server_module.share_chat(CHAT_ID, request)
        self.assertEqual(raised.exception.status_code, 404)
        self.assertEqual(sup.tables["taut_share_chats"].upserts, [])

    async def test_sharing_a_chat_creates_the_share_record(self):
        sup = self._sup(chat_rows=_chat_row())
        request = _fake_request(
            {"email": EMAIL, "user": "Kartheek", "provider": "google"}
        )
        with patch.object(server_module, "sup", sup):
            result = server_module.share_chat(CHAT_ID, request)

        self.assertEqual(result, {
            "share_url": "/share/chat-1", "kind": "chat",
        })
        self.assertEqual(len(sup.tables["taut_share_chats"].upserts), 1)
        payload = sup.tables["taut_share_chats"].upserts[0]["payload"]
        self.assertEqual(payload, {
            "chat_id": CHAT_ID,
            "kind": "chat",
            "email": EMAIL,
            "username": "Kartheek",
        })
        # Sharing again refreshes the same record: one row, stable link.
        with patch.object(server_module, "sup", sup):
            server_module.share_chat(CHAT_ID, request)
        rows = sup.tables["taut_share_chats"].rows
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["username"], "Kartheek")

    async def test_sharing_without_a_display_name_uses_the_email(self):
        sup = self._sup(
            project_rows=[{"id": CHAT_ID, "email": EMAIL, "title": "P"}]
        )
        request = _fake_request({"email": EMAIL, "provider": "github"})
        with patch.object(server_module, "sup", sup):
            result = server_module.share_chat(CHAT_ID, request)
        self.assertEqual(result["kind"], "agent")
        payload = sup.tables["taut_share_chats"].upserts[0]["payload"]
        self.assertEqual(payload["username"], EMAIL)
        self.assertEqual(payload["kind"], "agent")

    async def test_missing_share_table_says_what_to_do(self):
        class BrokenTable(MemoryTable):
            def upsert(self, payload, on_conflict=None):
                raise RuntimeError("table missing")

        sup = FakeSup({
            "taut_chats": MemoryTable(_chat_row()),
            "taut_projects": MemoryTable(),
            "taut_share_chats": BrokenTable(),
        })
        request = _fake_request({"email": EMAIL})
        with patch.object(server_module, "sup", sup):
            with self.assertRaises(server_module.HTTPException) as raised:
                server_module.share_chat(CHAT_ID, request)
        self.assertEqual(raised.exception.status_code, 502)
        self.assertIn("taut_share_chats", raised.exception.detail)


class SharedChatViewTests(unittest.IsolatedAsyncioTestCase):
    async def test_unshared_chat_is_a_404(self):
        with patch.object(server_module, "sup", FakeSup()):
            with self.assertRaises(server_module.HTTPException) as raised:
                await server_module.get_shared_chat(CHAT_ID)
        self.assertEqual(raised.exception.status_code, 404)

    async def test_anyone_reads_the_shared_conversation(self):
        history = [
            {"role": "user", "content": "build a site",
             "created_at": "2026-01-01T10:00:00+00:00"},
            {"role": "assistant", "content": "done",
             "created_at": "2026-01-01T10:00:05+00:00"},
        ]
        sup = FakeSup({
            "taut_chats": MemoryTable(_chat_row(history)),
            "taut_share_chats": MemoryTable([_share_row()]),
        })
        # NOTE: no request at all - the share record is the only gate.
        with patch.object(server_module, "sup", sup):
            result = await server_module.get_shared_chat(CHAT_ID)
        self.assertEqual(result["kind"], "chat")
        self.assertEqual(result["username"], "Kartheek")
        self.assertEqual(result["title"], "My chat")
        self.assertEqual(
            result["messages"][0]["created_at"],
            "2026-01-01T10:00:00+00:00",
        )
        self.assertEqual(result["messages"][1]["content"], "done")

    async def test_the_share_view_keeps_the_saved_image_panels(self):
        panel = {
            "topic": "KEVY", "queries": ["kevy"], "provider": "web",
            "images": [{
                "url": "https://img.example/kevy.jpg", "alt": "KEVY",
                "source_url": "https://img.example",
                "source_name": "img",
            }],
            "sites": [],
        }
        history = [
            {"role": "user", "content": "pics?"},
            {"role": "image", "content": "", "panel": panel},
            {"role": "assistant", "content": "here", "created_at": "t"},
        ]
        sup = FakeSup({
            "taut_chats": MemoryTable(_chat_row(history)),
            "taut_share_chats": MemoryTable([_share_row()]),
        })
        with patch.object(server_module, "sup", sup):
            result = await server_module.get_shared_chat(CHAT_ID)
        self.assertEqual(
            [message["role"] for message in result["messages"]],
            ["user", "image", "assistant"],
        )
        self.assertEqual(
            result["messages"][1]["panel"]["images"][0]["url"],
            "https://img.example/kevy.jpg",
        )

    async def test_an_agent_share_is_read_only_with_files(self):
        state = {
            "agent_name": "Builder",
            "messages": [
                {"role": "user", "content": "build it"},
                {"role": "assistant", "content": "done"},
                {"role": "tool", "content": "internal"},
            ],
            "files": ["index.html", "src/"],
        }
        sup = FakeSup({
            "taut_share_chats": MemoryTable([_share_row(kind="agent")]),
        })
        with (
            patch.object(server_module, "sup", sup),
            patch.object(
                server_module.agent_manager, "get_state",
                AsyncMock(return_value=state),
            ) as get_state,
        ):
            result = await server_module.get_shared_chat(CHAT_ID)
        # The agent's state is read as the OWNER (the share record's
        # email), never the visitor's.
        get_state.assert_awaited_once_with(CHAT_ID, EMAIL)
        self.assertEqual(result["kind"], "agent")
        self.assertEqual(result["title"], "Builder")
        self.assertEqual(result["files"], ["index.html", "src/"])
        self.assertEqual(
            [message["role"] for message in result["messages"]],
            ["user", "assistant"],
        )

    async def test_shared_agent_file_gates_on_the_share_record(self):
        with patch.object(server_module, "sup", FakeSup()):
            with self.assertRaises(server_module.HTTPException) as raised:
                await server_module.get_shared_agent_file(
                    CHAT_ID, "index.html"
                )
        self.assertEqual(raised.exception.status_code, 404)

        sup = FakeSup({
            "taut_share_chats": MemoryTable([_share_row(kind="agent")]),
        })
        with (
            patch.object(server_module, "sup", sup),
            patch.object(
                server_module.agent_manager, "read_saved_file",
                AsyncMock(return_value="<h1>hi</h1>"),
            ) as read_saved_file,
        ):
            response = await server_module.get_shared_agent_file(
                CHAT_ID, "index.html"
            )
        read_saved_file.assert_awaited_once_with(CHAT_ID, EMAIL, "index.html")
        self.assertEqual(response.body, b"<h1>hi</h1>")
        self.assertIn("text/html", response.media_type)

    async def test_shared_agent_zip_needs_the_share_record(self):
        with patch.object(server_module, "sup", FakeSup()):
            with self.assertRaises(server_module.HTTPException) as raised:
                await server_module.get_shared_agent_zip(CHAT_ID)
        self.assertEqual(raised.exception.status_code, 404)

        sup = FakeSup({
            "taut_share_chats": MemoryTable([_share_row(kind="agent")]),
        })
        with (
            patch.object(server_module, "sup", sup),
            patch.object(
                server_module.agent_manager, "download_workspace_zip",
                AsyncMock(return_value=(b"zip-bytes", "agent.zip")),
            ) as download_zip,
        ):
            response = await server_module.get_shared_agent_zip(CHAT_ID)
        download_zip.assert_awaited_once_with(CHAT_ID, EMAIL)
        self.assertEqual(response.body, b"zip-bytes")
        self.assertIn("agent.zip", response.headers["content-disposition"])

    async def test_the_share_page_needs_no_login(self):
        response = await server_module.share_page(CHAT_ID)
        self.assertTrue(str(response.path).endswith("share.html"))


# --- The pages ------------------------------------------------------------


class ShareFrontendTests(unittest.TestCase):
    def test_the_app_carries_the_meta_row_and_share_buttons(self):
        html = (server_module.FRONTEND_DIR / "index.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("function buildResponseMeta", html)
        self.assertIn('event.type === "complete"', html)
        self.assertIn('id="chat-share-btn"', html)
        self.assertIn('id="agent-share-btn"', html)
        self.assertIn("function shareCurrentChat", html)
        self.assertIn("function shareCurrentAgent", html)

    def test_the_markdown_renderer_is_shared_not_duplicated(self):
        app = (server_module.FRONTEND_DIR / "index.html").read_text(
            encoding="utf-8"
        )
        shared = (server_module.FRONTEND_DIR / "js" / "markdown.js").read_text(
            encoding="utf-8"
        )
        self.assertIn('src="/js/markdown.js', app)
        # The definitions moved out of the app page...
        self.assertNotIn("function renderMarkdown(source)", app)
        # ...into the shared file both pages load.
        self.assertIn("function renderMarkdown(source)", shared)
        self.assertIn("function escapeHtml", shared)

    def test_share_html_is_a_public_read_only_view(self):
        html = (server_module.FRONTEND_DIR / "share.html").read_text(
            encoding="utf-8"
        )
        self.assertIn('src="/js/markdown.js', html)
        self.assertIn("/api/share/", html)
        self.assertIn("Read-only", html)
        self.assertIn("Shared by", html)
        # Read-only means read-only: nothing to type into, nothing that
        # sends a message.
        self.assertNotIn("<textarea", html)
        self.assertNotIn("contenteditable", html)
        # Image panels and response times render there too.
        self.assertIn("buildImagePanel", html)
        self.assertIn("formatMessageTime", html)

    def test_the_styles_ship_the_new_pieces(self):
        css = (server_module.FRONTEND_DIR / "css" / "styles.css").read_text(
            encoding="utf-8"
        )
        self.assertIn(".response-meta", css)
        self.assertIn(".share-btn", css)
        self.assertIn(".share-card", css)


if __name__ == "__main__":
    unittest.main()
