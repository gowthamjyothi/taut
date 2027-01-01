"""Tests for the plain chat's file tools and file delivery.

The chat model may call create_file / edit_file / patch_file; the files
live in a capped temporary in-memory store per chat (LRU across chats,
nothing persisted) and are delivered through
GET /api/chat/{chat_id}/files, .../file/{path}, and .../files.zip while
a `files` SSE event keeps the frontend's Files tab live.
"""

import asyncio
import base64
import io
import json
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agents import mcp_client
from app import server as server_module
from app.server import ChatRequest
from fastapi import HTTPException


EMAIL = "user@example.test"
CHAT_ID = "chat-files-1"


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {"email": EMAIL})


class FakeChatTable:
    def __init__(self, rows=None):
        self.rows = rows if rows is not None else [{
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


def _fake_sup(table):
    return SimpleNamespace(table=lambda _name: table)


def _content_chunk(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(content=text, tool_calls=None),
        )],
    )


def _tool_call_chunk(index, call_id, name, arguments):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(
                content=None,
                tool_calls=[SimpleNamespace(
                    index=index,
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
        return self.streams.pop(0)


def _sse_events(body):
    events = []
    for line in body.split("\n\n"):
        line = line.strip()
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


class ChatFileToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        server_module._CHAT_FILES.clear()

    async def test_create_edit_patch_flow(self):
        result = await server_module.run_chat_tool(CHAT_ID, "create_file", {
            "path": "index.html",
            "content": "<html>\n<title>Old</title>\n</html>\n",
        })
        self.assertEqual(
            result,
            {"path": "index.html", "bytes": 34, "created": True},
        )

        result = await server_module.run_chat_tool(CHAT_ID, "edit_file", {
            "path": "index.html",
            "old_string": "<title>Old</title>",
            "new_string": "<title>New</title>",
        })
        self.assertEqual(result, {"path": "index.html", "updated": True})

        result = await server_module.run_chat_tool(CHAT_ID, "patch_file", {
            "path": "index.html",
            "patch": (
                "--- a/index.html\n"
                "+++ b/index.html\n"
                "@@ -1,3 +1,4 @@\n"
                " <html>\n"
                "+<body>hello</body>\n"
                " <title>New</title>\n"
                " </html>\n"
            ),
        })
        self.assertEqual(
            result,
            {"path": "index.html", "updated": True, "hunks_applied": 1},
        )

        files = server_module._CHAT_FILES[CHAT_ID]
        self.assertEqual(
            files["index.html"],
            "<html>\n<body>hello</body>\n<title>New</title>\n</html>\n",
        )

    async def test_read_file_returns_uploaded_or_created_content(self):
        server_module._CHAT_FILES[CHAT_ID] = {
            "notes.txt": "line one\nline two\n",
            "big.txt": "x" * 9000,
        }
        result = await server_module.run_chat_tool(
            CHAT_ID, "read_file", {"path": "notes.txt"},
        )
        self.assertEqual(
            result,
            {"path": "notes.txt", "content": "line one\nline two\n"},
        )
        # Huge files come back truncated instead of flooding the prompt.
        big = await server_module.run_chat_tool(
            CHAT_ID, "read_file", {"path": "big.txt"},
        )
        self.assertEqual(len(big["content"]), 8000 + len("\n… (truncated; file 'big.txt' is longer)"))
        self.assertIn("truncated", big["content"])

    async def test_read_file_missing_path_errors(self):
        with self.assertRaises(ValueError) as ctx:
            await server_module.run_chat_tool(
                CHAT_ID, "read_file", {"path": "ghost.txt"},
            )
        self.assertIn("not in the chat workspace", str(ctx.exception))

    async def test_edit_file_requires_existing_unique_match(self):
        with self.assertRaises(ValueError):
            await server_module.run_chat_tool(CHAT_ID, "edit_file", {
                "path": "missing.txt",
                "old_string": "a",
                "new_string": "b",
            })

        await server_module.run_chat_tool(CHAT_ID, "create_file", {
            "path": "note.txt", "content": "x x",
        })
        with self.assertRaises(ValueError):  # no match
            await server_module.run_chat_tool(CHAT_ID, "edit_file", {
                "path": "note.txt",
                "old_string": "y",
                "new_string": "z",
            })
        with self.assertRaises(ValueError):  # ambiguous match
            await server_module.run_chat_tool(CHAT_ID, "edit_file", {
                "path": "note.txt",
                "old_string": "x",
                "new_string": "z",
            })

    async def test_patch_validation(self):
        await server_module.run_chat_tool(CHAT_ID, "create_file", {
            "path": "app.js", "content": "let a = 1;\n",
        })
        with self.assertRaises(ValueError):  # patch on a missing file
            await server_module.run_chat_tool(CHAT_ID, "patch_file", {
                "path": "missing.js", "patch": "@@ -1 +1 @@\n-a\n+b\n",
            })
        with self.assertRaises(ValueError):  # no hunks
            await server_module.run_chat_tool(CHAT_ID, "patch_file", {
                "path": "app.js", "patch": "not a diff",
            })
        with self.assertRaises(ValueError):  # hunk does not match
            await server_module.run_chat_tool(CHAT_ID, "patch_file", {
                "path": "app.js",
                "patch": "@@ -1 +1 @@\n-wrong\n+right\n",
            })

    async def test_patch_finds_hunks_with_wrong_line_numbers(self):
        await server_module.run_chat_tool(CHAT_ID, "create_file", {
            "path": "list.txt",
            "content": "one\ntwo\nthree\nfour\nfive\n",
        })
        # The hunk claims line 9 but really matches at line 3.
        result = await server_module.run_chat_tool(CHAT_ID, "patch_file", {
            "path": "list.txt",
            "patch": "@@ -9 +9 @@\n-three\n+THREE\n",
        })
        self.assertEqual(result["hunks_applied"], 1)
        self.assertEqual(
            server_module._CHAT_FILES[CHAT_ID]["list.txt"],
            "one\ntwo\nTHREE\nfour\nfive\n",
        )

    async def test_path_validation(self):
        for bad_path in ("", "  ", "..", "a/../../b"):
            with self.assertRaises(ValueError):
                await server_module.run_chat_tool(CHAT_ID, "create_file", {
                    "path": bad_path, "content": "x",
                })
        # Backslashes and noise normalize to clean relative paths (a
        # leading slash is harmless: the store is a flat namespace).
        result = await server_module.run_chat_tool(CHAT_ID, "create_file", {
            "path": ".\\assets\\style.css", "content": "body{}",
        })
        self.assertEqual(result["path"], "assets/style.css")
        self.assertIn("assets/style.css", server_module._CHAT_FILES[CHAT_ID])

    async def test_store_caps(self):
        with patch.object(server_module, "CHAT_FILE_MAX_PER_FILE", 10):
            with self.assertRaises(ValueError):
                await server_module.run_chat_tool(CHAT_ID, "create_file", {
                    "path": "big.txt", "content": "x" * 11,
                })
            await server_module.run_chat_tool(CHAT_ID, "create_file", {
                "path": "ok.txt", "content": "x" * 10,
            })

        # Over the per-chat total, the oldest files are evicted FIFO so
        # the newest file always fits.
        server_module._CHAT_FILES.clear()
        with patch.object(server_module, "CHAT_FILE_MAX_TOTAL", 15):
            await server_module.run_chat_tool(CHAT_ID, "create_file", {
                "path": "first.txt", "content": "x" * 10,
            })
            await server_module.run_chat_tool(CHAT_ID, "create_file", {
                "path": "second.txt", "content": "y" * 10,
            })
            self.assertEqual(
                list(server_module._CHAT_FILES[CHAT_ID]), ["second.txt"],
            )
            await server_module.run_chat_tool(CHAT_ID, "create_file", {
                "path": "small.txt", "content": "z" * 5,
            })
            self.assertEqual(
                list(server_module._CHAT_FILES[CHAT_ID]),
                ["second.txt", "small.txt"],
            )

    async def test_chat_store_is_lru_capped(self):
        with patch.object(server_module, "CHAT_FILE_STORE_MAX_CHATS", 2):
            for chat_id, marker in (("a", "1"), ("b", "2")):
                await server_module.run_chat_tool(chat_id, "create_file", {
                    "path": "f.txt", "content": marker,
                })
            # Touch chat "a" so "b" becomes the least recently used.
            server_module._chat_file_map("a")
            await server_module.run_chat_tool("c", "create_file", {
                "path": "f.txt", "content": "3",
            })
            self.assertEqual(set(server_module._CHAT_FILES), {"a", "c"})
            self.assertEqual(server_module._CHAT_FILES["a"]["f.txt"], "1")
            self.assertEqual(server_module._CHAT_FILES["c"]["f.txt"], "3")


class ChatFilesFlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        server_module._CHAT_FILES.clear()

    async def _run_chat(self, llm, table):
        req = ChatRequest(
            chat_id=CHAT_ID, user_prompt="Build a website", effort="low",
        )
        with (
            patch.object(server_module, "llm", llm),
            patch.object(server_module, "sup", _fake_sup(table)),
        ):
            response = await server_module.get_response(req, _fake_request())
            body = "".join(
                [part async for part in response.body_iterator]
            )
        return _sse_events(body)

    async def test_uploaded_files_are_named_in_the_system_prompt(self):
        # The composer's 📎 upload lands in the chat file workspace; the
        # next message's system prompt names the files so the model can
        # reach for read_file on them.
        server_module._CHAT_FILES[CHAT_ID] = {"notes.txt": "meeting at 9"}
        llm = FakeChatLLM([FakeStream([_content_chunk("Read your notes.")])])
        table = FakeChatTable()

        await self._run_chat(llm, table)

        system_prompt = llm.requests[0]["messages"][0]["content"]
        self.assertIn("notes.txt", system_prompt)
        self.assertIn("read_file", system_prompt)
        self.assertTrue(
            system_prompt.startswith(server_module.CHAT_SYSTEM_PROMPT)
        )

    async def test_builds_files_and_delivers_them_over_sse(self):
        llm = FakeChatLLM([
            FakeStream([
                _tool_call_chunk(
                    0, "call-1", "create_file",
                    '{"path": "index.html", "content": "<h1>Hi</h1>"}',
                ),
                _tool_call_chunk(
                    1, "call-2", "create_file",
                    '{"path": "css/style.css", "content": "body{margin:0}"}',
                ),
            ]),
            FakeStream([_content_chunk("Built a two file site.")]),
        ])
        table = FakeChatTable()

        events = await self._run_chat(llm, table)

        # Both rounds offered every chat tool.
        self.assertEqual(len(llm.requests), 2)
        self.assertEqual(llm.requests[0]["tools"], server_module.CHAT_TOOLS)
        for tool in ("create_file", "edit_file", "patch_file"):
            self.assertIn(tool, server_module.CHAT_SYSTEM_PROMPT)
        # Status, the activity pair (running + completed with the card
        # payload), the past-tense status, and the fresh file list arrive
        # per tool, while the run is still streaming.
        self.assertEqual(
            [event["type"] for event in events],
            [
                "status", "tool_activity", "tool_activity", "status", "files",
                "status", "tool_activity", "tool_activity", "status", "files",
                "delta", "complete",
            ],
        )
        self.assertEqual(events[0]["text"], "Creating file...")
        self.assertEqual(events[3]["text"], "Created the file.")
        self.assertTrue(events[3]["done"])
        self.assertEqual(events[1]["name"], "create_file")
        self.assertEqual(events[1]["args"], {"path": "index.html"})
        self.assertEqual(events[2]["status"], "completed")
        self.assertEqual(events[2]["result"]["path"], "index.html")
        self.assertEqual(events[2]["result"]["bytes"], len("<h1>Hi</h1>"))
        self.assertEqual(
            [file["path"] for file in events[4]["files"]],
            ["index.html"],
        )
        self.assertEqual(
            [file["path"] for file in events[9]["files"]],
            ["index.html", "css/style.css"],
        )
        # The second tool's live and finished statuses.
        self.assertEqual(events[5]["text"], "Creating file...")
        self.assertEqual(events[8]["text"], "Created the file.")
        self.assertTrue(events[8]["done"])
        # The model's round two saw both tool results in order.
        tool_messages = [
            message
            for message in llm.requests[1]["messages"]
            if message["role"] == "tool"
        ]
        self.assertEqual(
            [json.loads(message["content"])["path"] for message in tool_messages],
            ["index.html", "css/style.css"],
        )
        # Tool traffic stays out of the persisted history; the saved tool
        # runs (for the reload cards) are whitelisted summaries only.
        saved = json.loads(table.updates[0]["content"])
        self.assertEqual(
            [message["role"] for message in saved],
            ["user", "tool", "tool", "assistant"],
        )
        self.assertEqual(
            [message["args"]["path"] for message in saved[1:3]],
            ["index.html", "css/style.css"],
        )
        # The file bodies never ride the saved tool runs — only the
        # whitelisted summaries.
        self.assertNotIn("<h1>", json.dumps(saved))
        self.assertNotIn("margin:0", json.dumps(saved))
        self.assertEqual(saved[-1]["content"], "Built a two file site.")

    async def test_failed_file_tool_sends_error_but_no_files_event(self):
        llm = FakeChatLLM([
            FakeStream([
                _tool_call_chunk(
                    0, "call-1", "edit_file",
                    '{"path": "ghost.txt", "old_string": "a", "new_string": "b"}',
                ),
            ]),
            FakeStream([_content_chunk("There was nothing to edit.")]),
        ])
        table = FakeChatTable()

        events = await self._run_chat(llm, table)

        self.assertEqual(
            [event["type"] for event in events],
            ["status", "tool_activity", "tool_activity", "delta", "complete"],
        )
        # The failed edit still emits its pair, with status error and no
        # file list afterwards.
        self.assertEqual(events[2]["status"], "error")
        self.assertNotIn("result", events[2])
        tool_message = next(
            message
            for message in llm.requests[1]["messages"]
            if message["role"] == "tool"
        )
        self.assertIn("error", json.loads(tool_message["content"]))
        self.assertEqual(server_module.chat_file_list(CHAT_ID), [])


class FakeUpload:
    """The UploadFile shape upload_chat_files needs: a filename plus an
    async read() of the raw bytes."""

    def __init__(self, filename, payload):
        self.filename = filename
        self._payload = payload

    async def read(self):
        return self._payload


class ChatUploadEndpointTests(unittest.TestCase):
    def setUp(self):
        server_module._CHAT_FILES.clear()

    def test_uploads_store_text_files_for_the_model_to_read(self):
        table = FakeChatTable()
        with patch.object(server_module, "sup", _fake_sup(table)):
            result = asyncio.run(server_module.upload_chat_files(
                CHAT_ID, _fake_request(),
                files=[
                    FakeUpload("notes.txt", b"hello world"),
                    FakeUpload("data/tab.tsv", b"a\tb"),
                ],
            ))
        self.assertEqual(
            result["uploaded"],
            [
                {"path": "notes.txt", "bytes": 11},
                {"path": "data/tab.tsv", "bytes": 3},
            ],
        )
        self.assertEqual(
            server_module._CHAT_FILES[CHAT_ID],
            {"notes.txt": "hello world", "data/tab.tsv": "a\tb"},
        )
        self.assertEqual(
            [file["path"] for file in result["files"]],
            ["notes.txt", "data/tab.tsv"],
        )
        self.assertIn("preview_token", result)

    def test_upload_requires_authentication(self):
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(server_module.upload_chat_files(
                CHAT_ID, _fake_request({}), files=[FakeUpload("a.txt", b"x")],
            ))
        self.assertEqual(ctx.exception.status_code, 401)

    def test_upload_unknown_chat_404s(self):
        table = FakeChatTable(rows=[])
        with (
            patch.object(server_module, "sup", _fake_sup(table)),
            self.assertRaises(HTTPException) as ctx,
        ):
            asyncio.run(server_module.upload_chat_files(
                CHAT_ID, _fake_request(), files=[FakeUpload("a.txt", b"x")],
            ))
        self.assertEqual(ctx.exception.status_code, 404)

    def test_upload_rejects_binary_files(self):
        table = FakeChatTable()
        with (
            patch.object(server_module, "sup", _fake_sup(table)),
            self.assertRaises(HTTPException) as ctx,
        ):
            asyncio.run(server_module.upload_chat_files(
                CHAT_ID, _fake_request(),
                files=[FakeUpload("image.png", b"\x89PNG\r\n\x1a\n")],
            ))
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("text file", str(ctx.exception.detail))
        # The binary file never reached the workspace.
        self.assertEqual(server_module._CHAT_FILES.get(CHAT_ID), None)

    def test_upload_rejects_oversized_files(self):
        table = FakeChatTable()
        with (
            patch.object(server_module, "sup", _fake_sup(table)),
            self.assertRaises(HTTPException) as ctx,
        ):
            asyncio.run(server_module.upload_chat_files(
                CHAT_ID, _fake_request(),
                files=[FakeUpload("big.txt", b"x" * (server_module.CHAT_FILE_MAX_PER_FILE + 1))],
            ))
        self.assertEqual(ctx.exception.status_code, 413)


class ChatFilesEndpointTests(unittest.TestCase):
    def setUp(self):
        server_module._CHAT_FILES.clear()

    def _seed(self):
        server_module._CHAT_FILES[CHAT_ID] = {
            "index.html": "<h1>Hi</h1>",
            "css/style.css": "body{margin:0}",
        }

    def test_lists_files_for_owned_chat(self):
        self._seed()
        table = FakeChatTable()
        with patch.object(server_module, "sup", _fake_sup(table)):
            result = server_module.list_chat_files(CHAT_ID, _fake_request())
        self.assertEqual(
            result["files"],
            [
                {"path": "index.html", "bytes": 11},
                {"path": "css/style.css", "bytes": 14},
            ],
        )

    def test_requires_authentication(self):
        with self.assertRaises(HTTPException) as ctx:
            server_module.list_chat_files(CHAT_ID, _fake_request({}))
        self.assertEqual(ctx.exception.status_code, 401)

    def test_unknown_chat_404s(self):
        table = FakeChatTable(rows=[])
        with (
            patch.object(server_module, "sup", _fake_sup(table)),
            self.assertRaises(HTTPException) as ctx,
        ):
            server_module.list_chat_files(CHAT_ID, _fake_request())
        self.assertEqual(ctx.exception.status_code, 404)

    def test_downloads_one_file_as_attachment(self):
        self._seed()
        table = FakeChatTable()
        with patch.object(server_module, "sup", _fake_sup(table)):
            response = server_module.download_chat_file(
                CHAT_ID, "css/style.css", _fake_request(),
            )
        self.assertEqual(response.body.decode(), "body{margin:0}")
        self.assertEqual(response.media_type, "text/css")
        self.assertEqual(
            response.headers["content-disposition"],
            'attachment; filename="style.css"',
        )

    def test_missing_file_404s(self):
        table = FakeChatTable()
        with (
            patch.object(server_module, "sup", _fake_sup(table)),
            self.assertRaises(HTTPException) as ctx,
        ):
            server_module.download_chat_file(
                CHAT_ID, "nope.txt", _fake_request(),
            )
        self.assertEqual(ctx.exception.status_code, 404)

    def test_delivers_zip_of_all_files(self):
        self._seed()
        table = FakeChatTable()
        with patch.object(server_module, "sup", _fake_sup(table)):
            response = server_module.download_chat_files_zip(
                CHAT_ID, _fake_request(),
            )
        self.assertEqual(response.media_type, "application/zip")
        self.assertIn(
            "attachment", response.headers["content-disposition"],
        )
        with zipfile.ZipFile(io.BytesIO(response.body)) as archive:
            self.assertEqual(
                sorted(archive.namelist()),
                ["css/style.css", "index.html"],
            )
            self.assertEqual(
                archive.read("index.html").decode(), "<h1>Hi</h1>",
            )

    def test_empty_chat_zip_404s(self):
        table = FakeChatTable()
        with (
            patch.object(server_module, "sup", _fake_sup(table)),
            self.assertRaises(HTTPException) as ctx,
        ):
            server_module.download_chat_files_zip(CHAT_ID, _fake_request())
        self.assertEqual(ctx.exception.status_code, 404)


PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0bpicture-bytes"


def _png_data_url(payload: bytes = PNG_BYTES) -> str:
    return "data:image/png;base64," + base64.b64encode(payload).decode()


class ChatGeneratedImageStoreTests(unittest.IsolatedAsyncioTestCase):
    """Pictures a tool generated are saved as real image files in the
    chat's workspace: they appear in the file list, download like any
    built file, and render from their local URL."""

    CHAT = "chat-img-1"

    def setUp(self):
        server_module._CHAT_FILES.pop(self.CHAT, None)
        server_module._CHAT_IMAGE_FILES.pop(self.CHAT, None)

    async def test_data_url_image_is_saved_and_served(self):
        renderable, saved = await server_module.persist_chat_tool_images(
            self.CHAT, [_png_data_url()]
        )
        self.assertEqual(len(saved), 1)
        self.assertTrue(saved[0].startswith("images/generated-"))
        self.assertTrue(saved[0].endswith(".png"))
        self.assertEqual(
            renderable,
            [f"/api/chat/{self.CHAT}/file/{saved[0]}"],
        )
        # The Files tab lists the picture next to the built files.
        self.assertEqual(
            server_module.chat_file_list(self.CHAT),
            [{"path": saved[0], "bytes": len(PNG_BYTES)}],
        )
        # The download endpoint serves the real bytes inline (so the
        # chat's <img> cards and the Files tab previews render it).
        table = FakeChatTable()
        with patch.object(server_module, "sup", _fake_sup(table)):
            response = server_module.download_chat_file(
                self.CHAT, saved[0], _fake_request(),
            )
        self.assertEqual(response.body, PNG_BYTES)
        self.assertEqual(response.media_type, "image/png")
        self.assertEqual(
            response.headers["content-disposition"],
            f'inline; filename="{saved[0].rsplit("/", 1)[-1]}"',
        )
        # The zip ships the picture too.
        with patch.object(server_module, "sup", _fake_sup(table)):
            zipped = server_module.download_chat_files_zip(
                self.CHAT, _fake_request(),
            )
        with zipfile.ZipFile(io.BytesIO(zipped.body)) as archive:
            self.assertEqual(archive.namelist(), [saved[0]])
            self.assertEqual(archive.read(saved[0]), PNG_BYTES)

    async def test_remote_picture_downloads_and_saves(self):
        jpeg = b"\xff\xd8\xff\xe0jpeg-here"
        with patch.object(
            server_module, "_download_image", AsyncMock(return_value=(jpeg, "image/jpeg"))
        ):
            renderable, saved = await server_module.persist_chat_tool_images(
                self.CHAT, ["https://cdn.example.test/pic?size=large"]
            )
        self.assertEqual(len(saved), 1)
        self.assertTrue(saved[0].endswith(".jpg"))
        self.assertEqual(
            renderable, [f"/api/chat/{self.CHAT}/file/{saved[0]}"]
        )
        self.assertIn(
            {"path": saved[0], "bytes": len(jpeg)},
            server_module.chat_file_list(self.CHAT),
        )

    async def test_unreachable_remote_picture_keeps_its_url(self):
        with patch.object(
            server_module, "_download_image", AsyncMock(return_value=None)
        ):
            renderable, saved = await server_module.persist_chat_tool_images(
                self.CHAT, ["https://cdn.example.test/gone.png"]
            )
        # Nothing was saved, but the chat can still render the picture
        # by its remote URL.
        self.assertEqual(saved, [])
        self.assertEqual(renderable, ["https://cdn.example.test/gone.png"])
        self.assertEqual(server_module.chat_file_list(self.CHAT), [])

    async def test_oversized_picture_is_not_saved(self):
        huge = b"x" * (server_module.CHAT_IMAGE_MAX_PER_IMAGE + 1)
        source = _png_data_url(huge)
        renderable, saved = await server_module.persist_chat_tool_images(
            self.CHAT, [source]
        )
        self.assertEqual(saved, [])
        self.assertEqual(renderable, [source])
        self.assertEqual(server_module.chat_file_list(self.CHAT), [])

    async def test_same_picture_saves_once(self):
        # The path is a hash of the bytes, so the same picture saved
        # again lands on the same file instead of stacking copies.
        first_renderable, first_saved = (
            await server_module.persist_chat_tool_images(
                self.CHAT, [_png_data_url()]
            )
        )
        again_renderable, again_saved = (
            await server_module.persist_chat_tool_images(
                self.CHAT, [_png_data_url()]
            )
        )
        self.assertEqual(first_saved, again_saved)
        self.assertEqual(first_renderable, again_renderable)
        self.assertEqual(
            [entry["path"] for entry in server_module.chat_file_list(self.CHAT)],
            first_saved,
        )


class ChatGeneratedImageFlowTests(unittest.IsolatedAsyncioTestCase):
    """An MCP image tool's pictures ride the events as local file URLs,
    land in the Files tab, and the model is told what was saved."""

    CHAT = "chat-img-2"
    SERVER_URL = "https://mcp.example.test/server"

    def setUp(self):
        server_module._CHAT_FILES.pop(self.CHAT, None)
        server_module._CHAT_IMAGE_FILES.pop(self.CHAT, None)
        # The chat flow reads its MCP servers from the memory lane; the
        # previous state is saved so nothing leaks into other tests.
        self._saved_memory = dict(server_module._MCP_MEMORY)
        self._saved_table_flag = server_module._MCP_TABLE_UNAVAILABLE
        server_module._MCP_TABLE_UNAVAILABLE = True
        server_module._MCP_MEMORY.clear()
        server_module._MCP_MEMORY[EMAIL] = [
            {"name": "imggen", "url": self.SERVER_URL}
        ]

    def tearDown(self):
        server_module._MCP_MEMORY.clear()
        server_module._MCP_MEMORY.update(self._saved_memory)
        server_module._MCP_TABLE_UNAVAILABLE = self._saved_table_flag

    async def test_image_tool_saves_and_streams_local_urls(self):
        llm = FakeChatLLM([
            FakeStream([_tool_call_chunk(
                0, "call-1", "mcp__imggen__create",
                '{"prompt": "a red panda"}',
            )]),
            FakeStream([_content_chunk("Here is your red panda.")]),
        ])
        table = FakeChatTable()
        catalog = [{
            "name": "create",
            "description": "Generate a picture.",
            "inputSchema": {"type": "object"},
        }]
        call_tool = AsyncMock(return_value={
            "text": "",
            "structured": None,
            "images": [{"data": base64.b64encode(PNG_BYTES).decode(), "mimeType": "image/png"}],
            "is_error": False,
        })
        req = ChatRequest(
            chat_id=self.CHAT, user_prompt="draw a red panda", effort="low",
        )
        request = _fake_request({"email": EMAIL, "provider": "github"})
        with (
            patch.object(server_module, "llm", llm),
            patch.object(server_module, "sup", _fake_sup(table)),
            patch.object(mcp_client, "list_tools", AsyncMock(return_value=catalog)),
            patch.object(mcp_client, "call_tool", call_tool),
        ):
            response = await server_module.get_response(req, request)
            body = "".join([part async for part in response.body_iterator])
        events = _sse_events(body)

        # The finished activity carries the LOCAL file URL (not the
        # megabyte data URL), and the Files tab list follows.
        finished = next(
            event for event in events
            if event["type"] == "tool_activity"
            and event.get("status") == "completed"
        )
        self.assertEqual(len(finished["images"]), 1)
        local_url = finished["images"][0]
        self.assertTrue(local_url.startswith(
            f"/api/chat/{self.CHAT}/file/images/generated-"
        ))
        files_events = [event for event in events if event["type"] == "files"]
        self.assertEqual(len(files_events), 1)
        self.assertEqual(
            [entry["path"] for entry in files_events[0]["files"]],
            [local_url.split("/file/", 1)[1]],
        )
        # The saved history (the reload cards) carries the same URL.
        saved = json.loads(table.updates[0]["content"])
        saved_tool = next(
            entry for entry in saved if entry.get("role") == "tool"
        )
        self.assertEqual(saved_tool["images"], [local_url])
        # And the reload path (/api/get_chat) keeps the images on the
        # tool entry, so the gallery renders again after a refresh.
        reload_entries = server_module.chat_row_entries({"content": saved})
        reload_tool = next(
            entry for entry in reload_entries if entry.get("role") == "tool"
        )
        self.assertEqual(reload_tool["images"], [local_url])
        # The model's round two saw a note with the saved file, never
        # the base64 payload.
        tool_message = next(
            message
            for message in llm.requests[1]["messages"]
            if message["role"] == "tool"
        )
        parsed = json.loads(tool_message["content"])
        self.assertNotIn("images", parsed)
        note = parsed["images_generated"]
        self.assertIn("shown to the user", note)
        self.assertIn("images/generated-", note)
        self.assertIn("Files tab", note)
        self.assertNotIn(base64.b64encode(PNG_BYTES).decode(), tool_message["content"])
        # And the file itself is in the chat's workspace.
        self.assertEqual(
            [entry["path"] for entry in server_module.chat_file_list(self.CHAT)],
            [local_url.split("/file/", 1)[1]],
        )


if __name__ == "__main__":
    unittest.main()
