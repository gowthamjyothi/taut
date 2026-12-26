"""Tests for the chat tab's topic-image side worker.

POST /api/chat/images is a SEPARATE endpoint with its own small LLM
request: given the user's prompt it decides (TOPIC_IMAGE_SYSTEM_PROMPT)
whether pictures would help the topic and which image searches to run,
then collects real web images plus their reference pages through
search_topic_images (Tavily when a key is configured, Wikipedia's
public API otherwise). The main /chat stream never waits on it, and the
frontend renders the results under the user's message.

These tests cover the plan parser (bare/fenced/prose-wrapped JSON, the
two-query and eight-word caps, dedup, unusable replies), the route's
auth and validation, the happy path (queries merged, images deduped,
provider joined, caps), the fail-soft paths (a failed search, an LLM
failure, the model saying no pictures), and the two image providers.
"""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from app import server as server_module
from app.server import TopicImagesRequest
from taut_mcp.server.tools import web as web_tools


EMAIL = "user@example.test"


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


class FakeLaneClient:
    """A one-shot stand-in for the LLM lane's client: returns canned
    message content (or raises when content is an Exception)."""

    model = "test-model"

    def __init__(self, content):
        self._content = content
        self.requests = []

    async def create_completion(self, **kwargs):
        self.requests.append(kwargs)
        if isinstance(self._content, Exception):
            raise self._content
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=self._content)),
        ])


class ParseTopicImagePlanTests(unittest.TestCase):
    def test_bare_json_plan(self):
        plan = server_module._parse_topic_image_plan(
            '{"needs_images": true, "topic": "FastAPI", '
            '"queries": ["fastapi diagram", "fastapi logo"]}'
        )
        self.assertEqual(plan, {
            "needs_images": True,
            "topic": "FastAPI",
            "queries": ["fastapi diagram", "fastapi logo"],
        })

    def test_fenced_and_prose_wrapped_json(self):
        plan = server_module._parse_topic_image_plan(
            'Sure!\n```json\n{"needs_images": true, "topic": "Pizza", '
            '"queries": ["pizza margherita photo"]}\n```\nHope that helps.'
        )
        self.assertTrue(plan["needs_images"])
        self.assertEqual(plan["topic"], "Pizza")
        self.assertEqual(plan["queries"], ["pizza margherita photo"])

    def test_caps_two_queries_eight_words_and_dedupes(self):
        plan = server_module._parse_topic_image_plan(
            '{"needs_images": true, "topic": "t", "queries": ['
            '"one two three four five six seven eight nine ten", '
            '"One Two Three Four Five Six Seven Eight NINE", '
            '"pizza photo", "another query", "extra query"]}'
        )
        self.assertEqual(plan["queries"], [
            "one two three four five six seven eight",
            "pizza photo",
        ])

    def test_needs_images_without_usable_queries_is_false(self):
        plan = server_module._parse_topic_image_plan(
            '{"needs_images": true, "topic": "t", "queries": []}'
        )
        self.assertIsNotNone(plan)
        self.assertFalse(plan["needs_images"])
        self.assertEqual(plan["queries"], [])

    def test_garbage_and_non_objects_return_none(self):
        for raw in ("", "no braces at all", "[]", '"a string"', "{broken"):
            self.assertIsNone(server_module._parse_topic_image_plan(raw))


class TopicImagesRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_requires_auth(self):
        req = TopicImagesRequest(prompt="explain fastapi")
        with self.assertRaises(HTTPException) as raised:
            await server_module.chat_topic_images(req, _fake_request())
        self.assertEqual(raised.exception.status_code, 401)

    async def test_requires_prompt(self):
        req = TopicImagesRequest(prompt="   ")
        with self.assertRaises(HTTPException) as raised:
            await server_module.chat_topic_images(
                req, _fake_request({"email": EMAIL})
            )
        self.assertEqual(raised.exception.status_code, 400)

    async def test_happy_path_merges_queries_dedupes_and_caps(self):
        client = FakeLaneClient(
            '{"needs_images": true, "topic": "FastAPI", "queries": '
            '["fastapi diagram", "fastapi logo"]}'
        )
        async def fake_search(query):
            return {
                "provider": "wikipedia",
                "images": [
                    {
                        "url": f"https://upload.wikimedia.org/{query}.png",
                        "alt": query,
                        "source_url": "https://en.wikipedia.org/wiki/FastAPI",
                        "source_name": "Wikipedia · FastAPI",
                    },
                    # A duplicate image URL: must appear only once.
                    {
                        "url": f"https://upload.wikimedia.org/{query}.png",
                        "alt": "duplicate",
                        "source_url": "https://en.wikipedia.org/wiki/FastAPI",
                        "source_name": "Wikipedia · FastAPI",
                    },
                ],
                "sites": [
                    {"title": f"Site {query}", "url": f"https://{query}.example"},
                ],
            }

        req = TopicImagesRequest(prompt="explain fastapi", response="It is a framework.")
        with (
            patch.object(
                server_module, "_user_llm_lane", return_value=(client, None)
            ),
            patch(
                "taut_mcp.server.tools.web.search_topic_images",
                new=AsyncMock(side_effect=fake_search),
            ) as search,
        ):
            result = await server_module.chat_topic_images(
                req, _fake_request({"email": EMAIL})
            )

        self.assertEqual(result["topic"], "FastAPI")
        self.assertEqual(
            result["queries"], ["fastapi diagram", "fastapi logo"]
        )
        self.assertEqual(result["provider"], "wikipedia")
        self.assertEqual(
            [image["url"] for image in result["images"]],
            [
                "https://upload.wikimedia.org/fastapi diagram.png",
                "https://upload.wikimedia.org/fastapi logo.png",
            ],
        )
        self.assertEqual(len(result["sites"]), 2)
        search.assert_any_await("fastapi diagram")
        search.assert_any_await("fastapi logo")
        # The planning request carried the system prompt and both texts.
        messages = client.requests[0]["messages"]
        self.assertEqual(
            messages[0]["content"], server_module.TOPIC_IMAGE_SYSTEM_PROMPT
        )
        self.assertIn("explain fastapi", messages[1]["content"])
        self.assertIn("It is a framework.", messages[1]["content"])

    async def test_no_pictures_plan_skips_the_search(self):
        client = FakeLaneClient(
            '{"needs_images": false, "topic": "", "queries": []}'
        )
        req = TopicImagesRequest(prompt="fix my python function")
        with (
            patch.object(
                server_module, "_user_llm_lane", return_value=(client, None)
            ),
            patch(
                "taut_mcp.server.tools.web.search_topic_images",
                new=AsyncMock(),
            ) as search,
        ):
            result = await server_module.chat_topic_images(
                req, _fake_request({"email": EMAIL})
            )

        search.assert_not_awaited()
        self.assertEqual(
            result,
            {"topic": "", "queries": [], "provider": "",
             "images": [], "sites": []},
        )

    async def test_llm_failure_is_a_502(self):
        client = FakeLaneClient(RuntimeError("lane down"))
        req = TopicImagesRequest(prompt="explain fastapi")
        with (
            patch.object(
                server_module, "_user_llm_lane", return_value=(client, None)
            ),
            self.assertRaises(HTTPException) as raised,
        ):
            await server_module.chat_topic_images(
                req, _fake_request({"email": EMAIL})
            )
        self.assertEqual(raised.exception.status_code, 502)

    async def test_failed_searches_do_not_sink_the_panel(self):
        client = FakeLaneClient(
            '{"needs_images": true, "topic": "News", "queries": ["news photo"]}'
        )
        req = TopicImagesRequest(prompt="what are the latest news")
        with (
            patch.object(
                server_module, "_user_llm_lane", return_value=(client, None)
            ),
            patch(
                "taut_mcp.server.tools.web.search_topic_images",
                new=AsyncMock(side_effect=RuntimeError("network down")),
            ),
        ):
            result = await server_module.chat_topic_images(
                req, _fake_request({"email": EMAIL})
            )

        self.assertEqual(result["queries"], ["news photo"])
        self.assertEqual(result["images"], [])
        self.assertEqual(result["sites"], [])
        self.assertEqual(result["provider"], "")


class FakeHttpxResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class FakeHttpxClient:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, json=None, **kwargs):
        return self._response

    async def get(self, url, params=None, **kwargs):
        return self._response


class TopicImageProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_image_entry_blocks_unsafe_urls(self):
        self.assertIsNone(web_tools._image_entry(
            "http://localhost/x.png", "alt", "https://en.wikipedia.org", "s"
        ))
        self.assertIsNone(web_tools._image_entry(
            "javascript:alert(1)", "alt", "https://en.wikipedia.org", "s"
        ))
        self.assertIsNone(web_tools._image_entry(
            "https://img.example.com/a.png", "alt", "http://127.0.0.1/", "s"
        ))
        entry = web_tools._image_entry(
            " https://img.example.com/a.png ", "  alt  ",
            " https://en.wikipedia.org/wiki/A ", " s ",
        )
        self.assertEqual(entry, {
            "url": "https://img.example.com/a.png",
            "alt": "alt",
            "source_url": "https://en.wikipedia.org/wiki/A",
            "source_name": "s",
        })

    async def test_tavily_provider_parses_images_and_sites(self):
        payload = {
            "images": [
                {"url": "https://img.example.com/a.png", "description": "A diagram"},
                "https://img.example.com/b.jpg",
                {"url": "javascript:alert(1)", "description": "unsafe"},
                {"url": "https://img.example.com/c.png"},
            ],
            "results": [
                {"title": "FastAPI docs", "url": "https://fastapi.tiangolo.com"},
                {"title": "Private", "url": "http://192.168.0.5/"},
                "not-a-dict",
            ],
        }
        with patch.object(
            web_tools.httpx, "AsyncClient",
            lambda **kwargs: FakeHttpxClient(FakeHttpxResponse(payload)),
        ):
            images, sites = await web_tools._topic_images_tavily(
                "fastapi diagram", 3, "key"
            )
        self.assertEqual(len(images), 3)
        self.assertEqual(images[0]["alt"], "A diagram")
        self.assertEqual(images[0]["source_name"], "img.example.com")
        self.assertEqual(images[1]["alt"], "fastapi diagram")
        self.assertEqual(images[2]["url"], "https://img.example.com/c.png")
        self.assertEqual(sites, [
            {"title": "FastAPI docs", "url": "https://fastapi.tiangolo.com"},
        ])

    async def test_wikipedia_provider_parses_pages(self):
        payload = {
            "query": {
                "pages": {
                    "123": {
                        "title": "FastAPI",
                        "thumbnail": {
                            "source": "https://upload.wikimedia.org/a.png"
                        },
                        "extract": "FastAPI is a web framework.",
                    },
                    "456": {
                        "title": "Pizza",
                        "extract": "Pizza is a dish.",
                        # No thumbnail: a site reference, but no image.
                    },
                }
            }
        }
        with patch.object(
            web_tools.httpx, "AsyncClient",
            lambda **kwargs: FakeHttpxClient(FakeHttpxResponse(payload)),
        ):
            images, sites = await web_tools._topic_images_wikipedia(
                "fastapi", 3
            )
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0]["url"], "https://upload.wikimedia.org/a.png")
        self.assertEqual(images[0]["alt"], "FastAPI is a web framework.")
        self.assertEqual(
            images[0]["source_url"], "https://en.wikipedia.org/wiki/FastAPI"
        )
        self.assertEqual(
            images[0]["source_name"], "Wikipedia · FastAPI"
        )
        self.assertEqual(
            sites,
            [
                {"title": "FastAPI", "url": "https://en.wikipedia.org/wiki/FastAPI"},
                {"title": "Pizza", "url": "https://en.wikipedia.org/wiki/Pizza"},
            ],
        )

    async def test_tavily_wins_when_a_key_is_configured(self):
        with (
            patch.dict(os.environ, {"TAVILY_API_KEY": "key"}),
            patch.object(
                web_tools, "_topic_images_tavily",
                new=AsyncMock(return_value=(["img"], ["site"])),
            ) as tavily,
            patch.object(
                web_tools, "_topic_images_wikipedia", new=AsyncMock()
            ) as wiki,
        ):
            result = await web_tools.search_topic_images("query")
        self.assertEqual(result, {"provider": "tavily", "images": ["img"], "sites": ["site"]})
        tavily.assert_awaited_once_with("query", 3, "key")
        wiki.assert_not_awaited()

    async def test_tavily_failure_falls_back_to_wikipedia(self):
        with (
            patch.dict(os.environ, {"TAVILY_API_KEY": "key"}),
            patch.object(
                web_tools, "_topic_images_tavily",
                new=AsyncMock(side_effect=RuntimeError("tavily down")),
            ),
            patch.object(
                web_tools, "_topic_images_wikipedia",
                new=AsyncMock(return_value=(["img"], ["site"])),
            ) as wiki,
        ):
            result = await web_tools.search_topic_images("query")
        self.assertEqual(result["provider"], "wikipedia")
        wiki.assert_awaited_once_with("query", 3)

    async def test_empty_tavily_results_fall_back_to_wikipedia(self):
        with (
            patch.dict(os.environ, {"TAVILY_API_KEY": "key"}),
            patch.object(
                web_tools, "_topic_images_tavily",
                new=AsyncMock(return_value=([], [])),
            ),
            patch.object(
                web_tools, "_topic_images_wikipedia",
                new=AsyncMock(return_value=(["img"], ["site"])),
            ) as wiki,
        ):
            result = await web_tools.search_topic_images("query")
        self.assertEqual(result["provider"], "wikipedia")
        wiki.assert_awaited_once()

    async def test_without_a_key_wikipedia_answers(self):
        with (
            patch.dict(os.environ, {"TAVILY_API_KEY": ""}),
            patch.object(
                web_tools, "_topic_images_tavily", new=AsyncMock()
            ) as tavily,
            patch.object(
                web_tools, "_topic_images_wikipedia",
                new=AsyncMock(return_value=(["img"], ["site"])),
            ),
        ):
            result = await web_tools.search_topic_images("query")
        self.assertEqual(result["provider"], "wikipedia")
        tavily.assert_not_awaited()

    async def test_empty_query_raises(self):
        with self.assertRaises(ValueError):
            await web_tools.search_topic_images("  ")


# --- Panel persistence: validation, merge, saving, reload --------------------
#
# The panel used to exist only in the live page: the side worker
# rendered it once and a reload lost it. Now the client saves the panel
# beside its message (POST /api/chat/images/save), the reply stream's
# rewrite of the chat row splices saved panels back in, and the history
# endpoint returns them so the reload renders them again.


def _image(url, alt="a picture"):
    return {
        "url": url,
        "alt": alt,
        "source_url": "https://source.example/page",
        "source_name": "Source",
    }


def _panel(images=None, sites=None, topic="Topic", queries=None,
           provider="test"):
    return {
        "topic": topic,
        "queries": queries if queries is not None else ["topic photo"],
        "provider": provider,
        "images": images if images is not None else [_image("https://img.example/a.png")],
        "sites": sites if sites is not None else [],
    }


class TopicPanelCleanTests(unittest.TestCase):
    def test_passes_a_valid_panel_through(self):
        panel = _panel(
            images=[_image("https://img.example/a.png", alt=" A ")],
            sites=[{"title": "Site", "url": "https://site.example"}],
        )
        cleaned = server_module._clean_topic_panel(panel)
        self.assertEqual(cleaned["topic"], "Topic")
        self.assertEqual(cleaned["queries"], ["topic photo"])
        self.assertEqual(cleaned["provider"], "test")
        self.assertEqual(cleaned["images"][0]["alt"], "A")
        self.assertEqual(cleaned["sites"], [
            {"title": "Site", "url": "https://site.example"}
        ])

    def test_rejects_non_dicts_and_pictureless_panels(self):
        self.assertIsNone(server_module._clean_topic_panel(None))
        self.assertIsNone(server_module._clean_topic_panel("junk"))
        self.assertIsNone(server_module._clean_topic_panel({"images": []}))
        self.assertIsNone(server_module._clean_topic_panel(
            {"images": [{"alt": "no url"}]}
        ))
        self.assertIsNone(server_module._clean_topic_panel(
            {"images": ["not-a-dict"]}
        ))

    def test_caps_images_sites_and_queries(self):
        images = [_image(f"https://img.example/{i}.png") for i in range(12)]
        sites = [
            {"title": f"S{i}", "url": f"https://s{i}.example"}
            for i in range(8)
        ]
        cleaned = server_module._clean_topic_panel(
            _panel(images=images, sites=sites, queries=["q1", "q2", "q3"])
        )
        self.assertEqual(len(cleaned["images"]), server_module.MAX_TOPIC_IMAGES)
        self.assertEqual(len(cleaned["sites"]), server_module.MAX_TOPIC_SITES)
        self.assertEqual(
            len(cleaned["queries"]), server_module.MAX_TOPIC_IMAGE_QUERIES
        )

    def test_drops_entries_without_urls_and_caps_long_text(self):
        cleaned = server_module._clean_topic_panel({
            "topic": "T" * 500,
            "images": [
                _image("https://img.example/ok.png", alt="x" * 500),
                {"url": "", "alt": "empty"},
                "junk",
            ],
            "sites": [{"title": "no url"}, {"url": "https://ok.example"}],
            "queries": ["", "  "],
        })
        self.assertEqual(len(cleaned["images"]), 1)
        self.assertLessEqual(len(cleaned["topic"]), 120)
        self.assertLessEqual(len(cleaned["images"][0]["alt"]), 300)
        self.assertEqual(
            cleaned["sites"], [{"title": "", "url": "https://ok.example"}]
        )
        self.assertEqual(cleaned["queries"], [])


class TopicPanelMergeTests(unittest.TestCase):
    def test_first_panel_is_used_as_is(self):
        panel = _panel()
        merged = server_module._merge_topic_panels(None, panel)
        self.assertEqual(merged, server_module._clean_topic_panel(panel))

    def test_new_images_are_inserted_after_the_saved_ones(self):
        old = _panel(images=[_image("https://img.example/a.png")])
        new = _panel(
            images=[
                _image("https://img.example/a.png"),  # already saved
                _image("https://img.example/new.png"),
            ],
            sites=[
                {"title": "Ref", "url": "https://ref.example"},
            ],
            topic="Fresh topic",
        )
        merged = server_module._merge_topic_panels(
            server_module._clean_topic_panel(old), new
        )
        self.assertEqual(
            [image["url"] for image in merged["images"]],
            ["https://img.example/a.png", "https://img.example/new.png"],
        )
        self.assertEqual(merged["topic"], "Fresh topic")
        self.assertEqual(
            merged["sites"], [{"title": "Ref", "url": "https://ref.example"}]
        )

    def test_keeps_old_metadata_when_the_new_panel_is_bare(self):
        old = server_module._clean_topic_panel(
            _panel(topic="Old", provider="old-engine",
                   queries=["old query"])
        )
        new = _panel(topic="", provider="", queries=[])
        merged = server_module._merge_topic_panels(old, new)
        self.assertEqual(merged["topic"], "Old")
        self.assertEqual(merged["provider"], "old-engine")
        self.assertEqual(merged["queries"], ["old query"])


class ChatRowEntriesTests(unittest.TestCase):
    def test_returns_messages_and_image_entries(self):
        content = json.dumps([
            {"role": "user", "content": "explain fastapi"},
            {"role": "image", "content": "", "panel": _panel()},
            {"role": "assistant", "content": "It is a framework."},
        ])
        entries = server_module.chat_row_entries({"content": content})
        self.assertEqual(
            [entry["role"] for entry in entries],
            ["user", "image", "assistant"],
        )
        self.assertEqual(entries[1]["panel"]["topic"], "Topic")
        self.assertEqual(entries[1]["panel"]["images"][0]["url"],
                         "https://img.example/a.png")

    def test_drops_broken_image_entries(self):
        content = json.dumps([
            {"role": "user", "content": "hi"},
            {"role": "image", "panel": {"images": []}},  # worthless panel
            {"role": "image", "panel": "junk"},
            {"role": "assistant", "content": "hello"},
        ])
        entries = server_module.chat_row_entries({"content": content})
        self.assertEqual(
            [entry["role"] for entry in entries], ["user", "assistant"]
        )

    def test_the_llm_message_view_excludes_the_panels(self):
        content = json.dumps([
            {"role": "user", "content": "explain fastapi"},
            {"role": "image", "content": "", "panel": _panel()},
            {"role": "assistant", "content": "It is a framework."},
        ])
        messages = server_module.chat_messages_from_row({"content": content})
        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "explain fastapi"},
                {"role": "assistant", "content": "It is a framework."},
            ],
        )

    def test_legacy_rows_still_parse(self):
        self.assertEqual(
            server_module.chat_row_entries({"content": ""}), []
        )
        # A plain pre-JSON row: the whole string is one message.
        self.assertEqual(
            server_module.chat_row_entries({"content": "hello", "role": "user"}),
            [{"role": "user", "content": "hello"}],
        )
        self.assertEqual(
            server_module.chat_messages_from_row(
                {"content": "not json [", "role": "user"}
            ),
            [{"role": "user", "content": "not json ["}],
        )


class FakeChatRows:
    """A tiny in-memory taut_chats with real eq() filtering and update()
    semantics — enough to exercise the panel save + the reply stream's
    row rewrite."""

    def __init__(self, rows=None):
        self.rows = [dict(row) for row in (rows or [])]
        self._filters: dict = {}
        self._columns: tuple = ()
        self._limit = None
        self._pending_update = None

    def _matched(self):
        return [
            row for row in self.rows
            if all(
                row.get(key) == value for key, value in self._filters.items()
            )
        ]

    def select(self, *columns):
        cols = []
        for column in columns:
            cols.extend(
                part.strip() for part in column.split(",") if part.strip()
            )
        self._columns = tuple(cols)
        return self

    def update(self, payload):
        self._pending_update = payload
        return self

    def eq(self, column, value):
        self._filters[column] = value
        return self

    def limit(self, count):
        self._limit = count
        return self

    def execute(self):
        try:
            if self._pending_update is not None:
                matched = self._matched()
                for row in matched:
                    row.update(self._pending_update)
                return SimpleNamespace(data=matched)
            matched = self._matched()
            if self._limit is not None:
                matched = matched[: self._limit]
            return SimpleNamespace(data=[
                {key: row.get(key) for key in self._columns}
                for row in matched
            ])
        finally:
            self._filters = {}
            self._limit = None
            self._columns = ()
            self._pending_update = None


class SaveTopicImagesTests(unittest.IsolatedAsyncioTestCase):
    def _chat_row(self, entries):
        return [{
            "chat_id": "chat-1",
            "chat_name": "Chat",
            "role": "user",
            "email": EMAIL,
            "content": json.dumps(entries),
        }]

    async def _save(self, table, prompt, panel, session=None):
        from app.server import TopicImageSaveRequest

        request = _fake_request(
            session if session is not None else {"email": EMAIL}
        )
        req = TopicImageSaveRequest(
            chat_id="chat-1", prompt=prompt, panel=panel
        )
        return await server_module.save_chat_topic_images(req, request)

    async def test_requires_auth(self):
        from app.server import TopicImageSaveRequest

        req = TopicImageSaveRequest(
            chat_id="chat-1", prompt="hi", panel=_panel()
        )
        with self.assertRaises(HTTPException) as raised:
            await server_module.save_chat_topic_images(req, _fake_request())
        self.assertEqual(raised.exception.status_code, 401)

    async def test_requires_chat_id_prompt_and_a_usable_panel(self):
        for chat_id, prompt, panel in (
            ("", "hi", _panel()),
            ("chat-1", "   ", _panel()),
            ("chat-1", "hi", {"images": []}),
            ("chat-1", "hi", {"images": [{"alt": "no url"}]}),
        ):
            from app.server import TopicImageSaveRequest

            req = TopicImageSaveRequest(
                chat_id=chat_id, prompt=prompt, panel=panel
            )
            with (
                patch.object(server_module, "sup", SimpleNamespace(
                    table=lambda _name: FakeChatRows()
                )),
                self.assertRaises(HTTPException) as raised,
            ):
                await server_module.save_chat_topic_images(
                    req, _fake_request({"email": EMAIL})
                )
            self.assertEqual(raised.exception.status_code, 400)

    async def test_unknown_chat_is_a_404(self):
        table = FakeChatRows(rows=[])
        with (
            patch.object(server_module, "sup", SimpleNamespace(
                table=lambda _name: table
            )),
            self.assertRaises(HTTPException) as raised,
        ):
            await self._save(table, "hi", _panel())
        self.assertEqual(raised.exception.status_code, 404)

    async def test_prompt_not_in_the_history_is_a_404(self):
        table = FakeChatRows(rows=self._chat_row([
            {"role": "user", "content": "something else"},
        ]))
        with (
            patch.object(server_module, "sup", SimpleNamespace(
                table=lambda _name: table
            )),
            self.assertRaises(HTTPException) as raised,
        ):
            await self._save(table, "hi", _panel())
        self.assertEqual(raised.exception.status_code, 404)

    async def test_saves_the_panel_right_after_its_message(self):
        entries = [
            {"role": "user", "content": "explain fastapi"},
            {"role": "assistant", "content": "It is a framework."},
        ]
        table = FakeChatRows(rows=self._chat_row(entries))
        with patch.object(server_module, "sup", SimpleNamespace(
            table=lambda _name: table
        )):
            result = await self._save(table, "explain fastapi", _panel())

        self.assertTrue(result["saved"])
        saved = json.loads(table.rows[0]["content"])
        self.assertEqual(
            [entry["role"] for entry in saved],
            ["user", "image", "assistant"],
        )
        self.assertEqual(
            saved[1]["panel"]["images"][0]["url"],
            "https://img.example/a.png",
        )

    async def test_attaches_to_the_last_matching_message(self):
        entries = [
            {"role": "user", "content": "same question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "same question"},
            {"role": "assistant", "content": "second answer"},
        ]
        table = FakeChatRows(rows=self._chat_row(entries))
        with patch.object(server_module, "sup", SimpleNamespace(
            table=lambda _name: table
        )):
            await self._save(table, "same question", _panel())

        saved = json.loads(table.rows[0]["content"])
        # The panel sits after the LAST identical question, not the first.
        self.assertEqual(
            [(entry["role"], entry.get("content")) for entry in saved],
            [
                ("user", "same question"),
                ("assistant", "first answer"),
                ("user", "same question"),
                ("image", ""),
                ("assistant", "second answer"),
            ],
        )

    async def test_merges_new_pictures_into_the_saved_panel(self):
        entries = [
            {"role": "user", "content": "explain fastapi"},
            {"role": "image", "content": "", "panel": _panel(
                images=[_image("https://img.example/a.png")],
                topic="Old topic",
            )},
            {"role": "assistant", "content": "It is a framework."},
        ]
        table = FakeChatRows(rows=self._chat_row(entries))
        new = _panel(
            images=[
                _image("https://img.example/a.png"),
                _image("https://img.example/b.png"),
            ],
            topic="Fresh topic",
        )
        with patch.object(server_module, "sup", SimpleNamespace(
            table=lambda _name: table
        )):
            result = await self._save(table, "explain fastapi", new)

        self.assertEqual(
            [image["url"] for image in result["panel"]["images"]],
            ["https://img.example/a.png", "https://img.example/b.png"],
        )
        saved = json.loads(table.rows[0]["content"])
        self.assertEqual(saved[1]["panel"]["topic"], "Fresh topic")
        self.assertEqual(len(saved), 3)  # merged in place, not appended


class FakeStreamLLM:
    model = "test-model"

    def __init__(self, streams):
        self.streams = list(streams)

    async def create_completion(self, **_kwargs):
        return self.streams.pop(0)


class _StreamChunks:
    def __init__(self, text):
        self._chunks = [
            SimpleNamespace(
                choices=[SimpleNamespace(
                    delta=SimpleNamespace(content=text, tool_calls=None),
                )],
            )
        ]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class ChatPanelPersistenceTests(unittest.IsolatedAsyncioTestCase):
    """The reply stream's rewrite of the chat row must keep the saved
    panels (and leave the Browser-tab lane's row alone)."""

    def _seed(self):
        history = [
            {"role": "user", "content": "explain fastapi"},
            {"role": "image", "content": "", "panel": _panel(
                images=[_image("https://img.example/saved.png")]
            )},
            {"role": "assistant", "content": "It is a framework."},
        ]
        return FakeChatRows(rows=[
            {
                "chat_id": "chat-1",
                "chat_name": "Chat",
                "role": "user",
                "email": EMAIL,
                "content": json.dumps(history),
            },
            {
                "chat_id": "chat-1",
                "chat_name": "Chat",
                "role": "browser",  # the Browser tab's own lane
                "email": EMAIL,
                "content": json.dumps([{"role": "user",
                                        "content": "browser hi"}]),
            },
        ])

    async def test_reply_keeps_saved_panels_and_the_browser_lane(self):
        from app.server import ChatRequest

        table = self._seed()
        llm = FakeStreamLLM([_StreamChunks("A fresh answer.")])
        request = _fake_request({"email": EMAIL, "provider": "google"})
        req = ChatRequest(
            chat_id="chat-1", user_prompt="more please", effort="low"
        )
        with (
            patch.object(
                server_module, "_user_llm_lane",
                return_value=(llm, None),
            ),
            patch.object(server_module, "sup", SimpleNamespace(
                table=lambda _name: table
            )),
        ):
            response = await server_module.get_response(req, request)
            body = "".join(
                [part async for part in response.body_iterator]
            )

        self.assertIn("complete", body)
        saved = json.loads(table.rows[0]["content"])
        self.assertEqual(
            [(entry["role"], entry.get("content"))
             for entry in saved],
            [
                ("user", "explain fastapi"),
                ("image", ""),
                ("assistant", "It is a framework."),
                ("user", "more please"),
                ("assistant", "A fresh answer."),
            ],
        )
        self.assertEqual(
            saved[1]["panel"]["images"][0]["url"],
            "https://img.example/saved.png",
        )
        # The Browser lane keeps its own history.
        browser = json.loads(table.rows[1]["content"])
        self.assertEqual(
            browser, [{"role": "user", "content": "browser hi"}]
        )

    async def test_history_endpoint_returns_the_image_entries(self):
        table = self._seed()
        with patch.object(server_module, "sup", SimpleNamespace(
            table=lambda _name: table
        )):
            result = server_module.get_chat("chat-1", _fake_request(
                {"email": EMAIL}
            ))
        roles = [entry["role"] for entry in result["messages"]]
        self.assertEqual(roles, ["user", "image", "assistant"])
        panel = result["messages"][1]["panel"]
        self.assertEqual(
            panel["images"][0]["url"], "https://img.example/saved.png"
        )


if __name__ == "__main__":
    unittest.main()
