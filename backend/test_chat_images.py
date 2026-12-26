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


if __name__ == "__main__":
    unittest.main()
