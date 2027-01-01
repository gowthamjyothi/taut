"""Tests for the mobile app's voice configuration endpoint, the MCP
generated-image pipeline, and the mobile page's Home + voice wiring —
the additions that must not disturb the rest of the app."""

import json
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.tool_display import (
    extract_tool_images,
    images_from_mcp_content,
    result_for_model,
)


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


class _ImageContent:
    """An MCP image content item as the SDK surfaces it."""

    def __init__(self, data, mime="image/png"):
        self.type = "image"
        self.data = data
        self.mimeType = mime


class _TextContent:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class ExtractToolImagesTests(unittest.TestCase):
    def test_base64_content_items_become_data_urls(self):
        result = {
            "images": images_from_mcp_content(
                [_TextContent("done"), _ImageContent("aGVsbG8=")]
            ),
            "text": "done",
        }
        self.assertEqual(
            extract_tool_images(result),
            ["data:image/png;base64,aGVsbG8="],
        )

    def test_structured_image_urls_are_collected(self):
        self.assertEqual(
            extract_tool_images(
                {"structured": {"image_url": "https://cdn.example.com/cat.png"}}
            ),
            ["https://cdn.example.com/cat.png"],
        )

    def test_a_list_of_image_objects(self):
        self.assertEqual(
            extract_tool_images({
                "structured": {
                    "images": [
                        {"url": "https://x.com/1.png"},
                        {"url": "https://x.com/2.png"},
                    ]
                }
            }),
            ["https://x.com/1.png", "https://x.com/2.png"],
        )

    def test_errors_and_non_images_yield_nothing(self):
        self.assertEqual(extract_tool_images({"error": "boom"}), [])
        self.assertEqual(extract_tool_images({"text": "plain"}), [])
        self.assertEqual(
            extract_tool_images({"structured": {"image_url": "javascript:alert(1)"}}),
            [],
        )

    def test_count_and_size_are_capped(self):
        many = {"structured": {"images": [{"url": f"https://x.com/{i}.png"} for i in range(9)]}}
        self.assertEqual(len(extract_tool_images(many)), 4)
        huge = {"images": [{"data": "a" * 4_000_000}]}
        self.assertEqual(extract_tool_images(huge), [])

    def test_openai_style_b64_json(self):
        # The images-API shape: {"data": [{"b64_json": "..."}]}
        self.assertEqual(
            extract_tool_images(
                {"structured": {"data": [{"b64_json": "QUJD", "revised_prompt": "a cat"}]}}
            ),
            ["data:image/png;base64,QUJD"],
        )

    def test_image_urls_without_an_image_key(self):
        # {"data": [{"url": ".../cat.png"}]} — no image-ish parent key,
        # but the URL path is a picture file.
        self.assertEqual(
            extract_tool_images(
                {"structured": {"data": [{"url": "https://x.com/cat.png"}]}}
            ),
            ["https://x.com/cat.png"],
        )

    def test_markdown_and_bare_image_links_in_text(self):
        self.assertEqual(
            extract_tool_images({"text": "Here: ![cat](https://x.com/cat.jpg) and https://cdn.x.io/a.webp too"}),
            ["https://x.com/cat.jpg", "https://cdn.x.io/a.webp"],
        )

    def test_nested_data_url(self):
        self.assertEqual(
            extract_tool_images(
                {"structured": {"result": {"output": {"image_url": "https://x.com/1.png"}}}}
            ),
            ["https://x.com/1.png"],
        )

    def test_web_search_results_are_not_images(self):
        # The sources card's URLs are articles, not pictures.
        self.assertEqual(
            extract_tool_images({
                "structured": {
                    "query": "cats",
                    "results": [{"url": "https://news.x/article", "title": "t"}],
                }
            }),
            [],
        )

    def test_duplicates_are_removed(self):
        self.assertEqual(
            extract_tool_images({
                "structured": {
                    "image": "https://x.com/1.png",
                    "images": [{"url": "https://x.com/1.png"}],
                }
            }),
            ["https://x.com/1.png"],
        )


class ModelViewTests(unittest.TestCase):
    """The LLM's copy of a tool result carries no image payloads."""

    def test_images_are_replaced_with_a_note(self):
        result = {
            "text": "done",
            "structured": {"ok": True},
            "images": [{"data": "QUJD", "mimeType": "image/png"}],
        }
        images = extract_tool_images(result)
        model_view = result_for_model(result, images)
        self.assertNotIn("images", model_view)
        self.assertNotIn("QUJD", json.dumps(model_view))
        self.assertIn("shown to the user", model_view["images_generated"])
        # The original result keeps its payload for the event stream.
        self.assertEqual(result["images"][0]["data"], "QUJD")

    def test_huge_embedded_base64_is_collapsed(self):
        result = {"text": "ok", "structured": {"data": [{"b64_json": "A" * 20000}]}}
        model_view = result_for_model(result, extract_tool_images(result))
        dumped = json.dumps(model_view)
        self.assertLess(len(dumped), 2000)
        self.assertIn("base64 image data omitted", dumped)

    def test_results_without_images_pass_through(self):
        result = {"text": "42", "structured": {"result": 42}}
        self.assertEqual(result_for_model(result, []), result)


class VoiceConfigRouteTests(unittest.TestCase):
    def test_signed_out_sessions_are_refused(self):
        from fastapi import HTTPException
        from app import server as server_module

        with self.assertRaises(HTTPException) as caught:
            server_module.voice_config(_fake_request())
        self.assertEqual(caught.exception.status_code, 401)

    def test_reports_deepgram_availability(self):
        from app import server as server_module

        old = os.environ.pop("DEEPGRAM_API_KEY", None)
        try:
            response = server_module.voice_config(
                _fake_request({"email": "tester@example.com"})
            )
            self.assertEqual(response, {"voice_agent": False})
            os.environ["DEEPGRAM_API_KEY"] = "a-key"
            response = server_module.voice_config(
                _fake_request({"email": "tester@example.com"})
            )
            self.assertEqual(response, {"voice_agent": True})
        finally:
            if old is not None:
                os.environ["DEEPGRAM_API_KEY"] = old
            else:
                os.environ.pop("DEEPGRAM_API_KEY", None)


class MobilePageTests(unittest.TestCase):
    """The mobile app's Home tab, Deepgram voice session, and image
    galleries are wired into mobile.html."""

    @classmethod
    def setUpClass(cls):
        from app import server as server_module

        cls.html = (server_module.FRONTEND_DIR / "mobile.html").read_text(
            encoding="utf-8"
        )

    def test_the_home_view_carries_the_website_home(self):
        self.assertIn('id="view-home"', self.html)
        # the hero, the four capability cards, the actions
        self.assertIn("One place to chat with live web info", self.html)
        self.assertIn("Live Info", self.html)
        self.assertIn("Create Applications", self.html)
        self.assertIn("Google Apps", self.html)
        self.assertIn('id="homeNewChat"', self.html)
        self.assertIn('id="homeNewAgent"', self.html)
        # example prompts that start real chats and agents
        self.assertIn('class="ex-pills" data-kind="chat"', self.html)
        self.assertIn('class="ex-pills" data-kind="agent"', self.html)
        self.assertIn("portfolio website", self.html)
        # and the Home tab in the bar
        self.assertIn('data-tab="home"', self.html)

    def test_the_deepgram_voice_session_is_wired(self):
        # the WebSocket endpoint, not a browser-side API key
        self.assertIn("/ws/voice-agent?sample_rate=", self.html)
        self.assertNotIn("sarvam", self.html.lower())
        self.assertIn("InjectAgentSpeak", self.html)
        self.assertIn("UserStartedSpeaking", self.html)
        self.assertIn("ConversationText", self.html)
        # the wake word still gates hands-free commands
        self.assertIn("extractWakeCommand", self.html)

    def test_the_mic_strategy_is_layered(self):
        """The mic used to look dead: the capture node never reached
        the AudioContext destination, so Chrome never pulled it. The
        new strategy must keep the zero-gain pull, the constraint
        fallbacks, the watchdog/meter, and auto-recovery wired."""
        # the pull link that makes the worklet actually run
        self.assertIn("createGain", self.html)
        self.assertIn("this.zeroGain.gain.value = 0", self.html)
        self.assertIn("this.zeroGain.connect(this.inputCtx.destination)", self.html)
        # both capturers stay wired (worklet + old WebView fallback)
        self.assertIn("AudioWorkletNode", self.html)
        self.assertIn("createScriptProcessor", self.html)
        # layered mic opening: full constraints, then plain audio
        self.assertIn("openMic", self.html)
        self.assertIn("{ audio: true }", self.html)
        # per-failure messages instead of one generic line
        self.assertIn("micErrorText", self.html)
        self.assertIn("NotAllowedError", self.html)
        # the watchdog + the live level meter + auto-recovery
        self.assertIn("checkMic", self.html)
        self.assertIn("getByteTimeDomainData", self.html)
        self.assertIn("devicechange", self.html)
        self.assertIn("recoverMic", self.html)
        # contexts are born inside the tap (iOS gesture rule)
        self.assertIn("inputCtx.resume()", self.html)

    def test_generated_images_render_inline_and_in_files(self):
        self.assertIn("t-images", self.html)
        self.assertIn("appendImagesSection", self.html)
        self.assertIn("S.chatImages", self.html)
        self.assertIn("S.agentImages", self.html)


if __name__ == "__main__":
    unittest.main()
