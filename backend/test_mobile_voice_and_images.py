"""Tests for the mobile app's voice configuration endpoint, the MCP
generated-image pipeline, and the mobile page's Home + voice wiring —
the additions that must not disturb the rest of the app."""

import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.tool_display import extract_tool_images, images_from_mcp_content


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

    def test_generated_images_render_inline_and_in_files(self):
        self.assertIn("t-images", self.html)
        self.assertIn("appendImagesSection", self.html)
        self.assertIn("S.chatImages", self.html)
        self.assertIn("S.agentImages", self.html)


if __name__ == "__main__":
    unittest.main()
