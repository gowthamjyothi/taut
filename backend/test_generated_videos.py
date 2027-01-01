"""Tests for the generated-video pipeline: extraction from tool
results, the model's payload-free view, persistence into the chat's
video workspace, and the Files listing — the video twin of the
generated-image tests, which must not disturb the rest of the app."""

import asyncio
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.tool_display import (
    extract_tool_videos,
    result_for_model,
    videos_from_mcp_content,
)


class _VideoContent:
    """An MCP video content item as a future SDK might surface it."""

    def __init__(self, data, mime="video/mp4"):
        self.type = "video"
        self.data = data
        self.mimeType = mime


class _TextContent:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class ExtractToolVideosTests(unittest.TestCase):
    def test_base64_content_items_become_data_urls(self):
        result = {
            "videos": videos_from_mcp_content(
                [_TextContent("done"), _VideoContent("aGVsbG8=")]
            ),
            "text": "done",
        }
        self.assertEqual(
            extract_tool_videos(result),
            ["data:video/mp4;base64,aGVsbG8="],
        )

    def test_structured_video_urls_are_collected(self):
        self.assertEqual(
            extract_tool_videos(
                {"structured": {"video_url": "https://cdn.example.com/clip.mp4"}}
            ),
            ["https://cdn.example.com/clip.mp4"],
        )

    def test_a_list_of_video_objects(self):
        self.assertEqual(
            extract_tool_videos({
                "structured": {
                    "videos": [
                        {"url": "https://x.com/1.mp4"},
                        {"url": "https://x.com/2.webm"},
                    ]
                }
            }),
            ["https://x.com/1.mp4", "https://x.com/2.webm"],
        )

    def test_errors_and_plain_text_yield_nothing(self):
        self.assertEqual(extract_tool_videos({"error": "boom"}), [])
        self.assertEqual(extract_tool_videos({"text": "plain"}), [])
        self.assertEqual(
            extract_tool_videos(
                {"structured": {"video_url": "javascript:alert(1)"}}
            ),
            [],
        )

    def test_count_is_capped_at_two(self):
        many = {
            "structured": {
                "videos": [
                    {"url": f"https://x.com/{i}.mp4"} for i in range(9)
                ]
            }
        }
        self.assertEqual(len(extract_tool_videos(many)), 2)

    def test_base64_size_is_capped(self):
        huge = {"videos": [{"data": "a" * 91_000_000}]}
        self.assertEqual(extract_tool_videos(huge), [])

    def test_bare_and_markdown_links_in_text(self):
        # Markdown links scan before bare URLs, so they come first.
        self.assertEqual(
            extract_tool_videos({
                "text": "Done: https://cdn.x.io/render/out.mp4 and "
                "[watch](https://x.io/clip.webm) too",
            }),
            ["https://x.io/clip.webm", "https://cdn.x.io/render/out.mp4"],
        )

    def test_nested_video_url(self):
        self.assertEqual(
            extract_tool_videos(
                {"structured": {"result": {"output": {
                    "video": "https://x.com/1.mp4"
                }}}}
            ),
            ["https://x.com/1.mp4"],
        )

    def test_web_search_results_and_pictures_are_not_videos(self):
        # The sources card's URLs are articles, and .png links are
        # pictures — neither is a generated clip.
        self.assertEqual(
            extract_tool_videos({
                "structured": {
                    "query": "cats",
                    "results": [{"url": "https://news.x/article"}],
                }
            }),
            [],
        )
        self.assertEqual(
            extract_tool_videos(
                {"structured": {"image_url": "https://x.com/cat.png"}}
            ),
            [],
        )

    def test_duplicates_are_removed(self):
        self.assertEqual(
            extract_tool_videos({
                "structured": {
                    "video": "https://x.com/1.mp4",
                    "videos": [{"url": "https://x.com/1.mp4"}],
                }
            }),
            ["https://x.com/1.mp4"],
        )


class ModelViewTests(unittest.TestCase):
    """The LLM's copy of a tool result carries no video payloads."""

    def test_videos_are_replaced_with_a_note(self):
        result = {
            "text": "done",
            "structured": {"ok": True},
            "videos": [{"data": "QUJD", "mimeType": "video/mp4"}],
        }
        videos = extract_tool_videos(result)
        model_view = result_for_model(
            result, [], (), videos, ["videos/generated-abc.mp4"]
        )
        self.assertNotIn("videos", model_view)
        self.assertNotIn("QUJD", model_view["videos_generated"])
        self.assertIn("shown to the user", model_view["videos_generated"])
        self.assertIn(
            "videos/generated-abc.mp4", model_view["videos_generated"]
        )
        # The original result keeps its payload for the event stream.
        self.assertEqual(result["videos"][0]["data"], "QUJD")

    def test_images_and_videos_get_separate_notes(self):
        result = {
            "text": "done",
            "images": [{"data": "QUJD", "mimeType": "image/png"}],
            "videos": [{"data": "REVG", "mimeType": "video/mp4"}],
        }
        model_view = result_for_model(
            result,
            extract_tool_images_stub(result),
            [],
            extract_tool_videos(result),
            [],
        )
        self.assertIn("images_generated", model_view)
        self.assertIn("videos_generated", model_view)
        self.assertNotIn("images", model_view)
        self.assertNotIn("videos", model_view)

    def test_results_without_media_pass_through(self):
        result = {"text": "42", "structured": {"result": 42}}
        self.assertEqual(result_for_model(result, []), result)


def extract_tool_images_stub(result):
    from agents.tool_display import extract_tool_images

    return extract_tool_images(result)


class PersistToolVideosTests(unittest.TestCase):
    """Generated clips are saved as files in the chat's video workspace,
    and the event stream only ever carries local or hosted URLs."""

    def _server(self):
        from app import server as server_module

        return server_module

    def test_a_data_url_clip_is_saved_and_streams_its_local_url(self):
        server = self._server()
        payload = b"\x00\x00\x00\x18ftypmp42fake-clip-bytes"
        source = (
            "data:video/mp4;base64,"
            + payload.hex().encode().decode()  # hex is valid base64-ish
        )
        # Use real base64 for the payload.
        import base64

        source = (
            "data:video/mp4;base64,"
            + base64.b64encode(payload).decode()
        )
        renderable, saved = asyncio.run(
            server.persist_chat_tool_videos("persist-videos-t1", [source])
        )
        self.assertEqual(len(saved), 1)
        self.assertTrue(saved[0].startswith("videos/generated-"))
        self.assertTrue(saved[0].endswith(".mp4"))
        # The event stream carries the local file URL, not the payload.
        self.assertEqual(renderable, [saved and (
            f"/api/chat/persist-videos-t1/file/{saved[0]}"
        )])
        # The clip is listed in the chat's Files.
        paths = [f["path"] for f in server.chat_file_list("persist-videos-t1")]
        self.assertIn(saved[0], paths)
        # The same clip saved twice saves once.
        renderable2, saved2 = asyncio.run(
            server.persist_chat_tool_videos("persist-videos-t1", [source])
        )
        self.assertEqual(saved2, saved)
        self.assertEqual(renderable2, renderable)

    def test_an_oversized_clip_is_dropped_not_streamed(self):
        server = self._server()
        import base64

        payload = b"x" * (server.CHAT_VIDEO_MAX_PER_VIDEO + 1)
        source = (
            "data:video/mp4;base64,"
            + base64.b64encode(payload).decode()
        )
        renderable, saved = asyncio.run(
            server.persist_chat_tool_videos("persist-videos-t2", [source])
        )
        self.assertEqual(renderable, [])
        self.assertEqual(saved, [])

    def test_an_undownloadable_hosted_clip_keeps_its_url(self):
        server = self._server()
        renderable, saved = asyncio.run(
            server.persist_chat_tool_videos(
                "persist-videos-t3",
                ["http://127.0.0.1:9/nowhere/clip.mp4"],
            )
        )
        self.assertEqual(
            renderable, ["http://127.0.0.1:9/nowhere/clip.mp4"]
        )
        self.assertEqual(saved, [])

    def test_the_store_honors_the_per_chat_cap(self):
        server = self._server()
        old_total = server.CHAT_VIDEO_MAX_TOTAL
        # Two 5-byte clips sum to exactly the old 10-cap; one below
        # makes the oldest drop off when the second one lands.
        server.CHAT_VIDEO_MAX_TOTAL = 9
        try:
            server._store_chat_video("persist-videos-t4", "videos/a.mp4", b"12345")
            server._store_chat_video("persist-videos-t4", "videos/b.mp4", b"12345")
            videos = server._CHAT_VIDEO_FILES["persist-videos-t4"]
            # The oldest clip dropped off when the second one landed.
            self.assertNotIn("videos/a.mp4", videos)
            self.assertIn("videos/b.mp4", videos)
        finally:
            server.CHAT_VIDEO_MAX_TOTAL = old_total
            server._CHAT_VIDEO_FILES.pop("persist-videos-t4", None)


class RangeResponseTests(unittest.TestCase):
    """Video files answer Range requests so seeking (and Safari) work."""

    def _server(self):
        from app import server as server_module

        return server_module

    def _request(self, range_header=None):
        headers = {"range": range_header} if range_header else {}
        return type("Request", (), {"headers": headers})()

    def test_a_range_request_slices_the_clip(self):
        server = self._server()
        response = server._range_response(
            b"0123456789", "video/mp4", "clip.mp4",
            self._request("bytes=2-5"),
        )
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.body, b"2345")
        self.assertEqual(
            response.headers["content-range"], "bytes 2-5/10"
        )
        self.assertEqual(response.headers["accept-ranges"], "bytes")

    def test_an_open_ended_range_runs_to_the_end(self):
        server = self._server()
        response = server._range_response(
            b"0123456789", "video/mp4", "clip.mp4",
            self._request("bytes=7-"),
        )
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.body, b"789")

    def test_a_malformed_range_falls_back_to_the_whole_clip(self):
        server = self._server()
        response = server._range_response(
            b"0123456789", "video/mp4", "clip.mp4",
            self._request("chunks=1-2"),
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.body, b"0123456789")

    def test_without_a_range_header_the_whole_clip_answers(self):
        server = self._server()
        response = server._range_response(
            b"0123456789", "video/mp4", "clip.mp4", self._request()
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["accept-ranges"], "bytes")
        self.assertIn("inline", response.headers["content-disposition"])


class FrontendWiringTests(unittest.TestCase):
    """The web app, the mobile app, and the public share page render
    generated videos (the player cards and the Files previews)."""

    @classmethod
    def setUpClass(cls):
        from app import server as server_module

        cls.frontend = server_module.FRONTEND_DIR

    def _read(self, name):
        return (self.frontend / name).read_text(encoding="utf-8")

    def test_web_app_renders_the_player_card(self):
        html = self._read("index.html")
        self.assertIn("buildGeneratedVideoCard", html)
        self.assertIn("isVideoPath", html)
        self.assertIn("chat-file-video", html)
        # Both the generic and the MCP card builders branch on videos.
        self.assertGreaterEqual(html.count("buildGeneratedVideoCard(entry"), 2)

    def test_mobile_app_renders_the_player_card(self):
        html = self._read("mobile.html")
        self.assertIn("buildGeneratedVideoCard", html)
        self.assertIn("isVideoPath", html)
        self.assertIn("S.chatVideos", html)
        self.assertIn("S.agentVideos", html)
        self.assertIn("appendVideosSection", html)

    def test_share_page_renders_the_player_card(self):
        html = self._read("share.html")
        self.assertIn("buildGeneratedVideoCard", html)
        self.assertIn("generated-videos", html)

    def test_backend_serves_videos_inline_with_ranges(self):
        from app import server as server_module

        source = server_module.download_chat_file.__doc__ or ""
        self.assertIn("video", source.lower())


if __name__ == "__main__":
    unittest.main()
