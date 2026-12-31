"""Unit tests for the tool_activity display summaries."""

import asyncio
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.tool_display import summarize_tool_args, summarize_tool_result


class SummarizeToolArgsTests(unittest.TestCase):
    def test_gmail_send_passes_whitelisted_keys(self):
        args = summarize_tool_args("gmail_send", {
            "to": "kartik@example.com",
            "subject": "Demo moved to Friday",
            "body": "Hi, the demo moved to Friday.",
            "cc": "",
        })
        self.assertEqual(args, {
            "to": "kartik@example.com",
            "subject": "Demo moved to Friday",
            "body": "Hi, the demo moved to Friday.",
            "cc": "",
        })

    def test_unknown_tool_returns_none(self):
        self.assertIsNone(summarize_tool_args("run_check", {"check": "npm test"}))

    def test_file_content_never_passes_through(self):
        args = summarize_tool_args("create_file", {
            "path": "index.html",
            "content": "<html>" + "x" * 5000 + "</html>",
        })
        self.assertEqual(args, {"path": "index.html"})

    def test_long_body_is_truncated(self):
        args = summarize_tool_args("gmail_send", {
            "to": "a@b.co",
            "subject": "s",
            "body": "y" * 900,
        })
        self.assertLessEqual(len(args["body"]), 600)
        self.assertTrue(args["body"].endswith("…"))

    def test_non_dict_arguments_return_none(self):
        self.assertIsNone(summarize_tool_args("web_search", "not a dict"))


class SummarizeToolResultTests(unittest.TestCase):
    def test_web_search_builds_sources(self):
        result = summarize_tool_result("web_search", {
            "query": "next.js caching",
            "provider": "tavily",
            "count": 2,
            "results": [
                {"title": "Caching guide", "url": "https://nextjs.org/docs",
                 "snippet": "Caching in Next.js"},
                {"title": "More", "url": "https://example.com/more",
                 "snippet": "Extra reading"},
                "not-a-dict",
            ],
        })
        self.assertEqual(len(result["sources"]), 2)
        self.assertEqual(result["sources"][0]["title"], "Caching guide")
        self.assertEqual(result["query"], "next.js caching")

    def test_error_result_returns_none(self):
        self.assertIsNone(summarize_tool_result("web_search", {"error": "boom"}))

    def test_gmail_send_keeps_status(self):
        result = summarize_tool_result("gmail_send", {
            "sent": True,
            "to": ["kartik@example.com"],
            "subject": "Demo moved",
            "message_id": "abc123",
            "thread_id": "t1",
        })
        self.assertTrue(result["sent"])
        self.assertNotIn("thread_id", result)

    def test_create_file_keeps_bytes(self):
        result = summarize_tool_result("create_file", {
            "path": "README.md", "bytes": 120, "created": True,
        })
        self.assertEqual(result, {"path": "README.md", "bytes": 120,
                                   "created": True})

    def test_plain_text_result_returns_none(self):
        self.assertIsNone(summarize_tool_result("run_check", "exit 0"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
