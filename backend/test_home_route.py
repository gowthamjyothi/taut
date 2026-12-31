"""Unit tests for the /home route.

The embedded home page — intro cards, the agent demo player and the
example prompt buttons — is served at /home behind the same login gate
as every other page. index.html shows it in an iframe and listens for
its postMessage({taut, prompt}) so the buttons start real chats and
agents in the app.
"""

import unittest
from types import SimpleNamespace

from app import server as server_module


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


class HomePageRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_signed_out_visitors_get_the_login_page(self):
        response = await server_module.home_page(_fake_request())
        self.assertTrue(str(response.path).endswith("auth.html"))

    async def test_signed_in_users_get_the_home_page(self):
        response = await server_module.home_page(
            _fake_request({"email": "octo@example.com"})
        )
        self.assertTrue(str(response.path).endswith("home.html"))

    def test_the_home_page_has_the_postmessage_bridge(self):
        html = (server_module.FRONTEND_DIR / "home.html").read_text(encoding="utf-8")
        self.assertIn('parent.postMessage({taut:b.dataset.kind', html)
        self.assertIn('data-kind="chat"', html)
        self.assertIn('data-kind="agent"', html)
        self.assertIn('id="player"', html)

    def test_the_home_page_shows_the_google_sample_run(self):
        html = (server_module.FRONTEND_DIR / "home.html").read_text(encoding="utf-8")
        # The TAUT-with-Google demo rides under the agent demo: the wire
        # from the TAUT node to the Google hub with its Gmail, Calendar and
        # Tasks satellites, then the chat that sends the mail and creates
        # the event.
        self.assertIn('id="gplayer"', html)
        self.assertIn('id="g-play"', html)
        self.assertIn('id="g-seek"', html)
        for icon in (">Gmail<", ">Calendar<", ">Tasks<"):
            self.assertIn(icon, html)
        # The Google brand G and the app icons are drawn as SVG, with the
        # brand colors kept.
        self.assertIn("#EA4335", html)
        self.assertIn("Gmail: send email", html)
        self.assertIn("Calendar: create event", html)

    def test_the_home_page_offers_google_examples(self):
        html = (server_module.FRONTEND_DIR / "home.html").read_text(encoding="utf-8")
        # Gmail, Calendar and Tasks examples go through the same chat
        # bridge as the other examples (the Google tools are normal chat
        # tools). The group also carries the Drive / Docs / Sheets /
        # Slides and GitHub examples.
        self.assertIn("<h3>Google and GitHub</h3>", html)
        self.assertIn("Send an email", html)
        self.assertIn("calendar event", html)
        self.assertIn("Google Tasks", html)

    def test_the_taut_mark_heads_the_home_page_and_the_app(self):
        home = (server_module.FRONTEND_DIR / "home.html").read_text(encoding="utf-8")
        index = (server_module.FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
        mark = 'd="M2 14Q12 6 22 14"'
        # The taut-wire image (the strung line between the two anchors)
        # heads the home page and the app header.
        self.assertIn(mark, home)
        self.assertIn(mark, index)
        self.assertIn("Google Apps", home)

    def test_the_app_shows_the_home_page_in_an_iframe(self):
        html = (server_module.FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn('src="/home"', html)
        self.assertIn('addEventListener("message"', html)


class ToolDemoRouteTests(unittest.IsolatedAsyncioTestCase):
    """The /tool-demo design reference for the tool cards."""

    async def test_signed_out_visitors_get_the_login_page(self):
        response = await server_module.tool_demo_page(_fake_request())
        self.assertTrue(str(response.path).endswith("auth.html"))

    async def test_signed_in_users_get_the_demo_page(self):
        response = await server_module.tool_demo_page(
            _fake_request({"email": "octo@example.com"})
        )
        self.assertTrue(str(response.path).endswith("tool-demo.html"))

    def test_the_demo_uses_the_real_icon_assets(self):
        html = (server_module.FRONTEND_DIR / "tool-demo.html").read_text(encoding="utf-8")
        # Google steps wear the real product marks from /icons, the same
        # files the app's tool cards render.
        self.assertIn("icons/google.png", html)
        self.assertIn("icons/gmail.png", html)
        self.assertIn("icons/calendar.png", html)
        for logo in ("google", "gmail", "calendar", "tasks", "docs"):
            self.assertTrue(
                (server_module.FRONTEND_DIR / "icons" / f"{logo}.png").exists(),
                f"icons/{logo}.png is missing",
            )


if __name__ == "__main__":
    unittest.main()
