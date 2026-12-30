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

    def test_the_app_shows_the_home_page_in_an_iframe(self):
        html = (server_module.FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn('src="/home"', html)
        self.assertIn('addEventListener("message"', html)


if __name__ == "__main__":
    unittest.main()
