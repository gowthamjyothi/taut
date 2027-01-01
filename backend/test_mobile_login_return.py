"""Unit tests for the mobile sign-in and its return paths.

Phones sign in through the system browser (where the device's Google
and GitHub accounts live), so every sign-in start accepts a `return`
path that the callback replays — the mobile app asks for /mobile and
the finished login lands back in the app instead of the desktop page.
Only same-site relative paths are allowed.
"""

import json
import unittest
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

from app import server as server_module


def _fake_request(session=None, headers=None):
    return SimpleNamespace(
        session=session if session is not None else {},
        headers=headers
        or {
            "host": "taut.twss.shop",
            "x-forwarded-proto": "https",
        },
        url=SimpleNamespace(scheme="http", netloc="taut.twss.shop"),
    )


class SafeReturnPathTests(unittest.TestCase):
    def test_same_site_paths_are_allowed(self):
        self.assertEqual(server_module._safe_return_path("/mobile"), "/mobile")
        self.assertEqual(server_module._safe_return_path("/"), "/")
        self.assertEqual(server_module._safe_return_path(None), None)
        self.assertEqual(server_module._safe_return_path(""), None)

    def test_foreign_and_absolute_targets_are_refused(self):
        # "//evil.com" is a protocol-relative jump to another host.
        self.assertIsNone(server_module._safe_return_path("//evil.com"))
        # Scheme-carrying and Windows-style paths never replay.
        self.assertIsNone(server_module._safe_return_path("https://evil.com"))
        self.assertIsNone(server_module._safe_return_path("/a:b"))
        self.assertIsNone(server_module._safe_return_path("/a\\b"))
        # Relative-only: an attacker-controlled absolute path stays out.
        self.assertIsNone(server_module._safe_return_path("mobile"))
        # Absurd lengths are dropped, not stored.
        self.assertIsNone(server_module._safe_return_path("/" + "a" * 200))


class AuthPageRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_signed_out_visitors_get_the_sign_in_page(self):
        response = await server_module.auth_page(_fake_request())
        self.assertTrue(str(response.path).endswith("auth.html"))

    async def test_signed_in_visitors_go_to_the_return_page(self):
        response = await server_module.auth_page(
            _fake_request({"email": "octo@example.com"}), return_to="/mobile"
        )
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["location"], "/mobile")

    async def test_signed_in_visitors_without_a_return_go_home(self):
        response = await server_module.auth_page(
            _fake_request({"email": "octo@example.com"})
        )
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["location"], "/")

    async def test_foreign_return_pages_are_ignored(self):
        response = await server_module.auth_page(
            _fake_request({"email": "octo@example.com"}),
            return_to="//evil.com",
        )
        self.assertEqual(response.headers["location"], "/")


class GoogleLoginReturnTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_mobile_return_lands_in_the_session(self):
        from unittest.mock import patch

        request = _fake_request()
        env = {
            "google_client_id": "cid",
            "google_client_secret": "csecret",
            "google_redirect_uri": "",
        }
        with patch.dict("os.environ", env, clear=False):
            response = await server_module.google_login(
                request, return_to="/mobile"
            )
        self.assertEqual(response.status_code, 307)
        target = urlparse(response.headers["location"])
        self.assertEqual(target.netloc, "accounts.google.com")
        # The sign-in replays the mobile return after the callback.
        self.assertEqual(request.session["auth_return"], "/mobile")

    async def test_foreign_returns_are_not_stored(self):
        from unittest.mock import patch

        request = _fake_request()
        env = {
            "google_client_id": "cid",
            "google_client_secret": "csecret",
            "google_redirect_uri": "",
        }
        with patch.dict("os.environ", env, clear=False):
            await server_module.google_login(request, return_to="//evil.com")
        self.assertIsNone(request.session["auth_return"])


class GithubLoginReturnTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_mobile_return_is_remembered(self):
        request = _fake_request()
        response = await server_module.github_login(request, return_to="/mobile")
        self.assertEqual(response.status_code, 307)
        target = urlparse(response.headers["location"])
        self.assertEqual(target.netloc, "github.com")
        # The mobile return rides the session to the callback.
        self.assertEqual(request.session["github_return"], "/mobile")


class GithubAppAuthorizeReturnTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_mobile_return_beats_the_agent_page(self):
        from unittest.mock import patch

        request = _fake_request()
        with patch.object(
            server_module.github_app, "generate_state", return_value="st"
        ), patch.object(
            server_module.github_app,
            "authorize_url",
            return_value="https://github.com/login/oauth/authorize?x=1",
        ):
            await server_module.github_app_authorize(
                request, agent="agent-123", return_to="/mobile"
            )
        self.assertEqual(request.session["github_app_return"], "/mobile")

    async def test_the_desktop_agent_return_still_works(self):
        from unittest.mock import patch

        request = _fake_request()
        with patch.object(
            server_module.github_app, "generate_state", return_value="st"
        ), patch.object(
            server_module.github_app,
            "authorize_url",
            return_value="https://github.com/login/oauth/authorize?x=1",
        ):
            await server_module.github_app_authorize(request, agent="agent-123")
        self.assertEqual(
            request.session["github_app_return"], "/agent/agent-123"
        )

    async def test_the_mobile_return_survives_a_retry_restart(self):
        request = _fake_request({"github_app_return": "/mobile"})
        response = server_module._github_app_start_authorize(request, retry=True)
        self.assertIn("return=%2Fmobile", response.headers["location"])

    async def test_the_agent_return_survives_a_retry_restart(self):
        request = _fake_request({"github_app_return": "/agent/agent-9"})
        response = server_module._github_app_start_authorize(request, retry=True)
        self.assertIn("agent=agent-9", response.headers["location"])
        self.assertNotIn("return=", response.headers["location"])


class ReturnQueryBindingTests(unittest.TestCase):
    """The phone sends `?return=/mobile` — the URL-level binding is what
    turns it into the stored return path. A route bound to the wrong
    query name would silently ignore it, so every sign-in start is
    proven through the real ASGI stack, reading the session cookie the
    app itself sets."""

    @staticmethod
    def _signed_session_cookie(session: dict) -> str:
        import itsdangerous
        from base64 import b64encode

        payload = b64encode(json.dumps(session).encode("utf-8"))
        return itsdangerous.TimestampSigner(
            str(server_module.SESSION_SECRET)
        ).sign(payload).decode("utf-8")

    @staticmethod
    def _read_session_cookie(client, path, cookie):
        import itsdangerous
        from base64 import b64decode

        response = client.get(
            path, cookies={"session": cookie}, follow_redirects=False
        )
        updated = response.cookies.get("session") or cookie
        data = itsdangerous.TimestampSigner(
            str(server_module.SESSION_SECRET)
        ).unsign(updated.encode("utf-8"), max_age=14 * 24 * 60 * 60)
        return response, json.loads(b64decode(data))

    def test_the_auth_page_binds_the_return_query(self):
        from fastapi.testclient import TestClient

        client = TestClient(server_module.app)
        cookie = self._signed_session_cookie({"email": "octo@example.com"})
        response = client.get(
            "/auth?return=%2Fmobile",
            cookies={"session": cookie},
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["location"], "/mobile")

    def test_the_google_start_stores_the_mobile_return(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient

        env = {
            "google_client_id": "cid",
            "google_client_secret": "csecret",
            "google_redirect_uri": "",
        }
        with patch.dict("os.environ", env, clear=False):
            client = TestClient(server_module.app)
            cookie = self._signed_session_cookie({})
            response, session = self._read_session_cookie(
                client, "/api/auth/google?return=%2Fmobile", cookie
            )
        self.assertEqual(response.status_code, 307)
        self.assertIn("accounts.google.com", response.headers["location"])
        self.assertEqual(session["auth_return"], "/mobile")

    def test_the_github_start_stores_the_mobile_return(self):
        from fastapi.testclient import TestClient

        client = TestClient(server_module.app)
        cookie = self._signed_session_cookie({})
        response, session = self._read_session_cookie(
            client, "/api/github?return=%2Fmobile", cookie
        )
        self.assertEqual(response.status_code, 307)
        self.assertIn("github.com", response.headers["location"])
        self.assertEqual(session["github_return"], "/mobile")

    def test_the_github_app_authorize_stores_the_mobile_return(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient

        with patch.object(
            server_module.github_app,
            "authorize_url",
            return_value="https://github.com/login/oauth/authorize?x=1",
        ):
            client = TestClient(server_module.app)
            cookie = self._signed_session_cookie({})
            response, session = self._read_session_cookie(
                client,
                "/github/app/authorize?return=%2Fmobile",
                cookie,
            )
        self.assertEqual(response.status_code, 307)
        self.assertIn("github.com", response.headers["location"])
        self.assertEqual(session["github_app_return"], "/mobile")


class MobileSignInFrontendTests(unittest.TestCase):
    """The wiring the phone app needs, checked in the shipped HTML."""

    def test_the_gate_signs_in_through_the_system_browser(self):
        html = (server_module.FRONTEND_DIR / "mobile.html").read_text(
            encoding="utf-8"
        )
        # The gate opens /auth with the mobile return in the system
        # browser (window.open), where the device's accounts live.
        self.assertIn('id="gateSignIn"', html)
        self.assertIn(
            'window.open("/auth?return=%2Fmobile", "_blank", "noopener")', html
        )
        # Coming back from the browser, the app notices the login by
        # itself — the gate rechecks instead of waiting for a reload.
        self.assertIn("watchForSignIn", html)
        self.assertIn("checkGateSignIn", html)

    def test_the_gate_and_connect_google_carry_the_mobile_return(self):
        html = (server_module.FRONTEND_DIR / "mobile.html").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            'window.open("/api/auth/google?return=%2Fmobile", "_blank", "noopener")',
            html,
        )

    def test_the_auth_page_passes_the_return_through_on_phones(self):
        html = (server_module.FRONTEND_DIR / "auth.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("mobileSignIn", html)
        self.assertIn('url.searchParams.set("return", safeReturn)', html)

    def test_the_plugin_sheet_returns_to_the_mobile_app(self):
        html = (server_module.FRONTEND_DIR / "mobile.html").read_text(
            encoding="utf-8"
        )
        self.assertIn('"&return=%2Fmobile"', html)
