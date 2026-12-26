"""The login context of the current request.

The session knows HOW the user signed in (``provider``: "google",
"github", or "github_app"), but deeper layers — the agent manager — only
ever receive an email. This module carries the request's login identity
down to code that has no request access, so the stored Google connection
(the refresh token) is only ever handed to Google logins: a GitHub login
must never reach the Gmail / Tasks / Calendar tools, even when its email
matches a connected Google account.

The middleware in app/server.py sets this for every request, and a
background task spawned from a request inherits the same context. Code
that runs with no request at all (a scheduled agent run) sees no login
and falls back to the stored per-account consent.
"""

import contextvars

_login_email: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "taut_login_email", default=None
)
_login_provider: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "taut_login_provider", default=None
)
# True while this context belongs to a live request (set by the
# middleware); False outside one — a scheduled background run.
_in_request: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "taut_login_in_request", default=False
)


def set_login_context(email: str | None, provider: str | None) -> None:
    """Record the current request's login identity (the middleware calls
    this for every http/websocket request, even when the session carries
    no provider yet — a pre-upgrade login)."""
    _login_email.set(email or None)
    _login_provider.set(provider or None)
    _in_request.set(True)


def clear_login_context() -> None:
    """Reset the login context (tests) — back to the no-request state."""
    _login_email.set(None)
    _login_provider.set(None)
    _in_request.set(False)


def current_login_email() -> str | None:
    """The email the current request signed in with, if any."""
    return _login_email.get()


def current_login_provider() -> str | None:
    """How the current request signed in: "google", "github",
    "github_app" — or None for a pre-upgrade session or code that does
    not run inside a request."""
    return _login_provider.get()


def is_google_login() -> bool:
    """True only when the current request signed in with Google."""
    return _in_request.get() and _login_provider.get() == "google"


def google_connection_allowed() -> bool:
    """Whether this context may use the stored Google connection.

    Inside a request: only a Google login (a GitHub / GitHub App login —
    or a pre-upgrade session without a provider — fails closed). Outside
    any request (a scheduled background run): the stored per-account
    consent decides, which is exactly what the row IS."""
    if _in_request.get():
        return _login_provider.get() == "google"
    return True
