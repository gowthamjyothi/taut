"""Long-lived headless Chromium service for TAUT.

The daemon keeps one Playwright ``launch_persistent_context`` browser alive
for the whole backend lifetime. Because the user-data directory persists,
cookies and logins (for example a Gmail session the user signed into once
through the live view) survive restarts and agent runs. The backend's
FastAPI app owns the daemon process; the per-run MCP server subprocess and
the HTTP control API both talk to it over an authenticated localhost port.
"""

from browser_daemon.engine import BrowserEngine, BrowserError
from browser_daemon.api import create_app

__all__ = ["BrowserEngine", "BrowserError", "create_app"]
