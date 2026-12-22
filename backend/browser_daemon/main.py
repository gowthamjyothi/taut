"""Entrypoint for the TAUT browser daemon subprocess.

Usage (spawned by ``agents.browser_service``):

    TAUT_BROWSER_CONTROL_PORT=... TAUT_BROWSER_CONTROL_TOKEN=... \
    TAUT_BROWSER_PROFILE_DIR=... python -m browser_daemon

The daemon must run with the backend directory on ``sys.path`` so
``browser_daemon`` and Playwright import cleanly.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from browser_daemon.api import create_app  # noqa: E402
from browser_daemon.engine import BrowserEngine  # noqa: E402


def main():
    port = int(os.getenv("TAUT_BROWSER_CONTROL_PORT", "0")) or None
    token = os.getenv("TAUT_BROWSER_CONTROL_TOKEN", "")
    if not token:
        print("[browser-daemon] TAUT_BROWSER_CONTROL_TOKEN is required", file=sys.stderr)
        sys.exit(2)
    profile_dir = os.getenv(
        "TAUT_BROWSER_PROFILE_DIR", str(BACKEND_DIR / "browser_profile")
    )
    viewport = (
        int(os.getenv("TAUT_BROWSER_VIEWPORT_W", "1440")),
        int(os.getenv("TAUT_BROWSER_VIEWPORT_H", "900")),
    )

    engine = BrowserEngine(profile_dir, viewport=viewport)
    app = create_app(engine)
    print(f"[browser-daemon] control API on 127.0.0.1:{port}", file=sys.stderr, flush=True)
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )


if __name__ == "__main__":
    main()
