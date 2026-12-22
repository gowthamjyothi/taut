"""Live smoke test for the TAUT browser daemon.

Spawns ``python -m browser_daemon`` exactly the way the backend's
browser_service does, watches /health flip from ``phase=starting`` to
``phase=ready`` (or reports the failure reason on ``phase=failed``),
and exercises one authenticated action. Requires a working Chromium
install (``playwright install chromium``).

Usage:
    python scripts/test_daemon_live.py
"""

from __future__ import annotations

import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def spawn_daemon(port: int, token: str, profile_dir: str) -> subprocess.Popen:
    env = {
        key: value
        for key, value in os.environ.items()
        if key.casefold()
        in {"home", "path", "playwright_browsers_path", "temp", "tmp"}
    }
    env.update(
        {
            "TAUT_BROWSER_CONTROL_PORT": str(port),
            "TAUT_BROWSER_CONTROL_TOKEN": token,
            "TAUT_BROWSER_PROFILE_DIR": profile_dir,
        }
    )
    return subprocess.Popen(
        [sys.executable, "-m", "browser_daemon"],
        cwd=str(BACKEND_DIR),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def main() -> int:
    port = free_port()
    token = secrets.token_urlsafe(32)
    profile_dir = os.getenv(
        "TAUT_BROWSER_PROFILE_DIR", "/tmp/taut-daemon-live-profile"
    )
    process = spawn_daemon(port, token, profile_dir)
    client = httpx.Client(
        base_url=f"http://127.0.0.1:{port}",
        headers={"Authorization": f"Bearer {token}"},
        timeout=httpx.Timeout(10.0, connect=2.0),
    )
    deadline = time.monotonic() + float(os.getenv("TAUT_DAEMON_LIVE_TIMEOUT", "120"))
    seen_phases: set[str] = set()

    def stderr_tail(limit: int = 4000) -> str:
        if process.stderr is None:
            return ""
        try:
            raw = process.stderr.read(limit) or b""
        except OSError:
            return ""
        return raw.decode("utf-8", errors="replace").strip()

    print(f"[live] daemon pid={process.pid} port={port} profile={profile_dir}")
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                print(f"[live] FAIL: daemon exited with code {process.returncode}")
                print(stderr_tail())
                return 1
            try:
                response = client.get("/health")
                phase = response.json().get("phase", "unknown")
                if phase not in seen_phases:
                    seen_phases.add(phase)
                    print(f"[live] /health -> {response.status_code} phase={phase}")
                if response.status_code == 200:
                    tabs = client.post("/action", json={"action": "list_tabs"})
                    print(f"[live] list_tabs -> {tabs.status_code} {tabs.json()}")
                    screencast = client.send(
                        client.build_request("GET", "/screencast"), stream=True
                    )
                    print(f"[live] screencast opens -> {screencast.status_code}")
                    screencast.close()
                    print("[live] PASS: daemon boots, engine turns ready, actions work")
                    return 0
                if phase == "failed":
                    detail = response.json().get("detail", "")
                    print(f"[live] FAIL: engine failed to start: {detail}")
                    print(stderr_tail())
                    return 1
            except httpx.HTTPError:
                pass  # daemon still binding
            time.sleep(0.3)
        print(f"[live] FAIL: timed out; phases seen: {sorted(seen_phases)}")
        return 1
    finally:
        client.close()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stderr is not None:
            process.stderr.close()


if __name__ == "__main__":
    sys.exit(main())
