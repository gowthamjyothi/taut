#!/usr/bin/env python3
"""Run the REAL backend locally with an in-memory database stub and a
dev-login route, so a real browser can drive the whole chat flow against
a mock LLM. Usage: python e2e_server.py [backend_dir] [port]"""

import json
import os
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

BACKEND = Path(sys.argv[1] if len(sys.argv) > 1 else
               Path(__file__).resolve().parents[1] / "backend")
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8877

os.environ.setdefault("db_url", "https://dummy.supabase.co")
os.environ.setdefault("db_api", "dummy-key")
os.environ.setdefault("SESSION_SECRET", "e2e-secret")
os.environ.setdefault("base_url", "http://127.0.0.1:8765/v1")
os.environ.setdefault("api_key", "mock-key")
os.environ.setdefault("LLM_MODEL", "mock-model")

sys.path.insert(0, str(BACKEND))

from app import server as srv  # noqa: E402
import uvicorn  # noqa: E402
from starlette.requests import Request  # noqa: E402


def _db_copy(value):
    """Round-trip a value through JSON like a real database write+read:
    every row that comes back is a fresh tree, never the live object the
    app still holds (that identity difference is exactly what production
    guarantees)."""
    return json.loads(json.dumps(value, default=str))


class MemoryTable:
    """Just enough supabase for the chat flow: select/eq/limit/insert/
    update/upsert chains returning .execute() -> SimpleNamespace(data)."""

    def __init__(self, rows):
        self.rows = rows
        self._select_cols = None
        self._filters = []
        self._limit = None
        self._pending_update = None
        self._pending_insert = None
        self._pending_upsert = None

    def select(self, *cols):
        # supabase passes one comma-joined string ("id, title, todos").
        self._select_cols = [
            c.strip() for arg in cols for c in str(arg).split(",") if c.strip()
        ] or ["*"]
        return self

    def eq(self, col, value):
        self._filters.append((col, value))
        return self

    def limit(self, n):
        self._limit = n
        return self

    def insert(self, payload):
        self._pending_insert = dict(payload)
        return self

    def update(self, payload):
        self._pending_update = dict(payload)
        return self

    def upsert(self, payload):
        self._pending_upsert = dict(payload)
        return self

    def execute(self):
        matched = [
            row for row in self.rows
            if all(row.get(c) == v for c, v in self._filters)
        ]
        if self._pending_insert is not None:
            row = _db_copy(self._pending_insert)
            self.rows.append(row)
            return SimpleNamespace(data=[_db_copy(row)])
        if self._pending_upsert is not None:
            row = _db_copy(self._pending_upsert)
            key = ("chat_id", "role")
            same = next(
                (r for r in self.rows
                 if all(r.get(c) == row.get(c) for c in key)),
                None,
            )
            if same is not None:
                same.update(row)
            else:
                self.rows.append(row)
            return SimpleNamespace(data=[_db_copy(row)])
        if self._pending_update is not None:
            for row in matched:
                row.update(_db_copy(self._pending_update))
            data = (
                [{c: row.get(c) for c in self._select_cols} for row in matched]
                if self._select_cols and self._select_cols != ["*"]
                else [_db_copy(row) for row in matched]
            )
            return SimpleNamespace(data=data)
        data = matched[: self._limit] if self._limit else matched
        if self._select_cols and self._select_cols != ["*"]:
            data = [{c: row.get(c) for c in self._select_cols} for row in data]
        return SimpleNamespace(data=[_db_copy(row) for row in data])


TABLES = {
    "taut_chats": [],
    "taut_byok": [],
    "taut_projects": [],
    "taut_mcp_servers": [],
    "taut_google_accounts": [],
}


class MemorySup:
    def table(self, name):
        return MemoryTable(TABLES.setdefault(name, []))


srv.sup = MemorySup()

# The agent manager was built at import time with the real (dummy)
# client: repoint both its db and its workspace storage.
srv.agent_manager.db = srv.sup
from agents.storage import WorkspaceStorage, WorkspaceStorageError  # noqa: E402


class MemoryWorkspaceStorage(WorkspaceStorage):
    def __init__(self):
        super().__init__(None)
        self.files = {}

    def _ensure_bucket(self):
        return "memory"

    def _upload(self, key, content, content_type):
        self.files[key] = content

    def _download(self, key):
        if key not in self.files:
            raise WorkspaceStorageError(f"no such key: {key}")
        return self.files[key]


srv.agent_manager.workspace_storage = MemoryWorkspaceStorage()

DEV_EMAIL = "e2e@local.test"


@srv.app.get("/__dev_login")
async def dev_login(request: Request):
    request.session["email"] = DEV_EMAIL
    request.session["user"] = "E2E Tester"
    request.session["provider"] = "github"
    return {"ok": True, "email": DEV_EMAIL}


@srv.app.get("/__dev_tables")
async def dev_tables():
    return {name: len(rows) for name, rows in TABLES.items()}


if __name__ == "__main__":
    print(f"serving app from {BACKEND} on 127.0.0.1:{PORT}")
    uvicorn.run(srv.app, host="127.0.0.1", port=PORT, log_level="warning")
