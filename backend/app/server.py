from fastapi import FastAPI , Form ,Request
from database.db import sup
from llm.llm import (
    LLMClient,
    UserLLMClient,
    MAX_BYOK_KEYS_PER_PROVIDER,
    MAX_BYOK_PROVIDERS,
    normalize_byok_providers,
)
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.sessions import SessionMiddleware
import httpx
from pydantic import BaseModel
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, HTTPException, Query, Request, File, UploadFile
import asyncio
import base64
import hashlib
import io
import json
import logging
import hmac
import mimetypes
import re
import secrets
import time
import zipfile
from urllib.parse import quote
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Literal

from agents.manager import (
    AgentManager,
    AgentWorkflowError,
    BROWSER_AGENT_SCAN_PROMPT,
    PreviewUnavailableError,
)
from agents.browser_service import BrowserServiceError, browser_service
from agents.context import AGENT_CONTEXT_WINDOW_TOKENS
from agents.chat_google_agent import (
    CHAT_GOOGLE_TOOLS,
    CHAT_GOOGLE_TOOL_NAMES,
    execute_chat_google_tool,
    google_tool_status,
)
from agents import ask_user as ask_user_registry
from agents import mcp_client
from agents.tool_display import (
    MAX_TOOL_IMAGES,
    MAX_TOOL_VIDEOS,
    extract_tool_images,
    extract_tool_videos,
    result_for_model,
    summarize_tool_args,
    summarize_tool_result,
)
from agents.login_context import set_login_context
from agents.storage import WorkspaceStorageError
from app import github_app
from mcp.shared.exceptions import McpError
from openai import APIError
from taut_mcp.server.tools.google import (
    GoogleClient,
    GoogleError,
    build_google_auth_url,
    exchange_code_for_tokens,
    fetch_google_userinfo,
)
from llm.llm import (
    LLMClient,
    UserLLMClient,
    MAX_BYOK_KEYS_PER_PROVIDER,
    MAX_BYOK_PROVIDERS,
    normalize_byok_providers,
)
import threading
load_dotenv()
CLIENT_ID = os.getenv("github_client")
CLIENT_SECRET = os.getenv("github_secret")
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
ROOT_DIR = Path(__file__).resolve().parents[2]
class CreateCHAT(BaseModel):
    id : str
class ChatRequest(BaseModel):
    chat_id: str
    user_prompt: str
    effort : str = "low"
class ChatTitleRequest(BaseModel):
    user_prompt: str
class AgentRequest(BaseModel):
    user_prompt: str
    effort: Literal["low", "medium", "high", "max"] = "medium"
    plugins: list[str] | None = None

class BrowserAgentRequest(BaseModel):
    user_prompt: str
    effort: Literal["low", "medium", "high", "max"] = "medium"

class AgentFileSelectionRequest(BaseModel):
    selected_files: list[str]

class AgentTaskRunRequest(BaseModel):
    effort: Literal["low", "medium", "high", "max"] = "medium"
    plugins: list[str] | None = None

class AskUserAnswerRequest(BaseModel):
    answer: str

class McpServerRequest(BaseModel):
    name: str
    url: str
    # Optional credentials for MCP servers that require them — a
    # Bearer token (API key), HTTP Basic, or a custom header like
    # X-API-Key. auth_type "none" (the default) connects exactly as
    # before, so authenticated and non-authenticated servers work
    # side by side.
    auth_type: Literal["none", "bearer", "basic", "header"] = "none"
    auth_token: str = ""
    auth_username: str = ""
    auth_password: str = ""
    auth_header_name: str = ""
    auth_header_value: str = ""

class AgentPluginsRequest(BaseModel):
    plugins: list[str]

class AgentPluginToggleRequest(BaseModel):
    enabled: bool = True

class AgentGithubConnectRequest(BaseModel):
    repo: str
    branch: str | None = None
    token: str | None = None

class AgentGithubPushRequest(BaseModel):
    commit_message: str

class ByokProvider(BaseModel):
    """One OpenAI-compatible base url with a model and any number of api
    keys: every (base url, api key) pair joins one load-balanced pool."""
    base_url: str
    model: str
    api_keys: list[str]

class ByokSettingsRequest(BaseModel):
    providers: list[ByokProvider]

class RecommendRequest(BaseModel):
    """The just-finished exchange (the user's prompt and the assistant's
    reply) that /api/recommend turns into two short follow-up pills."""
    prompt: str = ""
    response: str = ""

class TopicImagesRequest(BaseModel):
    """The user's message (plus the assistant's reply, when it is already
    streaming) that /api/chat/images turns into the topic's image panel."""
    prompt: str
    response: str = ""

class TopicImageSaveRequest(BaseModel):
    """The panel /api/chat/images produced for one user message, saved
    back into the chat's history so a reload renders the pictures again
    (a later panel for the same message merges in any new pictures)."""
    chat_id: str
    prompt: str
    panel: dict

logger = logging.getLogger(__name__)

# Background agent runs that persist beyond a single SSE / HTTP connection.
# Keyed by agent_id so a tab close does not kill the running agent.
_agent_background_tasks: dict[str, asyncio.Task] = {}
_agent_event_queues: dict[str, asyncio.Queue] = {}

def chat_row_entries(row):
    """The persisted conversation entries of a chat row: user / assistant
    messages plus the image panels saved beside them (role "image").

    get_chat returns these to the frontend (which renders the panels on
    reload), while the LLM input is built from chat_messages_from_row —
    the model never sees the panels.
    """
    content = row.get("content")
    if not content:
        return []

    if isinstance(content, list):
        messages = content
    elif isinstance(content, str):
        try:
            messages = json.loads(content)
        except json.JSONDecodeError:
            return [{"role": row.get("role") or "user", "content": content}]
    else:
        return []

    if not isinstance(messages, list):
        return [{"role": row.get("role") or "user", "content": content}]

    entries = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if (
            message.get("role") in {"user", "assistant"}
            and isinstance(message.get("content"), str)
        ):
            entry = {"role": message["role"], "content": message["content"]}
            # The time the response was saved, written by _chat_stream:
            # kept here so a reload (and the public share view) can show
            # it under the reply. Old rows without it simply render none.
            created_at = message.get("created_at")
            if isinstance(created_at, str) and created_at:
                entry["created_at"] = created_at
            entries.append(entry)
        elif message.get("role") == "image":
            panel = _clean_topic_panel(message.get("panel"))
            if panel is not None:
                entries.append({"role": "image", "content": "", "panel": panel})
        elif message.get("role") == "tool" and isinstance(message.get("name"), str):
            # A tool run saved beside the reply (source stacks, mail,
            # file cards, generated-image galleries). Rendered by the
            # app and the public share page; never fed to the model
            # (chat_messages_from_row filters).
            entry = {
                "role": "tool",
                "name": message["name"],
                "status": (
                    message.get("status")
                    if isinstance(message.get("status"), str)
                    else "completed"
                ),
            }
            for key in ("args", "result"):
                if isinstance(message.get(key), dict):
                    entry[key] = message[key]
            # The pictures a tool generated (local file URLs, saved by
            # the stream): a reload renders the same gallery again.
            images = message.get("images")
            if isinstance(images, list):
                kept_images = [
                    source for source in images
                    if isinstance(source, str) and source
                ]
                if kept_images:
                    entry["images"] = kept_images[:MAX_TOOL_IMAGES]
            created_at = message.get("created_at")
            if isinstance(created_at, str) and created_at:
                entry["created_at"] = created_at
            entries.append(entry)
    return entries


def chat_messages_from_row(row):
    return [
        {"role": entry["role"], "content": entry["content"]}
        for entry in chat_row_entries(row)
        if entry["role"] in {"user", "assistant"}
    ]

llm = LLMClient()
agent_manager = AgentManager(sup, llm)


def _byok_agent_manager(client) -> AgentManager:
    """An agent manager that runs on the user's own LLM.

    A fresh AgentManager is cheap, but its process-wide bookkeeping
    (active runs, locks, previews) must stay shared with the main
    manager so both lanes behave identically: one active run per agent,
    stop works across lanes, and previews started by either lane keep
    working.
    """
    manager = AgentManager(sup, client)
    manager.local_previews = agent_manager.local_previews
    manager._agent_locks = agent_manager._agent_locks
    manager._active_runs = agent_manager._active_runs
    manager._preview_activity = agent_manager._preview_activity
    manager._preview_idle_tasks = agent_manager._preview_idle_tasks
    return manager


# --- Bring-your-own-keys: a user's saved providers run everything ---

# A user's saved BYOK providers live in the taut_byok table (one row per
# email, providers as json). When they exist, every chat, agent, plan,
# task run, and title request runs on a load-balanced pool of the user's
# own base urls and api keys instead of TAUT's os.getenv-configured key:
# each (base url, api key) pair rotates round-robin, a 429 cools down
# just that entry, and the request fails over to the next one.

# Per-user clients are cached so the round-robin position and rate-limit
# cooldowns survive across requests — that is what load balances a user
# with several keys. Keyed by email; invalidated on save / clear.
_user_llm_clients: dict[str, UserLLMClient] = {}
_user_llm_lock = threading.Lock()


def _user_providers_signature(providers) -> str:
    return json.dumps(providers, sort_keys=True, ensure_ascii=False)


def _load_user_providers(email):
    """Return the user's saved BYOK providers, or [] when they have none.

    Defensive by design: any missing row, unreadable column, or garbage
    shape simply means no providers (the default TAUT lane), never a
    crashed request.
    """
    try:
        response = (
            sup.table("taut_byok")
            .select("providers")
            .eq("email", email)
            .limit(1)
            .execute()
        )
    except Exception:
        logger.exception("Could not load the user's BYOK providers")
        return []
    for row in response.data or []:
        providers = normalize_byok_providers(row.get("providers") if isinstance(row, dict) else None)
        if providers:
            return providers
    return []


def _save_user_providers(email, providers):
    sup.table("taut_byok").upsert({
        "email": email,
        "providers": providers,
    }).execute()


def _clear_user_providers(email):
    sup.table("taut_byok").delete().eq("email", email).execute()


# --- The user's MCP servers (connected by URL on the home page) -----------
# A user's added MCP servers live in the taut_mcp_servers table (email,
# name, url) when it exists; a deployment without the table falls back
# to an in-memory per-email store so the feature still works within the
# process. Every listed tool joins the chat toolset under a prefixed
# name (mcp__<server>__<tool>) through agents.mcp_client.
_MCP_MEMORY: dict[str, list[dict]] = {}
_MCP_TABLE_UNAVAILABLE = False
# Credentials for servers whose table row predates the auth column (or
# where the column is missing): they keep working for the process.
_MCP_AUTH_MEMORY: dict[str, dict[str, dict]] = {}
_MCP_AUTH_COLUMN_UNAVAILABLE = False
MCP_SERVERS_MAX_PER_USER = 10


def _normalize_mcp_server_entry(entry, auth=None) -> dict | None:
    if not isinstance(entry, dict):
        return None
    name = (entry.get("name") or "").strip()
    url = (entry.get("url") or "").strip()
    if not name or not url:
        return None
    normalized = {"name": name[:60], "url": url[:600]}
    # The auth key rides only when credentials exist, so the no-auth
    # shape stays exactly {"name", "url"}.
    if auth is None and isinstance(entry.get("auth"), (dict, str)):
        auth = _mcp_auth_from_raw(entry.get("auth"))
    if auth is not None:
        normalized["auth"] = auth
    return normalized


def _mcp_auth_from_raw(raw):
    """An auth config from a stored row: a JSON string (the table's
    text column) or an already-parsed dict."""
    if isinstance(raw, dict):
        return mcp_client.normalize_auth(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            return mcp_client.normalize_auth(json.loads(raw))
        except json.JSONDecodeError:
            return None
    return None


def _load_mcp_servers(email: str) -> list[dict]:
    """The user's saved MCP servers, newest last; [] when none saved.

    Reads the table when available, otherwise the in-memory fallback.
    Each entry carries the server's auth (when configured) so every
    connection — the catalog listing and each tool call — is made with
    its credentials."""
    global _MCP_TABLE_UNAVAILABLE, _MCP_AUTH_COLUMN_UNAVAILABLE
    if not _MCP_TABLE_UNAVAILABLE:
        rows = None
        try:
            columns = (
                "name, url" if _MCP_AUTH_COLUMN_UNAVAILABLE
                else "name, url, auth"
            )
            response = (
                sup.table("taut_mcp_servers")
                .select(columns)
                .eq("email", email)
                .order("created_at")
                .execute()
            )
            rows = response.data or []
        except Exception:
            if not _MCP_AUTH_COLUMN_UNAVAILABLE:
                # Maybe just the auth column is missing (older table):
                # retry without it and keep auth in memory only.
                _MCP_AUTH_COLUMN_UNAVAILABLE = True
                try:
                    response = (
                        sup.table("taut_mcp_servers")
                        .select("name, url")
                        .eq("email", email)
                        .order("created_at")
                        .execute()
                    )
                    rows = response.data or []
                except Exception:
                    rows = None
            if rows is None:
                # The table does not exist (or is blocked): the
                # in-memory store keeps the feature working.
                _MCP_TABLE_UNAVAILABLE = True
                logger.warning(
                    "taut_mcp_servers is unavailable; MCP servers stay "
                    "in memory for this process"
                )
        if rows is not None:
            memory_auth = _MCP_AUTH_MEMORY.get(email, {})
            servers = []
            for row in rows:
                # Prefer the table's auth column; fall back to the auth
                # stashed in memory when the column is unavailable.
                auth = _mcp_auth_from_raw(row.get("auth"))
                if auth is None:
                    auth = memory_auth.get((row.get("name") or "").strip())
                normalized = _normalize_mcp_server_entry(row, auth=auth)
                if normalized:
                    servers.append(normalized)
            return servers
    return [
        normalized
        for entry in _MCP_MEMORY.get(email, [])
        if (normalized := _normalize_mcp_server_entry(entry))
    ]


def _save_mcp_server(email: str, name: str, url: str, auth=None) -> None:
    global _MCP_TABLE_UNAVAILABLE, _MCP_AUTH_COLUMN_UNAVAILABLE
    if not _MCP_TABLE_UNAVAILABLE:
        payload = {"email": email, "name": name, "url": url}
        if auth is not None:
            payload["auth"] = json.dumps(auth)
        try:
            sup.table("taut_mcp_servers").upsert(payload).execute()
            if auth is not None:
                _MCP_AUTH_MEMORY.setdefault(email, {})[name] = auth
            return
        except Exception:
            if auth is not None and not _MCP_AUTH_COLUMN_UNAVAILABLE:
                # Probably the auth column is missing on an older table:
                # store name/url without it and keep the credentials in
                # memory (add the column to persist them across
                # restarts — see the README).
                _MCP_AUTH_COLUMN_UNAVAILABLE = True
                logger.warning(
                    "taut_mcp_servers has no auth column; the server was "
                    "saved and its credentials stay in memory for this "
                    "process (ALTER TABLE taut_mcp_servers ADD COLUMN "
                    "auth TEXT; makes them persistent)"
                )
                try:
                    sup.table("taut_mcp_servers").upsert({
                        "email": email, "name": name, "url": url,
                    }).execute()
                    _MCP_AUTH_MEMORY.setdefault(email, {})[name] = auth
                    return
                except Exception:
                    pass
            _MCP_TABLE_UNAVAILABLE = True
            logger.warning(
                "taut_mcp_servers is unavailable; the MCP server was "
                "saved in memory for this process"
            )
    entry = {"name": name, "url": url}
    if auth is not None:
        entry["auth"] = auth
    _MCP_MEMORY.setdefault(email, []).append(entry)


def _delete_mcp_server(email: str, name: str) -> bool:
    global _MCP_TABLE_UNAVAILABLE
    removed = False
    if not _MCP_TABLE_UNAVAILABLE:
        try:
            sup.table("taut_mcp_servers").delete().eq("email", email).eq(
                "name", name
            ).execute()
            removed = True
        except Exception:
            _MCP_TABLE_UNAVAILABLE = True
    _MCP_AUTH_MEMORY.get(email, {}).pop(name, None)
    servers = _MCP_MEMORY.get(email, [])
    before = len(servers)
    _MCP_MEMORY[email] = [entry for entry in servers if entry.get("name") != name]
    return removed or len(_MCP_MEMORY[email]) != before


def _public_mcp_server(entry: dict) -> dict:
    """The API shape of one MCP server: name, url, and whether it is
    authenticated — never the credentials themselves."""
    public = {"name": entry["name"], "url": entry["url"]}
    auth = entry.get("auth")
    if auth:
        public["auth_type"] = auth["type"]
        public["authenticated"] = True
    return public


def _public_mcp_servers(email: str) -> list[dict]:
    return [_public_mcp_server(entry) for entry in _load_mcp_servers(email)]


def _invalidate_user_llm(email):
    with _user_llm_lock:
        _user_llm_clients.pop(email, None)


def _user_llm(email):
    """This user's load-balanced client, or None for TAUT's own lane.

    Builds one UserLLMClient from the saved providers and caches it per
    user so rotation and cooldowns carry across requests; a cache entry
    whose saved providers changed is rebuilt on the spot.
    """
    providers = _load_user_providers(email)
    if not providers:
        _invalidate_user_llm(email)
        return None
    signature = _user_providers_signature(providers)
    with _user_llm_lock:
        client = _user_llm_clients.get(email)
        if client is None or client.providers_signature != signature:
            client = UserLLMClient(providers)
            client.providers_signature = signature
            _user_llm_clients[email] = client
        return client


def _user_llm_lane(email):
    """Resolve (client, agent_manager) for this user's requests.

    Saved BYOK providers → a load-balanced UserLLMClient on its own agent
    manager; otherwise TAUT's own os.getenv-configured client and manager.
    """
    client = _user_llm(email)
    if client is None:
        return llm, agent_manager
    return client, _byok_agent_manager(client)


def _byok_summary(providers):
    if not providers:
        return "Using the TAUT default model."
    key_count = sum(len(provider["api_keys"]) for provider in providers)
    return (
        f"Using your {len(providers)} provider(s) and {key_count} api key(s) "
        "load balanced across every request."
    )



# The plain chat gets the agent's web plugin capability: web_search and
# web_read from taut_mcp.server.tools.web, driven by a capped tool loop.
CHAT_WEB_TOOL_ROUNDS = 4

# How the model decides between tool use and a plain answer: it may call
# the web tools when it wants them, and otherwise it must simply answer
# normally without calling anything. The file tools are how the chat
# "delivers" built artifacts: the model writes each file once and the
# frontend offers them for download, so it must not dump whole files
# into the conversation.
CHAT_SYSTEM_PROMPT = (
    "You are the TAUT chat assistant, with optional access to the live "
    "web and to file tools. web_search searches the web for current "
    "information and web_read fetches and reads a public webpage; call "
    "them only when the user's message genuinely needs live information "
    "you cannot confidently answer on your own, such as news, recent "
    "events, current prices, latest releases or versions, up-to-date "
    "documentation, or a fact you are unsure about. Prefer web_read only "
    "for a URL the user gave you or a promising result from web_search. "
    "create_file writes a file with its complete content, edit_file "
    "replaces one unique text snippet inside an existing file, and "
    "patch_file applies a unified diff to an existing file; use them "
    "whenever the user asks you to build or fix files, such as a "
    "website, a script, or a config, creating one file per artifact "
    "with its full content instead of pasting code into the chat. "
    "read_file returns the content of one file in the chat workspace "
    "(the user can upload files in the composer; uploaded paths are "
    "listed with the files you created), so read an upload before "
    "answering about it, summarizing it, or editing it. The "
    "files you create are delivered to the user automatically, so "
    "summarize what you built and never repeat whole file contents "
    "unless asked. ask_user asks the user one clarifying question "
    "when their request is unclear, confusing, or missing a detail "
    "that changes what you would do: call it instead of guessing — "
    "the chat shows the question, the user's answer arrives as the "
    "tool result, and you continue with certainty; ask as many "
    "questions, one at a time, as are genuinely needed, but never "
    "ask what you could reasonably assume or what the user already "
    "answered. For everything else, including casual conversation, "
    "coding help, writing, explanations, opinions, and anything you "
    "already know, call no tool and simply reply with a normal "
    "response. When you do call a tool, wait for its result and then "
    "answer the user normally, weaving in what you found."
)

# The Google section appended to CHAT_SYSTEM_PROMPT: the real tools for
# a connected Google login, or the honest fallback line for everyone
# else (the model then explains HOW to get the tools instead of failing
# with a raw error).
CHAT_GOOGLE_PROMPT_CONNECTED = (
    " You also work on the user's connected Google account through the "
    "Google tools: gmail_search searches their Gmail, gmail_read reads "
    "one message, gmail_send sends an email (pass is_html=true for a "
    "formatted HTML email, and pass pictures this chat generated in "
    "'images' by filename so they embed inline in the email — reference "
    "them in the HTML as <img src=\"filename\">), gmail_reply replies in "
    "a thread, tasks_list lists Google Tasks, tasks_create creates one, "
    "tasks_complete completes one, calendar_list_events lists upcoming "
    "events, and calendar_create_event creates an event. For Google "
    "requests: obey immediately — when the user asks you to send an "
    "email or create a task or event, call the tool NOW with the details "
    "they gave, never describe what you would do instead of doing it. Do "
    "exactly what was asked and nothing more, then confirm in one short "
    "line. Never invent Gmail message ids or Task ids: search or list "
    "first and use a real id, and when a detail is genuinely missing (for "
    "example the recipient of an email) ask one short question instead "
    "of guessing."
)
CHAT_GOOGLE_PROMPT_NOT_LOGGED_IN = (
    " You do not have Google tools in this chat (Google is not "
    "configured for this TAUT deployment): when the user asks for "
    "Gmail, Google Tasks, or Google Calendar actions, tell them Google "
    "is not configured here yet, and help with whatever can be done "
    "without them."
)
# The Google plugin stays attached even when this session did not sign
# in with Google: the tools are listed, the model may try them, and the
# frontend shows a Connect Google button (it opens the Google sign-in
# tab, which returns to TAUT signed in with Google). The model's line:
CHAT_GOOGLE_PROMPT_NOT_CONNECTED = (
    " The Google tools are attached but this user has not connected "
    "their Google account yet. When they ask for Gmail, Google Tasks, "
    "or Google Calendar actions, still call the tool once with the "
    "details they gave; if its result reports that Google is not "
    "connected, tell them to click the Connect Google button that "
    "appeared in the chat, sign in with Google in the tab that opens, "
    "and then resend their message — and help with whatever can be "
    "done without the Google tools meanwhile."
)
CHAT_GOOGLE_PROMPT_NOT_SAVED = (
    " You do not have Google tools in this chat even though the user is "
    "signed in with Google: TAUT could not load their stored Google "
    "connection (no refresh token — most often the taut_google_accounts "
    "table is missing or blocked in Supabase). When they ask for Gmail, "
    "Tasks, or Calendar actions, tell them the administrator needs to "
    "create the taut_google_accounts table (see the README) and that "
    "they must then log out and log in with Google again."
)


def chat_google_prompt_section(login_provider, google_client) -> str:
    """The Google line for the main chat's system prompt: the tools when
    a Google client was resolved; the attached-but-not-connected line
    when Google login is configured (the plugin stays attached and a
    Connect Google button appears in the chat); otherwise the fallback
    that matches how this session signed in."""
    if google_client is not None:
        return CHAT_GOOGLE_PROMPT_CONNECTED
    if _google_env_config() is None:
        return CHAT_GOOGLE_PROMPT_NOT_LOGGED_IN
    if login_provider == "google":
        return CHAT_GOOGLE_PROMPT_NOT_SAVED
    return CHAT_GOOGLE_PROMPT_NOT_CONNECTED


CHAT_WEB_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live web for current facts, news, "
                "documentation, or prices."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_read",
            "description": (
                "Fetch a public webpage URL and extract its readable text "
                "content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 8000},
                },
                "required": ["url"],
            },
        },
    },
]


CHAT_FILE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": (
                "Create or replace a file with its complete content, such "
                "as an HTML, CSS, JS, or config file for a website."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Simple relative path, e.g. index.html or "
                            "assets/style.css."
                        ),
                    },
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace one unique text snippet inside an existing file. "
                "Include enough surrounding text so the snippet matches "
                "exactly once."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "patch_file",
            "description": "Apply a unified diff patch to an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "patch": {
                        "type": "string",
                        "description": "Unified diff with @@ hunks.",
                    },
                },
                "required": ["path", "patch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read one file from the chat workspace: a file the user "
                "uploaded or an earlier run created. Returns its "
                "content so you can answer about it, summarize it, or "
                "edit it next."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "The file's path as listed in the chat file "
                            "workspace, e.g. notes.txt."
                        ),
                    },
                },
                "required": ["path"],
            },
        },
    },
]

CHAT_FILE_TOOL_NAMES = {"create_file", "edit_file", "patch_file"}

# ask_user: when the request is confusing or missing a detail, the
# model asks instead of guessing. The run suspends, the chat renders
# the question card, and the user's answer arrives as the tool result.
CHAT_ASK_USER_TOOL = {
    "type": "function",
    "function": {
        "name": "ask_user",
        "description": (
            "Ask the user one clarifying question when their request "
            "is unclear, confusing, ambiguous, or missing a necessary "
            "detail (for example which file, what recipient, or what "
            "range). The chat shows the question with your option "
            "pills and an input; the user's answer comes back as the "
            "tool result so you can continue with certainty. Ask as "
            "many questions as genuinely needed, one at a time — "
            "never guess on a detail that changes what you would do."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": (
                        "One clear, self-contained question in the "
                        "user's language."
                    ),
                },
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Up to 5 short clickable answer pills, "
                        "optional."
                    ),
                },
            },
            "required": ["question"],
        },
    },
}
CHAT_TOOLS = CHAT_WEB_TOOLS + CHAT_FILE_TOOLS + [CHAT_ASK_USER_TOOL]

# --- Google (Gmail, Tasks, Calendar) as normal chat tools ------------------
#
# The Google tools run in the MAIN chat as normal chat tools (see
# _chat_stream): same toolset the Gmail MCP server exposes, offered only
# to users who logged in with Google (a stored refresh token). The agent
# window keeps its Browser-tab lane (manager.run_agent_google_agent).

# One GoogleClient per signed-in email, cached so the short-lived access
# token survives across requests instead of a fresh refresh on
# every message.
_GOOGLE_CLIENTS: dict[str, GoogleClient] = {}


def _google_env_config():
    """The app-level Google OAuth client, or None when TAUT has no
    google_client_id / google_client_secret configured (Google login and
    tools stay hidden)."""
    client_id = (os.getenv("google_client_id") or "").strip()
    client_secret = (os.getenv("google_client_secret") or "").strip()
    if not client_id or not client_secret:
        return None
    return client_id, client_secret


def _google_client_for(email: str, login_provider: str | None) -> GoogleClient | None:
    """The signed-in user's Google client, or None when this session did
    not sign in with Google (or the connection is not configured).

    login_provider is how the current session signed in. Only "google"
    reaches the stored connection: a GitHub (or GitHub App) login never
    gets the Gmail / Tasks / Calendar tools, even when its email matches
    a connected Google account — and a session from before the provider
    was tracked fails closed too."""
    if login_provider != "google":
        return None
    config = _google_env_config()
    if config is None:
        return None
    try:
        result = (
            sup.table("taut_google_accounts")
            .select("refresh_token")
            .eq("email", email)
            .limit(1)
            .execute()
        )
    except Exception:
        # The table may not exist yet; Google tools simply stay hidden.
        return None
    rows = getattr(result, "data", None) or []
    refresh_token = (
        rows[0].get("refresh_token")
        if rows and isinstance(rows[0], dict)
        else None
    )
    if not refresh_token:
        return None
    cached = _GOOGLE_CLIENTS.get(email)
    if cached is not None and cached.refresh_token == refresh_token:
        return cached
    client = GoogleClient(
        config[0], config[1], refresh_token, account_email=email
    )
    _GOOGLE_CLIENTS[email] = client
    return client

# Chat files live in temporary memory: an LRU of chats, each holding a
# small ordered map of path -> content. Nothing is persisted and a server
# restart clears them, which the frontend states in its Files tab.
CHAT_FILE_MAX_PER_FILE = 100_000
CHAT_FILE_MAX_TOTAL = 1_000_000
CHAT_FILE_STORE_MAX_CHATS = 100
_CHAT_FILES: OrderedDict[str, OrderedDict[str, str]] = OrderedDict()
# Generated pictures (an MCP image tool, for example) are saved as real
# image files — bytes, not truncated text — under images/… in the same
# chat workspace, so they appear in the Files tab and download like any
# other built file. They live in their own capped LRU map next to the
# text files (uploads stay text-only, so this store is the only place
# binary image data can enter the workspace).
CHAT_IMAGE_MAX_PER_IMAGE = 5_000_000
CHAT_IMAGE_MAX_TOTAL = 30_000_000
_CHAT_IMAGE_FILES: OrderedDict[str, OrderedDict[str, bytes]] = OrderedDict()
# Generated videos (an MCP video tool, for example) get the same
# treatment as pictures but their own store and bigger caps: a rendered
# MP4 clip is dozens of megabytes, so the per-video and per-chat caps
# are sized for a few long clips, and the Files tab lists them with the
# rest of the workspace.
CHAT_VIDEO_MAX_PER_VIDEO = 60_000_000
CHAT_VIDEO_MAX_TOTAL = 180_000_000
_CHAT_VIDEO_FILES: OrderedDict[str, OrderedDict[str, bytes]] = OrderedDict()
# Per-chat random tokens that unlock /chat_preview/{chat_id}/{token}/...:
# the preview iframe renders generated HTML in a sandboxed (opaque) origin,
# so its subresource requests cannot carry the session cookie. The token
# in the URL path replaces the cookie for those loads. Evicted with the
# chat's files.
_CHAT_PREVIEW_TOKENS: dict[str, str] = {}


def chat_preview_token(chat_id: str) -> str:
    """Return (creating if needed) the chat's preview token."""
    token = _CHAT_PREVIEW_TOKENS.get(chat_id)
    if token is None:
        token = secrets.token_urlsafe(24)
        _CHAT_PREVIEW_TOKENS[chat_id] = token
    return token


def _chat_file_map(chat_id: str) -> "OrderedDict[str, str]":
    """Return the chat's file map, refreshing its LRU position."""
    files = _CHAT_FILES.get(chat_id)
    if files is None:
        files = OrderedDict()
        _CHAT_FILES[chat_id] = files
    else:
        _CHAT_FILES.move_to_end(chat_id)
    while len(_CHAT_FILES) > CHAT_FILE_STORE_MAX_CHATS:
        evicted, _ = _CHAT_FILES.popitem(last=False)
        _CHAT_PREVIEW_TOKENS.pop(evicted, None)
        _CHAT_IMAGE_FILES.pop(evicted, None)
        _CHAT_VIDEO_FILES.pop(evicted, None)
    return files


# --- Generated images: the chat's image workspace --------------------------

# The mime types an image file may carry, mapped to the extension its
# saved path uses.
_IMAGE_MIME_EXT = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "image/svg+xml": "svg",
    "image/bmp": "bmp",
    "image/avif": "avif",
}

# The mime types a generated video may carry, mapped to the extension
# its saved path uses (mp4 and webm play everywhere; the rest download).
_VIDEO_MIME_EXT = {
    "video/mp4": "mp4",
    "video/webm": "webm",
    "video/quicktime": "mov",
    "video/x-m4v": "m4v",
    "video/x-matroska": "mkv",
    "video/x-msvideo": "avi",
    "video/ogg": "ogv",
}


def _chat_image_map(chat_id: str) -> "OrderedDict[str, bytes]":
    """The chat's image map (path -> bytes), LRU-refreshed like the
    text files and evicted under the same chat cap."""
    images = _CHAT_IMAGE_FILES.get(chat_id)
    if images is None:
        images = OrderedDict()
        _CHAT_IMAGE_FILES[chat_id] = images
    else:
        _CHAT_IMAGE_FILES.move_to_end(chat_id)
    while len(_CHAT_IMAGE_FILES) > CHAT_FILE_STORE_MAX_CHATS:
        evicted, _ = _CHAT_IMAGE_FILES.popitem(last=False)
        _CHAT_FILES.pop(evicted, None)
        _CHAT_PREVIEW_TOKENS.pop(evicted, None)
        _CHAT_VIDEO_FILES.pop(evicted, None)
    return images


def _chat_video_map(chat_id: str) -> "OrderedDict[str, bytes]":
    """The chat's video map (path -> bytes), LRU-refreshed and evicted
    with the other chat stores."""
    videos = _CHAT_VIDEO_FILES.get(chat_id)
    if videos is None:
        videos = OrderedDict()
        _CHAT_VIDEO_FILES[chat_id] = videos
    else:
        _CHAT_VIDEO_FILES.move_to_end(chat_id)
    while len(_CHAT_VIDEO_FILES) > CHAT_FILE_STORE_MAX_CHATS:
        evicted, _ = _CHAT_VIDEO_FILES.popitem(last=False)
        _CHAT_FILES.pop(evicted, None)
        _CHAT_IMAGE_FILES.pop(evicted, None)
        _CHAT_PREVIEW_TOKENS.pop(evicted, None)
    return videos


def _store_chat_image(chat_id: str, path: str, data: bytes) -> None:
    """Save one image's bytes in the chat's image map, honoring the
    per-image and per-chat byte caps (oldest images drop off first)."""
    if not data or len(data) > CHAT_IMAGE_MAX_PER_IMAGE:
        raise ValueError("Image exceeds the chat's image size limit")
    images = _chat_image_map(chat_id)
    images.pop(path, None)
    while (
        data
        and sum(len(value) for value in images.values()) + len(data)
        > CHAT_IMAGE_MAX_TOTAL
    ):
        oldest = next(iter(images), None)
        if oldest is None:
            break
        del images[oldest]
    images[path] = data


def _store_chat_video(chat_id: str, path: str, data: bytes) -> None:
    """Save one video's bytes in the chat's video map, honoring the
    per-video and per-chat byte caps (oldest videos drop off first)."""
    if not data or len(data) > CHAT_VIDEO_MAX_PER_VIDEO:
        raise ValueError("Video exceeds the chat's video size limit")
    videos = _chat_video_map(chat_id)
    videos.pop(path, None)
    while (
        data
        and sum(len(value) for value in videos.values()) + len(data)
        > CHAT_VIDEO_MAX_TOTAL
    ):
        oldest = next(iter(videos), None)
        if oldest is None:
            break
        del videos[oldest]
    videos[path] = data


def _decode_data_video_url(source: str) -> tuple[bytes, str] | None:
    """(bytes, mime) from a data:video/...;base64,... URL, or None."""
    match = re.match(r"^data:(video/[a-zA-Z0-9.+-]+);base64,(.+)$", source.strip(), re.DOTALL)
    if not match:
        return None
    mime, blob = match.group(1).lower(), match.group(2)
    try:
        data = base64.b64decode(blob, validate=False)
    except Exception:
        return None
    if not data:
        return None
    return data, mime


async def _download_video(url: str) -> tuple[bytes, str] | None:
    """(bytes, mime) for a hosted video, or None when the download
    fails, is not a video, or is over the size cap.

    Videos are much bigger than pictures, so the download gets both a
    longer timeout and the video store's own cap.
    """
    try:
        async with httpx.AsyncClient(
            follow_redirects=True, timeout=httpx.Timeout(120.0, connect=15.0)
        ) as client:
            response = await client.get(url)
        response.raise_for_status()
    except Exception:
        return None
    mime = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
    data = response.content
    if not data or len(data) > CHAT_VIDEO_MAX_PER_VIDEO:
        return None
    if mime not in _VIDEO_MIME_EXT:
        # Some hosts answer a generic type; the URL's own extension is
        # the fallback signal that this really is a video.
        if not re.search(
            r"\.(mp4|webm|mov|m4v|mkv|avi|ogv)([?#].*)?$", url, re.IGNORECASE
        ):
            return None
        mime = "video/mp4"
    return data, mime


async def persist_chat_tool_videos(
    chat_id: str, sources: list[str]
) -> tuple[list[str], list[str]]:
    """Save the videos a tool generated as files in the chat's video
    workspace — the video twin of persist_chat_tool_images.

    Base64 data URLs are always saved (then only their local file URL
    rides the event stream — a clip is megabytes, far too big to stream
    inline) and skipped when they cannot be saved: a video that cannot
    be stored cannot be rendered either. Hosted URLs are downloaded
    when reachable; a failed download keeps the original URL, which
    the <video> element streams straight from the host. Files are named
    videos/generated-<hash>.<ext>, so the same clip twice saves once.

    Returns (renderable_sources, saved_paths).
    """
    renderable: list[str] = []
    saved_paths: list[str] = []
    for source in sources[:MAX_TOOL_VIDEOS]:
        if not isinstance(source, str) or not source.strip():
            continue
        source = source.strip()
        if source.startswith("data:"):
            decoded = _decode_data_video_url(source)
            if decoded is None:
                continue
            data, mime = decoded
        elif source.startswith(("http://", "https://")):
            decoded = await _download_video(source)
            if decoded is None:
                # The remote clip still plays from its own URL even
                # though it could not be saved as a file.
                renderable.append(source)
                continue
            data, mime = decoded
        else:
            continue
        digest = hashlib.sha1(data).hexdigest()[:10]
        extension = _VIDEO_MIME_EXT.get(mime, "mp4")
        path = f"videos/generated-{digest}.{extension}"
        try:
            _store_chat_video(chat_id, path, data)
        except ValueError:
            # Over the caps and not downloadable elsewhere: dropping it
            # is better than streaming megabytes of base64.
            continue
        if path not in saved_paths:
            saved_paths.append(path)
        renderable.append(f"/api/chat/{chat_id}/file/{path}")
    return renderable, saved_paths


def _decode_data_image_url(source: str) -> tuple[bytes, str] | None:
    """(bytes, mime) from a data:image/...;base64,... URL, or None."""
    match = re.match(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", source.strip(), re.DOTALL)
    if not match:
        return None
    mime, blob = match.group(1).lower(), match.group(2)
    try:
        data = base64.b64decode(blob, validate=False)
    except Exception:
        return None
    if not data:
        return None
    return data, mime


async def _download_image(url: str) -> tuple[bytes, str] | None:
    """(bytes, mime) for a hosted picture, or None when the download
    fails, is not an image, or is over the size cap."""
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=20) as client:
            response = await client.get(url)
        response.raise_for_status()
    except Exception:
        return None
    mime = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
    data = response.content
    if not data or len(data) > CHAT_IMAGE_MAX_PER_IMAGE:
        return None
    if mime not in _IMAGE_MIME_EXT:
        # Some hosts answer a generic type; the URL's own extension is
        # the fallback signal that this really is a picture.
        if not re.search(r"\.(png|jpe?g|webp|gif|svg|bmp|avif)([?#].*)?$", url, re.IGNORECASE):
            return None
        mime = "image/png"
    return data, mime


async def persist_chat_tool_images(
    chat_id: str, sources: list[str]
) -> tuple[list[str], list[str]]:
    """Save the pictures a tool generated as files in the chat's image
    workspace.

    Each source is either a base64 data URL (always saved) or a hosted
    picture URL (downloaded when reachable). Files are named
    images/generated-<hash>.<ext>, so the same picture twice saves once.
    Returns (renderable_sources, saved_paths): renderable sources are
    local file URLs for saved pictures (they stream, cache, and survive
    reloads) or the original URL when the download failed.
    """
    renderable: list[str] = []
    saved_paths: list[str] = []
    for source in sources:
        if not isinstance(source, str) or not source.strip():
            continue
        source = source.strip()
        if source.startswith("data:"):
            decoded = _decode_data_image_url(source)
            if decoded is None:
                renderable.append(source)
                continue
            data, mime = decoded
        elif source.startswith(("http://", "https://")):
            decoded = await _download_image(source)
            if decoded is None:
                # The remote picture stays renderable by its URL even
                # though it could not be saved as a file.
                renderable.append(source)
                continue
            data, mime = decoded
        else:
            continue
        digest = hashlib.sha1(data).hexdigest()[:10]
        extension = _IMAGE_MIME_EXT.get(mime, "png")
        path = f"images/generated-{digest}.{extension}"
        try:
            _store_chat_image(chat_id, path, data)
        except ValueError:
            renderable.append(source)
            continue
        if path not in saved_paths:
            saved_paths.append(path)
        renderable.append(f"/api/chat/{chat_id}/file/{path}")
    return renderable, saved_paths


def chat_file_list(chat_id: str) -> list[dict]:
    """The chat's files: created/uploaded text files plus the generated
    pictures (images/…) and videos (videos/…) — the Files tab lists
    all three together."""
    files = _CHAT_FILES.get(chat_id) or {}
    images = _CHAT_IMAGE_FILES.get(chat_id) or {}
    videos = _CHAT_VIDEO_FILES.get(chat_id) or {}
    listed = [
        {"path": path, "bytes": len(content)}
        for path, content in files.items()
    ]
    listed.extend(
        {"path": path, "bytes": len(content)}
        for path, content in images.items()
    )
    listed.extend(
        {"path": path, "bytes": len(content)}
        for path, content in videos.items()
    )
    return listed


def _chat_file_path(path: str) -> str:
    """Normalize and validate a chat file path; ValueError on bad input."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("File path must be a non-empty string")
    normalized = path.strip().replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(
            "File paths must be simple relative paths without '..'"
        )
    if len(parts) > 8:
        raise ValueError("File paths may be at most 8 folders deep")
    return "/".join(parts)


def _store_chat_file(chat_id: str, path: str, content: str) -> None:
    files = _chat_file_map(chat_id)
    if len(content) > CHAT_FILE_MAX_PER_FILE:
        raise ValueError(
            f"File content exceeds the {CHAT_FILE_MAX_PER_FILE} character "
            "chat file limit"
        )
    files.pop(path, None)
    while (
        content
        and sum(len(value) for value in files.values()) + len(content)
        > CHAT_FILE_MAX_TOTAL
    ):
        oldest = next(iter(files), None)
        if oldest is None:
            break
        del files[oldest]
    files[path] = content


def _chat_tool_argument(arguments: dict, key: str, allow_empty: bool = False) -> str:
    if key not in arguments:
        raise ValueError(f"Missing required argument: {key}")
    value = arguments[key]
    if not isinstance(value, str):
        raise ValueError(f"Argument {key} must be a string")
    if not allow_empty and not value:
        raise ValueError(f"Argument {key} cannot be empty")
    return value


def _chat_tool_read_file(chat_id: str, arguments: dict) -> dict:
    """Read one file from the chat workspace (uploaded or created).

    The content is capped to what one tool message can carry, so huge
    uploads come back truncated rather than blowing up the prompt."""
    path = _chat_file_path(_chat_tool_argument(arguments, "path"))
    content = (_CHAT_FILES.get(chat_id) or {}).get(path)
    if content is None:
        raise ValueError(
            f"File '{path}' is not in the chat workspace; check the "
            "listed file paths and try again"
        )
    cap = 8000
    if len(content) > cap:
        content = content[:cap] + f"\n… (truncated; file '{path}' is longer)"
    return {"path": path, "content": content}


def _chat_tool_create_file(chat_id: str, arguments: dict) -> dict:
    path = _chat_file_path(_chat_tool_argument(arguments, "path"))
    content = _chat_tool_argument(arguments, "content", allow_empty=True)
    _store_chat_file(chat_id, path, content)
    return {"path": path, "bytes": len(content), "created": True}


def _chat_tool_edit_file(chat_id: str, arguments: dict) -> dict:
    path = _chat_file_path(_chat_tool_argument(arguments, "path"))
    old_string = _chat_tool_argument(arguments, "old_string")
    new_string = _chat_tool_argument(arguments, "new_string", allow_empty=True)
    files = _chat_file_map(chat_id)
    content = files.get(path)
    if content is None:
        raise ValueError(
            f"File '{path}' does not exist yet; call create_file first"
        )
    matches = content.count(old_string)
    if matches == 0:
        raise ValueError("old_string was not found in the file")
    if matches > 1:
        raise ValueError(
            f"old_string matches {matches} places; include more "
            "surrounding text to make it unique"
        )
    files[path] = content.replace(old_string, new_string, 1)
    return {"path": path, "updated": True}


_CHAT_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _find_hunk_position(lines: list[str], old_lines: list[str], hint: int) -> int:
    """Find where a hunk's old lines match, searching from the hint."""
    limit = len(lines) - len(old_lines)
    start = max(0, min(hint, limit))
    for offset in range(start, limit + 1):
        if lines[offset:offset + len(old_lines)] == old_lines:
            return offset
    for offset in range(0, start):
        if lines[offset:offset + len(old_lines)] == old_lines:
            return offset
    raise ValueError("The patch hunk does not match the current file content")


def _apply_unified_patch(text: str, patch: str) -> tuple[str, int]:
    """Apply a unified diff patch; returns (new_text, hunks_applied).

    Raises ValueError for patches without hunks or hunks that do not
    match, so the chat model sees the reason and can retry.
    """
    lines = text.splitlines()
    patch_lines = patch.splitlines()
    index = 0
    while index < len(patch_lines) and not _CHAT_HUNK_RE.match(patch_lines[index]):
        # Skip ---/+++/diff/index headers and any preamble.
        index += 1
    if index == len(patch_lines):
        raise ValueError(
            "The patch contains no unified diff hunks (@@ ... @@)"
        )
    result = list(lines)
    shift = 0
    applied = 0
    while index < len(patch_lines):
        match = _CHAT_HUNK_RE.match(patch_lines[index])
        if match is None:
            raise ValueError(
                f"Unexpected line in the patch: {patch_lines[index][:80]}"
            )
        old_start = int(match.group(1))
        index += 1
        old_lines: list[str] = []
        new_lines: list[str] = []
        while (
            index < len(patch_lines)
            and not _CHAT_HUNK_RE.match(patch_lines[index])
        ):
            line = patch_lines[index]
            if line.startswith("\\"):
                # "\ No newline at end of file" markers carry no content.
                index += 1
                continue
            if line.startswith("+"):
                new_lines.append(line[1:])
            elif line.startswith("-"):
                old_lines.append(line[1:])
            elif line.startswith(" ") or line == "":
                old_lines.append(line[1:])
                new_lines.append(line[1:])
            else:
                raise ValueError(
                    f"Unexpected line in the patch: {line[:80]}"
                )
            index += 1
        position = _find_hunk_position(result, old_lines, old_start - 1 + shift)
        result[position:position + len(old_lines)] = new_lines
        shift += len(new_lines) - len(old_lines)
        applied += 1
    new_text = "\n".join(result)
    if result and (text.endswith("\n") or text == ""):
        new_text += "\n"
    return new_text, applied


def _chat_tool_patch_file(chat_id: str, arguments: dict) -> dict:
    path = _chat_file_path(_chat_tool_argument(arguments, "path"))
    patch = _chat_tool_argument(arguments, "patch")
    files = _chat_file_map(chat_id)
    content = files.get(path)
    if content is None:
        raise ValueError(
            f"File '{path}' does not exist yet; call create_file first"
        )
    new_content, hunks = _apply_unified_patch(content, patch)
    _store_chat_file(chat_id, path, new_content)
    return {"path": path, "updated": True, "hunks_applied": hunks}


async def run_chat_tool(
    chat_id: str,
    name: str,
    arguments: dict,
):
    """Run one chat tool call; raises ValueError for unknown tools.

    The web and file tools run here; the Google tools (Gmail, Tasks,
    Calendar) are dispatched earlier, through the chat Google toolset
    (agents.chat_google_agent.execute_chat_google_tool).
    """
    if name == "web_search":
        from taut_mcp.server.tools.web import search_web

        return await search_web(
            arguments["query"],
            max_results=arguments.get("max_results", 5),
        )
    if name == "web_read":
        from taut_mcp.server.tools.web import read_webpage

        return await read_webpage(
            arguments["url"],
            max_chars=arguments.get("max_chars", 8000),
        )
    if name == "create_file":
        return _chat_tool_create_file(chat_id, arguments)
    if name == "edit_file":
        return _chat_tool_edit_file(chat_id, arguments)
    if name == "patch_file":
        return _chat_tool_patch_file(chat_id, arguments)
    if name == "read_file":
        return _chat_tool_read_file(chat_id, arguments)
    raise ValueError(f"Unknown chat tool: {name}")


def chat_tool_status(name: str, done: bool = False) -> str:
    """The one-line status for one chat tool: the live text while it
    runs ("Searching the web...") and the past tense once it finished
    ("Searched the web." — done=True), so the status the user sees
    flips when the event completes instead of staying live forever."""
    if name in CHAT_GOOGLE_TOOL_NAMES:
        return google_tool_status(name, done=done)
    running = {
        "web_search": "Searching the web...",
        "web_read": "Reading the webpage...",
        "create_file": "Creating file...",
        "edit_file": "Editing file...",
        "patch_file": "Patching file...",
        "read_file": "Reading the file...",
        "ask_user": "Asking you...",
    }
    finished = {
        "web_search": "Searched the web.",
        "web_read": "Read the webpage.",
        "create_file": "Created the file.",
        "edit_file": "Edited the file.",
        "patch_file": "Patched the file.",
        "read_file": "Read the file.",
        "ask_user": "Answered.",
    }
    # A connected MCP server's tool: mcp__<server>__<tool>.
    if name.startswith("mcp__"):
        short = name.rsplit("__", 1)[-1].replace("_", " ")
        return f"Running {short}..." if not done else f"Ran {short}."
    if done:
        return finished.get(name, "Finished the step.")
    return running.get(name, "Using the web...")


# Keys that make a good one-line target for a tool chip, in order.
_CHAT_ACTIVITY_TARGET_KEYS = (
    "path", "url", "query", "to", "message_id", "title", "commit_message",
)


def _chat_activity_target(name: str, arguments: dict) -> str:
    for key in _CHAT_ACTIVITY_TARGET_KEYS:
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:160]
    return ""
app = FastAPI()
# The Deepgram Voice Agent WebSocket proxy: one stream carries the
# hands-free loop (mic PCM up, spoken audio + transcripts back) with the
# DEEPGRAM_API_KEY kept server-side.
from app.voice_agent import router as voice_agent_router

app.include_router(voice_agent_router)
app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")
# The shared markdown renderer (/js/markdown.js) is loaded by the app and
# by the public share page, so a response renders identically in both.
app.mount("/js", StaticFiles(directory=FRONTEND_DIR / "js"), name="js")
# Official Google product marks (Gmail, the G, Calendar, Docs, Tasks) the
# tool cards and flow pipelines render; mounted read-only like /css and
# /js so the share page resolves them too.
app.mount("/icons", StaticFiles(directory=FRONTEND_DIR / "icons"), name="icons")


@app.on_event("startup")
async def sweep_stale_local_workspaces():
    """Drop local workspaces left behind beyond the LRU cap.

    Local workspaces are only a cache of the Supabase checkpoints, so a
    long-lived instance must not accumulate every project's workspace on
    disk; the sweep keeps the newest ones and the rest is restored from
    Supabase on each agent's next run.
    """
    agent_manager.sweep_local_workspaces()


# --- Shared Chromium browser daemon ---------------------------------------
# LAZY START (memory): the daemon boots on the first browser request —
# the browser routes and the manager call ensure_started() — never with
# the app. Render's 512MB starter ran out of memory when Chromium (whose
# RSS rivals the whole Python service combined) booted at startup and
# then idled forever; now the browser only holds that memory while it is
# actually used, and agents/browser_service.BrowserService reaps it after
# TAUT_BROWSER_IDLE_SHUTDOWN_SECONDS of idle time (no open live view, no
# calls). The live view's status pill shows "Connecting…" for the few
# seconds a cold browser takes to boot.


@app.on_event("shutdown")
async def stop_chromium_browser_daemon():
    await browser_service.stop()


def agent_event_stream(run_operation):
    async def stream_events():
        queue = asyncio.Queue()
        finished = object()

        async def emit_event(event):
            await queue.put(json.dumps(event, ensure_ascii=False))

        async def run_agent():
            try:
                await run_operation(emit_event)
            finally:
                await queue.put(finished)

        task = asyncio.create_task(run_agent())
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=12)
                except asyncio.TimeoutError:
                    yield (
                        "data: "
                        + json.dumps({"type": "heartbeat"})
                        + "\n\n"
                    )
                    continue
                if event is finished:
                    try:
                        await task
                    except (
                        AgentWorkflowError,
                        WorkspaceStorageError,
                        APIError,
                        McpError,
                        HTTPException,
                        ValueError,
                    ) as exc:
                        yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"
                    except Exception:
                        logger.exception("Agent event stream failed")
                        yield (
                            "data: "
                            + json.dumps({
                                "type": "error",
                                "message": "Agent execution failed. Check backend logs.",
                            })
                            + "\n\n"
                        )
                    break
                yield f"data: {event}\n\n"
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

SESSION_SECRET = os.getenv("SESSION_SECRET")
if not SESSION_SECRET:
    if os.getenv("RENDER"):
        raise RuntimeError("SESSION_SECRET must be configured on Render")
    SESSION_SECRET = secrets.token_urlsafe(32)


class LoginContextMiddleware:
    """Publish the session's login identity into the request context.

    The session records HOW the user signed in (``provider``: "google",
    "github", "github_app"), but deeper layers — the agent manager —
    only receive an email. This middleware runs INSIDE SessionMiddleware
    (added before it, so it sits closer to the routes) and copies the
    session's email + provider into the login context, where gates that
    demand a Google login (the Browser tab's Google apps lane resolves
    its connection from the request session) fail closed for a GitHub
    login: it never reaches the stored Gmail connection, even when its
    email matches a connected Google account. Background tasks spawned
    from a request inherit the same context."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            session = scope.get("session") or {}
            set_login_context(session.get("email"), session.get("provider"))
        await self.app(scope, receive, send)


app.add_middleware(LoginContextMiddleware)
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    max_age=60 * 60 * 24,
    https_only=os.getenv("SESSION_COOKIE_SECURE", "false").casefold() == "true",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_methods=["*"],  # Allows all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers
)

# --- Mobile-friendly OAuth return paths -------------------------------
# The mobile app opens the Google/GitHub sign-ins in the phone's system
# browser (where the device's logged-in accounts live). After the OAuth
# callback the user must land back in the mobile app — not on the desktop
# page — so every sign-in start accepts a `return` path it replays at the
# end. Only same-site relative paths are allowed: no "//host", no scheme,
# nothing outside the app.
def _safe_return_path(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    if not raw.startswith("/") or raw.startswith("//"):
        return None
    if any(ch in raw for ch in (":", "\\")):
        return None
    if len(raw) > 128:
        return None
    return raw


@app.get("/")
async def home(request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/auth")
async def auth_page(
    request: Request,
    return_to: str = Query("", alias="return"),
):
    """The sign-in page, always at one URL.

    The mobile app's gate opens ``/auth?return=/mobile`` in the system
    browser: the phone's Google/GitHub accounts are right there in that
    browser, so the sign-in shows them instead of a fresh email form.
    If this browser is already signed in, skip straight to the return
    page — usually the mobile app.
    """
    if request.session.get("email"):
        return RedirectResponse(_safe_return_path(return_to) or "/")
    return FileResponse(FRONTEND_DIR / "auth.html")

# The embedded home page: index.html shows it in an iframe and listens for
# its postMessage({taut: "chat"|"agent", prompt}) so the New Chat, New
# Agent and example buttons start real chats and agents in the app.
@app.get("/home")
@app.get("/home.html")
async def home_page(request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "home.html")


# The tool-renderer design reference: the flow pipelines, source
# stacks, mail cards, and file rows the app's tool cards follow —
# served with its real /icons logos so the demo renders exactly like
# the live cards.
@app.get("/tool-demo")
@app.get("/tool-demo.html")
async def tool_demo_page(request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "tool-demo.html")

@app.get("/dashboard")
@app.get("/dashboard.html")
async def dashboard_page(request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "dashboard.html")

@app.get("/byok")
@app.get("/byok.html")
async def byok_page(request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "byok.html")


# --- Mobile app (PWA) ---------------------------------------------------
# The installable mobile client: same session, same APIs, phone UI.
# Served from the same origin as the API so the session cookie and the
# Google/GitHub sign-in redirects keep working exactly as on desktop.
@app.get("/mobile")
@app.get("/mobile.html")
async def mobile_app(request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "mobile.html")


MOBILE_MANIFEST = {
    "name": "TAUT",
    "short_name": "TAUT",
    "description": "TAUT mobile — chats, agents, MCP and voice commands.",
    "start_url": "/mobile",
    "scope": "/",
    "display": "standalone",
    "orientation": "portrait",
    "background_color": "#000000",
    "theme_color": "#000000",
    "icons": [
        {
            "src": "/icons/mobile-icon-192.png",
            "sizes": "192x192",
            "type": "image/png",
            "purpose": "any",
        },
        {
            "src": "/icons/mobile-icon-512.png",
            "sizes": "512x512",
            "type": "image/png",
            "purpose": "any",
        },
        {
            "src": "/icons/mobile-icon-512.png",
            "sizes": "512x512",
            "type": "image/png",
            "purpose": "maskable",
        },
    ],
}

# A pass-through service worker: enough for the install prompt, and it
# never caches, so streaming responses and API calls always hit the
# network (a stale cached shell would be worse than no cache at all).
MOBILE_SW_JS = """// TAUT mobile service worker: pass-through, no caching.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});
self.addEventListener("fetch", (event) => {
  event.respondWith(fetch(event.request));
});
"""


@app.get("/mobile-manifest.json")
def mobile_manifest():
    return JSONResponse(
        MOBILE_MANIFEST,
        media_type="application/manifest+json",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/mobile-sw.js")
def mobile_service_worker():
    return Response(
        MOBILE_SW_JS,
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/byok")
def get_byok(request: Request):
    """The user's saved BYOK providers (their own page, their own keys)."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    providers = _load_user_providers(email)
    return {
        "providers": providers,
        "active": bool(providers),
        "summary": _byok_summary(providers),
        "max_providers": MAX_BYOK_PROVIDERS,
        "max_keys_per_provider": MAX_BYOK_KEYS_PER_PROVIDER,
        "context_window_tokens": AGENT_CONTEXT_WINDOW_TOKENS,
    }

@app.post("/api/byok")
async def save_byok(req: ByokSettingsRequest, request: Request):
    """Save the user's BYOK providers; every request from now on runs
    on this load-balanced pool instead of TAUT's own key."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    providers = normalize_byok_providers(
        [provider.model_dump() for provider in req.providers]
    )
    if providers is None:
        raise HTTPException(
            status_code=422,
            detail="Each provider needs a base url, a model name, and at "
                   "least one api key.",
        )
    try:
        _save_user_providers(email, providers)
    except Exception as exc:
        logger.exception("Could not save BYOK providers")
        raise HTTPException(
            status_code=500, detail="Could not save your providers"
        ) from exc
    _invalidate_user_llm(email)
    return {
        "providers": providers,
        "active": True,
        "summary": _byok_summary(providers),
    }

@app.delete("/api/byok")
def clear_byok(request: Request):
    """Forget the saved providers; TAUT's own key runs everything again."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        _clear_user_providers(email)
    except Exception as exc:
        logger.exception("Could not clear BYOK providers")
        raise HTTPException(
            status_code=500, detail="Could not clear your providers"
        ) from exc
    _invalidate_user_llm(email)
    return {
        "providers": [],
        "active": False,
        "summary": _byok_summary([]),
    }

@app.get("/ping")
async def ping():
    return {"status": "ok"}


@app.get("/api/token_count")
def token_count(request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    response = (
        sup.table("taut_projects")
        .select("active_tokens")
        .eq("email", email)
        .execute()
    )
    token_total = sum(
        int(row.get("active_tokens") or 0)
        for row in response.data or []
        if isinstance(row, dict)
    )
    return {"token_count": token_total}


async def _chat_stream(
    req, email, client, byok=False, login_provider=None, google_client=None
):
    """The shared chat stream behind /chat: one system prompt, one tool
    loop, one saved history — whichever LLM client the caller resolved
    (TAUT's own or the user's saved BYOK pool) serves the completions.

    The main chat runs the web and file tools for everyone and adds the
    Google tools (Gmail, Tasks, Calendar) as normal chat tools when the
    caller resolved a Google client for this Google-login session.
    """
    chat_result = (
        sup.table("taut_chats")
        .select("chat_id, chat_name, role, content")
        .eq("chat_id", req.chat_id)
        .eq("email", email)
        .eq("role", "user")
        .limit(1)
        .execute()
    )
    if not chat_result.data:
        raise HTTPException(status_code=404, detail="Chat not found")

    chat_row = chat_result.data[0]
    # The system prompt steers the model between the modes: call the web
    # or file tools when it wants them, otherwise just answer normally.
    # It is injected fresh on every request and the persistence filter
    # below keeps it out of the saved chat history.
    # The Google plugin stays attached whenever Google login is
    # configured on this TAUT deployment — not only for sessions that
    # signed in with Google. Without a connection its tools answer
    # "not connected" (and the stream sends google_login_required so the
    # chat shows a Connect Google button); after the user connects,
    # their next message runs the real Gmail / Tasks / Calendar calls.
    tools = CHAT_TOOLS + (
        CHAT_GOOGLE_TOOLS
        if google_client is not None or _google_env_config() is not None
        else []
    )
    system_prompt = CHAT_SYSTEM_PROMPT + chat_google_prompt_section(
        login_provider, google_client
    )
    # The user's MCP servers (added by URL on the home page): each one's
    # tool catalog joins this request under prefixed names. A server
    # that cannot be listed right now is skipped with a note in the
    # prompt instead of failing the whole message.
    mcp_tool_map: dict[str, dict] = {}
    for server in _load_mcp_servers(email):
        try:
            catalog = await mcp_client.list_tools(
                server["url"], auth=server.get("auth")
            )
        except Exception as exc:
            logger.warning(
                "MCP server %s (%s) could not be listed: %s",
                server["name"], server["url"], exc,
            )
            system_prompt += (
                f" The MCP server '{server['name']}' is connected but "
                "unreachable right now, so its tools are not available "
                "this turn."
            )
            continue
        if not catalog:
            continue
        lines = [f" The MCP server '{server['name']}' is connected and provides these tools:"]
        for mcp_tool in catalog:
            chat_name = mcp_client.prefixed_tool_name(
                server["name"], mcp_tool["name"]
            )
            if chat_name in mcp_tool_map or chat_name in {
                tool["function"]["name"] for tool in tools
            }:
                # Two servers can slug to the same prefix (or a tool
                # name repeats): instead of silently dropping the tool,
                # take the next free variant so every tool stays usable.
                base = chat_name
                for suffix in range(2, 10):
                    candidate = f"{base[:64 - len(str(suffix))]}_{suffix}"
                    if (
                        candidate not in mcp_tool_map
                        and candidate not in {
                            tool["function"]["name"] for tool in tools
                        }
                    ):
                        chat_name = candidate
                        break
                else:
                    continue
            mcp_tool_map[chat_name] = {
                "url": server["url"],
                "tool": mcp_tool["name"],
                "server": server["name"],
                # The server's credentials ride every tool call too.
                "auth": server.get("auth"),
            }
            schema = mcp_tool["inputSchema"]
            tools.append({
                "type": "function",
                "function": {
                    "name": chat_name,
                    "description": (
                        (mcp_tool["description"] or mcp_tool["name"])
                        + f" (from the MCP server '{server['name']}')"
                    )[:600],
                    "parameters": schema,
                },
            })
            lines.append(
                f"- {chat_name} (the server's '{mcp_tool['name']}' tool)"
            )
        system_prompt += " ".join(lines)
    # Files the user uploaded (or earlier runs created) are the chat's
    # workspace: naming them here lets the model reach for read_file on
    # the uploads it was told about.
    chat_files = _CHAT_FILES.get(req.chat_id) or {}
    if chat_files:
        system_prompt += (
            " The chat file workspace already holds these files: "
            + ", ".join(chat_files)
            + ". read_file returns any one of them in full."
        )
    messages = [
        {"role": "system", "content": system_prompt},
        *chat_messages_from_row(chat_row),
        {"role": "user", "content": req.user_prompt},
    ]

    async def stream_chat():
        parts = []
        # Tool runs of this reply, saved beside it (role "tool") so a
        # reload and the public share page can render the same cards.
        tool_events: list[dict] = []
        # google_login_required is sent at most once per reply: enough
        # for the chat to show its Connect Google button.
        google_login_notified = False
        try:
            # Give the chat the agent's web and file capability: the model
            # may call web_search / web_read / create_file / edit_file /
            # patch_file before it answers, over a small capped tool loop
            # (a plain chat must never spin forever).
            for _round in range(CHAT_WEB_TOOL_ROUNDS + 1):
                stream = await client.create_completion(
                    model=client.model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    reasoning_effort=req.effort,
                    stream=True,
                )
                round_content = []
                tool_calls_by_index = {}
                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        text = delta.content
                        parts.append(text)
                        round_content.append(text)
                        yield f"data: {json.dumps({'type': 'delta', 'text': text}, ensure_ascii=False)}\n\n"
                    for call_delta in delta.tool_calls or []:
                        call = tool_calls_by_index.setdefault(
                            call_delta.index,
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if call_delta.id:
                            call["id"] = call_delta.id
                        if call_delta.function and call_delta.function.name:
                            call["function"]["name"] += call_delta.function.name
                        if call_delta.function and call_delta.function.arguments:
                            call["function"]["arguments"] += call_delta.function.arguments

                tool_calls = [
                    call for _, call in sorted(tool_calls_by_index.items())
                ]
                messages.append({
                    "role": "assistant",
                    "content": "".join(round_content) or None,
                    **({"tool_calls": tool_calls} if tool_calls else {}),
                })
                if not tool_calls:
                    break

                for call in tool_calls:
                    name = call["function"]["name"]
                    yield f"data: {json.dumps({'type': 'status', 'text': chat_tool_status(name)}, ensure_ascii=False)}\n\n"
                    arguments: dict | None = None
                    activity = {
                        "type": "tool_activity",
                        "activity_id": f"chat:{len(tool_events) + 1}",
                        "name": name,
                        "target": "",
                        "status": "running",
                    }
                    try:
                        arguments = json.loads(call["function"]["arguments"])
                        if not isinstance(arguments, dict):
                            raise ValueError("Tool arguments must be a JSON object")
                    except Exception:
                        arguments = None
                    if isinstance(arguments, dict):
                        args_summary = summarize_tool_args(name, arguments)
                        if args_summary:
                            activity["args"] = args_summary
                        activity["target"] = _chat_activity_target(name, arguments)
                    yield f"data: {json.dumps(activity, ensure_ascii=False)}\n\n"
                    if name == "ask_user":
                        # The model found the request unclear: the run
                        # suspends while the chat shows the question
                        # card, and the user's POSTed answer returns as
                        # the tool result.
                        question, options = ask_user_registry.parse_question(
                            arguments if isinstance(arguments, dict) else {}
                        )
                        if not question:
                            result = {
                                "error": (
                                    "ask_user needs a question; ask one "
                                    "clear question or answer normally"
                                )
                            }
                            yield f"data: {json.dumps({**activity, 'status': 'error'}, ensure_ascii=False)}\n\n"
                            messages.append({
                                "role": "tool",
                                "tool_call_id": call["id"],
                                "content": json.dumps(result, ensure_ascii=False)[:8000],
                            })
                            tool_events.append({
                                "role": "tool",
                                "name": name,
                                "status": "error",
                                "created_at": datetime.now(timezone.utc).isoformat(),
                            })
                            continue
                        yield f"data: {json.dumps({'type': 'ask_user', 'question': question, 'options': options}, ensure_ascii=False)}\n\n"
                        ask_user_registry.register(f"chat:{req.chat_id}")
                        answer = await ask_user_registry.wait_for_answer(
                            f"chat:{req.chat_id}"
                        )
                        result = (
                            {"answer": answer}
                            if answer is not None
                            else {
                                "error": (
                                    "The user did not answer in time; "
                                    "explain what you could not do and "
                                    "what you need to continue"
                                )
                            }
                        )
                    if (
                        name in CHAT_GOOGLE_TOOL_NAMES
                        and google_client is None
                        and not google_login_notified
                    ):
                        # The Google plugin ran without a connection: the
                        # chat shows a Connect Google button that opens
                        # the Google sign-in tab, which returns to TAUT
                        # logged in with Google.
                        google_login_notified = True
                        yield f"data: {json.dumps({'type': 'google_login_required'})}\n\n"
                    try:
                        if arguments is None:
                            raise ValueError(
                                "Tool arguments must be a JSON object"
                            )
                        if name == "ask_user":
                            pass  # Handled above: the awaited answer.
                        elif name in mcp_tool_map:
                            # One of the user's connected MCP servers'
                            # tools, called through the MCP client.
                            entry = mcp_tool_map[name]
                            mcp_result = await mcp_client.call_tool(
                                entry["url"], entry["tool"], arguments or {},
                                auth=entry.get("auth"),
                            )
                            if mcp_result["is_error"]:
                                result = {
                                    "error": mcp_result["text"]
                                    or "The MCP tool reported an error"
                                }
                            else:
                                # Image-only results are common for
                                # picture-generation tools: no text, no
                                # structured payload — just image content
                                # items. The images must survive here or
                                # the chat would never show them (and the
                                # model would be told the tool returned
                                # nothing, which reads as a failure).
                                result = {}
                                if mcp_result["text"]:
                                    result["text"] = mcp_result["text"]
                                if mcp_result.get("structured"):
                                    result["structured"] = mcp_result[
                                        "structured"
                                    ]
                                # Generated pictures the MCP tool
                                # returned ride the activity event (and
                                # the saved history) so the chat and the
                                # Files tab render them inline.
                                if mcp_result.get("images"):
                                    result["images"] = mcp_result["images"]
                                # Generated videos the same way.
                                if mcp_result.get("videos"):
                                    result["videos"] = mcp_result["videos"]
                                if not result:
                                    result = {
                                        "result": (
                                            "(the tool returned no output)"
                                        )
                                    }
                        elif name in CHAT_GOOGLE_TOOL_NAMES:
                            result = await execute_chat_google_tool(
                                name, arguments, google_client,
                                chat_images=_CHAT_IMAGE_FILES.get(
                                    req.chat_id
                                ) or {},
                            )
                        else:
                            result = await run_chat_tool(
                                req.chat_id, name, arguments,
                            )
                    except Exception as exc:
                        result = {"error": str(exc) or "The tool failed"}
                    # Generated pictures (an MCP image tool, for example)
                    # are extracted before anything else: they are saved
                    # as files in the chat's workspace (so the Files tab
                    # lists them), the event and the saved history carry
                    # their local URLs, and the model does not see the
                    # payloads at all.
                    tool_images = extract_tool_images(result)
                    saved_image_paths: list[str] = []
                    if tool_images:
                        try:
                            tool_images, saved_image_paths = (
                                await persist_chat_tool_images(
                                    req.chat_id, tool_images
                                )
                            )
                        except Exception:
                            logger.exception(
                                "Could not save the generated images for "
                                "chat %s", req.chat_id,
                            )
                    # Generated videos get the same treatment with their
                    # own store: base64 clips become local file URLs (the
                    # event never streams megabytes), hosted ones are
                    # downloaded into the Files tab when reachable.
                    tool_videos = extract_tool_videos(result)
                    saved_video_paths: list[str] = []
                    if tool_videos:
                        try:
                            tool_videos, saved_video_paths = (
                                await persist_chat_tool_videos(
                                    req.chat_id, tool_videos
                                )
                            )
                        except Exception:
                            logger.exception(
                                "Could not save the generated videos for "
                                "chat %s", req.chat_id,
                            )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call["id"],
                        # The model never sees the image or video payloads
                        # (generated media is megabytes of base64 that
                        # would only blow the size cap and corrupt the
                        # run) — it gets a note that they exist, where
                        # they were saved, and that they are displayed.
                        "content": json.dumps(
                            result_for_model(
                                result, tool_images or [],
                                saved_image_paths,
                                tool_videos or [], saved_video_paths,
                            ),
                            ensure_ascii=False,
                        )[:8000],
                    })
                    failed = isinstance(result, dict) and "error" in result
                    detail = (
                        summarize_tool_result(name, result) if not failed else None
                    )
                    # The finished activity rides the same event shape as
                    # the agent window's tool_activity stream, so one set
                    # of card renderers covers both.
                    finished = {
                        **activity,
                        "status": "error" if failed else "completed",
                    }
                    if detail:
                        finished["result"] = detail
                    # Generated pictures (an MCP image tool, for example)
                    # render right in the chat card.
                    if tool_images:
                        finished["images"] = tool_images
                    # Generated videos too — their player card.
                    if tool_videos:
                        finished["videos"] = tool_videos
                    yield f"data: {json.dumps(finished, ensure_ascii=False)}\n\n"
                    if not failed:
                        # The live status line flips to its past tense
                        # once the tool finished ("Searching the web..."
                        # becomes "Searched the web."), so a completed
                        # event never keeps showing as still running.
                        yield f"data: {json.dumps({'type': 'status', 'text': chat_tool_status(name, done=True), 'done': True}, ensure_ascii=False)}\n\n"
                    saved_event = {
                        "role": "tool",
                        "name": name,
                        "status": "error" if failed else "completed",
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                    if "args" in activity:
                        saved_event["args"] = activity["args"]
                    if detail:
                        saved_event["result"] = detail
                    if tool_images:
                        saved_event["images"] = tool_images
                    if tool_videos:
                        saved_event["videos"] = tool_videos
                    tool_events.append(saved_event)
                    if (
                        name in CHAT_FILE_TOOL_NAMES
                        or saved_image_paths
                        or saved_video_paths
                    ) and not failed:
                        # Deliver the fresh file list (with the preview
                        # token) so the frontend can offer downloads, list
                        # a just-generated picture or video in the Files
                        # tab, and point the Browser tab at new HTML while
                        # the chat is still streaming.
                        yield f"data: {json.dumps({'type': 'files', 'files': chat_file_list(req.chat_id), 'preview_token': chat_preview_token(req.chat_id)}, ensure_ascii=False)}\n\n"

            response_text = "".join(parts)
            # The image panels the side worker saved beside earlier
            # messages must survive this rewrite of the row: re-read it
            # (a panel can land while this reply streams) and splice
            # each saved panel back right after its own message.
            try:
                fresh = (
                    sup.table("taut_chats")
                    .select("content")
                    .eq("chat_id", req.chat_id)
                    .eq("email", email)
                    .eq("role", "user")
                    .limit(1)
                    .execute()
                )
                saved_entries = (
                    chat_row_entries(fresh.data[0])
                    if getattr(fresh, "data", None)
                    else chat_row_entries(chat_row)
                )
            except Exception:
                saved_entries = chat_row_entries(chat_row)
            panels_by_user: dict[int, dict] = {}
            times_by_user: dict[int, str] = {}
            times_by_reply: dict[int, str] = {}
            user_index = 0
            reply_index = 0
            for entry in saved_entries:
                if entry["role"] == "user":
                    user_index += 1
                    times_by_user[user_index] = entry.get("created_at") or ""
                elif entry["role"] == "assistant":
                    reply_index += 1
                    times_by_reply[reply_index] = entry.get("created_at") or ""
                elif entry["role"] == "image":
                    panels_by_user[user_index] = entry
            persisted = []
            seen_users = 0
            seen_replies = 0
            for message in messages:
                if message["role"] == "user":
                    seen_users += 1
                    if not message.get("content"):
                        continue
                    persisted.append({
                        "role": "user",
                        "content": message["content"],
                        # The old prompts keep the time they were saved;
                        # the fresh one gets stamped now.
                        "created_at": (
                            times_by_user.get(seen_users)
                            or datetime.now(timezone.utc).isoformat()
                        ),
                    })
                    panel_entry = panels_by_user.get(seen_users)
                    if panel_entry is not None:
                        persisted.append(panel_entry)
                elif (
                    message["role"] == "assistant"
                    and message.get("content")
                ):
                    seen_replies += 1
                    persisted.append({
                        "role": "assistant",
                        "content": message["content"],
                        "created_at": (
                            times_by_reply.get(seen_replies)
                            or datetime.now(timezone.utc).isoformat()
                        ),
                    })
            # The tool cards of this reply slot in right after the
            # prompt they belong to, so a reload (and the share page)
            # shows sources, mails and files in the same order.
            if tool_events:
                insert_at = 0
                for index, entry in enumerate(persisted):
                    if entry.get("role") == "user":
                        insert_at = index + 1
                persisted[insert_at:insert_at] = tool_events
            # The reply that just finished is the last assistant entry;
            # its fresh save time rides the complete event so the live
            # page stamps the bubble with the database value, not a
            # client clock.
            reply_created_at = ""
            for entry in reversed(persisted):
                if entry["role"] == "assistant":
                    reply_created_at = entry["created_at"]
                    break
            sup.table("taut_chats").update({
                "content": json.dumps(persisted, ensure_ascii=False),
            # role="user": the chat's Browser-tab lane (role="browser")
            # keeps its own history in the same table and must not be
            # clobbered by a main-chat reply.
            }).eq("chat_id", req.chat_id).eq("email", email).eq(
                "role", "user"
            ).execute()
            yield f"data: {json.dumps({'type': 'complete', 'created_at': reply_created_at}, ensure_ascii=False)}\n\n"
        except asyncio.CancelledError:
            raise
        except APIError as exc:
            logger.exception("Chat response stream failed")
            message = "The response could not be completed. Please try again."
            if byok:
                # The user typed their own key / base url / model, so a
                # provider rejection is theirs to fix — tell them what the
                # provider actually said.
                message = (
                    "Your LLM provider rejected the request "
                    f"({' '.join(str(exc).split())[:300]}). "
                    "Check your api key, base url, and model."
                )
            yield f"data: {json.dumps({'type': 'error', 'message': message}, ensure_ascii=False)}\n\n"
        except Exception:
            logger.exception("Chat response stream failed")
            yield f"data: {json.dumps({'type': 'error', 'message': 'The response could not be completed. Please try again.'})}\n\n"

    return StreamingResponse(
        stream_chat(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/chat")
async def get_response(req: ChatRequest, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.user_prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    # Saved BYOK providers run the chat on the user's own load-balanced
    # pool; without them TAUT's own configured key does.
    client, _manager = _user_llm_lane(email)
    login_provider = request.session.get("provider")
    # Google tools join the main chat as normal tools for Google logins
    # with a stored connection; everyone else gets the graceful
    # fallback line in the system prompt.
    google_client = _google_client_for(email, login_provider)
    return await _chat_stream(
        req, email, client, byok=client is not llm,
        login_provider=login_provider,
        google_client=google_client,
    )

@app.post("/api/create_chat")
def create_chat(req: CreateCHAT, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")

    response = sup.table("taut_chats").insert({
        "chat_id": req.id,
        "chat_name": "New Chat",
        "role": "user",
        "content": "",
        "email": email,
    }).execute()
    return {"Status" : response}
@app.get("/api/load_chats")
def load_chats(request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")

    response = (
        sup.table("taut_chats")
        .select("chat_id", "chat_name")
        .eq("email", email)
        .eq("role", "user")
        .execute()
    )
    chat_data=[]
    seen = set()
    for row in response.data:
        cid = row["chat_id"]
        if cid not in seen:
            seen.add(cid)
            chat_data.append(
                {
                    "chat_id" : cid,
                    "chat_name" : row["chat_name"] or "New Chat"
                }
            )
    return {"chat_data" :chat_data}
@app.get("/api/get_chat/{chat_id}")
def get_chat(chat_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")

    response = (
        sup.table("taut_chats")
        .select("role, content")
        .eq("chat_id", chat_id)
        .eq("email", email)
        .eq("role", "user")
        .limit(1)
        .execute()
    )
    if not response.data:
        raise HTTPException(status_code=404, detail="Chat not found")
    # chat_row_entries (not chat_messages_from_row): the image panels
    # saved beside the replies are part of the history the reload
    # renders; the LLM gets only the user/assistant messages.
    return {"messages": chat_row_entries(response.data[0])}

@app.get("/chat/{chat_id}")
async def chat_page(chat_id: str, request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "index.html")


def _chat_owned_by(chat_id: str, email: str) -> bool:
    result = (
        sup.table("taut_chats")
        .select("chat_id")
        .eq("chat_id", chat_id)
        .eq("email", email)
        .limit(1)
        .execute()
    )
    return bool(result.data)


# --- Shared chats: a public read-only view of one chat or agent ---------
# Sharing works through a row in taut_share_chats: the owner clicks
# Share, create_share_chat() upserts a record (the chat uuid doubles as
# the unguessable share token), and /share/{chat_id} then shows the
# conversation to ANY visitor without a login — read-only: no composer,
# no editing, nothing that writes. The API surface the share page uses
# (/api/share/...) checks the share record, never the visitor's session.

SHARE_TABLE = "taut_share_chats"


def create_share_chat(chat_id: str, kind: str, email: str, username: str):
    """Create (or refresh) the public share record for a chat or agent.

    The row is keyed by chat_id + kind, so sharing again just refreshes
    the username — the link stays stable and keeps working.
    """
    payload = {
        "chat_id": chat_id,
        "kind": kind,
        "email": email,
        "username": username,
    }
    sup.table(SHARE_TABLE).upsert(
        payload, on_conflict="chat_id,kind"
    ).execute()
    return payload


def _share_record(chat_id: str) -> dict | None:
    result = (
        sup.table(SHARE_TABLE)
        .select("chat_id, kind, email, username")
        .eq("chat_id", chat_id)
        .limit(1)
        .execute()
    )
    rows = getattr(result, "data", None) or []
    return rows[0] if rows else None


@app.post("/api/share/{chat_id}")
def share_chat(chat_id: str, request: Request):
    """Make one of the user's chats or agents publicly shareable.

    Only the owner can flip this on: the chat row (taut_chats) or the
    agent project (taut_projects) must sit under the signed-in email.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    kind = None
    chat_result = (
        sup.table("taut_chats")
        .select("chat_id")
        .eq("chat_id", chat_id)
        .eq("email", email)
        .eq("role", "user")
        .limit(1)
        .execute()
    )
    if getattr(chat_result, "data", None):
        kind = "chat"
    else:
        agent_result = (
            sup.table("taut_projects")
            .select("id")
            .eq("id", chat_id)
            .eq("email", email)
            .limit(1)
            .execute()
        )
        if getattr(agent_result, "data", None):
            kind = "agent"
    if kind is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    username = request.session.get("user") or email
    try:
        create_share_chat(chat_id, kind, email, username)
    except Exception:
        logger.exception("Could not create the share record")
        raise HTTPException(
            status_code=502,
            detail=(
                "Could not create the share link: the "
                "taut_share_chats table is missing or blocked in "
                "Supabase. Create it as the README describes, then "
                "try again."
            ),
        )
    return {"share_url": f"/share/{chat_id}", "kind": kind}


@app.get("/api/share/{chat_id}")
async def get_shared_chat(chat_id: str):
    """The public share payload: username, title, every request and
    response (with the saved times and image panels) — and for an
    agent, the read-only file list of its workspace.

    No login: the share record is the only gate.
    """
    share = _share_record(chat_id)
    if not share:
        raise HTTPException(status_code=404, detail="This chat is not shared")
    owner = share["email"]
    username = share.get("username") or owner
    if share.get("kind") == "agent":
        try:
            state = await agent_manager.get_state(chat_id, owner)
        except (AgentWorkflowError, WorkspaceStorageError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        messages = [
            message
            for message in state.get("messages") or []
            if isinstance(message, dict)
            and message.get("role") in {"user", "assistant"}
        ]
        return {
            "kind": "agent",
            "username": username,
            "title": state.get("agent_name") or "Agent",
            "messages": messages,
            "files": state.get("files") or [],
        }
    row = (
        sup.table("taut_chats")
        .select("chat_name, content")
        .eq("chat_id", chat_id)
        .eq("email", owner)
        .eq("role", "user")
        .limit(1)
        .execute()
    )
    rows = getattr(row, "data", None) or []
    if not rows:
        raise HTTPException(status_code=404, detail="This chat is not shared")
    return {
        "kind": "chat",
        "username": username,
        "title": rows[0].get("chat_name") or "Chat",
        "messages": chat_row_entries(rows[0]),
        # The files the chat built, so the share page can offer the same
        # read-only downloads the app's Files tab has.
        "files": chat_file_list(chat_id),
    }


@app.get("/api/share/{chat_id}/files/{path:path}")
async def get_shared_agent_file(chat_id: str, path: str):
    """One file from a shared agent's workspace, or one the shared chat
    built (read-only, no login)."""
    share = _share_record(chat_id)
    if not share:
        raise HTTPException(status_code=404, detail="Not found")
    if share.get("kind") == "chat":
        try:
            normalized = _chat_file_path(path)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Not found") from exc
        content = (_CHAT_FILES.get(chat_id) or {}).get(normalized)
        if content is not None:
            return Response(
                content=content,
                media_type=mimetypes.guess_type(normalized)[0]
                or "application/octet-stream",
            )
        # A picture a tool generated (images/…) shares the same way —
        # read-only, no login, served inline so it renders.
        image_bytes = (_CHAT_IMAGE_FILES.get(chat_id) or {}).get(normalized)
        if image_bytes is not None:
            return Response(
                content=image_bytes,
                media_type=mimetypes.guess_type(normalized)[0] or "image/png",
            )
        # A generated video (videos/…) plays inline as well.
        video_bytes = (_CHAT_VIDEO_FILES.get(chat_id) or {}).get(normalized)
        if video_bytes is not None:
            return Response(
                content=video_bytes,
                media_type=mimetypes.guess_type(normalized)[0] or "video/mp4",
                headers={"Accept-Ranges": "bytes"},
            )
        raise HTTPException(status_code=404, detail="Not found")
    if share.get("kind") != "agent":
        raise HTTPException(status_code=404, detail="Not found")
    try:
        content = await agent_manager.read_saved_file(
            chat_id, share["email"], path
        )
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(
        content=content,
        media_type=mimetypes.guess_type(path)[0] or "application/octet-stream",
    )


@app.get("/api/share/{chat_id}/files.zip")
async def get_shared_agent_zip(chat_id: str):
    """The whole workspace of a shared agent, or all files a shared chat
    built, as one zip (no login)."""
    share = _share_record(chat_id)
    if not share:
        raise HTTPException(status_code=404, detail="Not found")
    if share.get("kind") == "chat":
        files = _CHAT_FILES.get(chat_id) or {}
        images = _CHAT_IMAGE_FILES.get(chat_id) or {}
        videos = _CHAT_VIDEO_FILES.get(chat_id) or {}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for file_path, content in files.items():
                archive.writestr(file_path, content)
            for file_path, content in images.items():
                archive.writestr(file_path, content)
            for file_path, content in videos.items():
                archive.writestr(file_path, content)
        return Response(
            content=buffer.getvalue(),
            media_type="application/zip",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="taut-chat-{chat_id[:8]}.zip"'
                ),
            },
        )
    if share.get("kind") != "agent":
        raise HTTPException(status_code=404, detail="Not found")
    try:
        archive, filename = await agent_manager.download_workspace_zip(
            chat_id, share["email"]
        )
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(
        content=archive,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(len(archive)),
        },
    )


@app.get("/share/{share_id}")
@app.get("/share")
async def share_page(share_id: str = ""):
    """The public share page: no login gate — share.html fetches
    /api/share/{share_id} and renders the conversation read-only."""
    return FileResponse(FRONTEND_DIR / "share.html")


# --- Chat window side lanes (browser agent + Google apps agent) -----------
# The chat's Browser tab talks to the same browser agent lane the agent
# window has, but chat-scoped: its conversation is persisted in taut_chats
# under the SAME chat uuid with role='browser' (not 'user'), so the table
# keeps one row per chat per lane and the main chat queries above stay
# untouched (they read only the role='user' row). The Google apps lane
# stores its conversation the same way with role='google'.

def _chat_lane_messages(content) -> list[dict]:
    """Parse one side lane row's content into chat messages."""
    if isinstance(content, list):
        messages = content
    elif isinstance(content, str) and content:
        try:
            messages = json.loads(content)
        except json.JSONDecodeError:
            return []
    else:
        return []
    if not isinstance(messages, list):
        return []
    return [
        {
            "role": message.get("role") if message.get("role") in {"user", "assistant"} else "assistant",
            "content": message.get("content") or "",
        }
        for message in messages
        if isinstance(message, dict) and message.get("content")
    ]


def _load_chat_lane_history(
    chat_id: str, email: str, role: str
) -> list[dict]:
    result = (
        sup.table("taut_chats")
        .select("content")
        .eq("chat_id", chat_id)
        .eq("email", email)
        .eq("role", role)
        .limit(1)
        .execute()
    )
    if not result.data:
        return []
    return _chat_lane_messages(result.data[0].get("content"))


def _save_chat_lane_history(
    chat_id: str, email: str, role: str, conversation: list
):
    """Insert or update the chat's side lane row (best effort)."""
    content = json.dumps(
        [
            {
                "role": message.get("role"),
                "content": message.get("content"),
            }
            for message in conversation
            if isinstance(message, dict)
            and message.get("role") in {"user", "assistant"}
            and message.get("content")
        ],
        ensure_ascii=False,
    )
    updated = (
        sup.table("taut_chats")
        .update({"content": content})
        .eq("chat_id", chat_id)
        .eq("email", email)
        .eq("role", role)
        .select("chat_id")
        .execute()
    )
    if updated.data:
        return
    # First message for this chat's lane: insert the row, carrying the
    # chat's name so the table stays readable.
    name_result = (
        sup.table("taut_chats")
        .select("chat_name")
        .eq("chat_id", chat_id)
        .eq("email", email)
        .eq("role", "user")
        .limit(1)
        .execute()
    )
    chat_name = (
        name_result.data[0].get("chat_name") if name_result.data else None
    ) or "New Chat"
    sup.table("taut_chats").insert({
        "chat_id": chat_id,
        "chat_name": chat_name,
        "role": role,
        "content": content,
        "email": email,
    }).execute()


def _load_chat_browser_history(chat_id: str, email: str) -> list[dict]:
    return _load_chat_lane_history(chat_id, email, "browser")


def _save_chat_browser_history(chat_id: str, email: str, conversation: list):
    _save_chat_lane_history(chat_id, email, "browser", conversation)


@app.get("/api/chat/{chat_id}/browser_agent")
def get_chat_browser_agent(chat_id: str, request: Request):
    """The saved browser agent conversation for this chat's Browser tab."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not _chat_owned_by(chat_id, email):
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"messages": _load_chat_browser_history(chat_id, email)}


@app.post("/api/chat/{chat_id}/browser_agent")
async def run_chat_browser_agent(
    chat_id: str, req: BrowserAgentRequest, request: Request
):
    """Run the chat window's browser agent on the shared Chromium.

    The same browser tools as the agent lane, but chat-scoped and with no
    preview-origin lock: the user can point it at any public URL or ask it
    to exercise a page, and it drives the live browser the Browser tab
    shows. The exchange is saved to taut_chats under the same chat uuid
    with role='browser'.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.user_prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    if not _chat_owned_by(chat_id, email):
        raise HTTPException(status_code=404, detail="Chat not found")
    # Saved BYOK providers run the browser agent on the user's own
    # load-balanced pool; without them TAUT's own key does.
    _client, manager = _user_llm_lane(email)
    return agent_event_stream(
        lambda emit_event: manager.run_chat_browser_agent(
            chat_id,
            email,
            req.user_prompt.strip(),
            req.effort,
            on_event=emit_event,
            load_history=lambda: _load_chat_browser_history(chat_id, email),
            save_history=lambda conversation: _save_chat_browser_history(
                chat_id, email, conversation
            ),
        )
    )


# --- The Google tools gate -------------------------------------------------
# The Google tools (Gmail, Tasks, Calendar) run in the MAIN chat as
# normal chat tools for Google logins with a stored connection; the
# agent window keeps its Browser-tab lane. When a session without a
# usable connection reaches that lane, this names the honest reason
# instead of telling a Google-signed-in user to log in with Google.


def google_gate_detail(login_provider) -> str:
    if login_provider != "google":
        return (
            "Login with Google first: the Google apps (Gmail, Tasks, "
            "Calendar) run on your connected Google account. Log out and "
            "sign in with Google, then try again."
        )
    return (
        "Your Google login worked, but TAUT could not load a usable "
        "Google connection for your account: no refresh token is stored "
        "(most often the taut_google_accounts table is missing or blocked "
        "in Supabase). Create the table as the README describes, then log "
        "out and sign in with Google again."
    )


@app.post("/api/chat/{chat_id}/upload")
async def upload_chat_files(
    chat_id: str, request: Request, files: list[UploadFile] = File(...)
):
    """Store files the user attached in the composer into the chat's
    file workspace — the same store create_file writes. The chat model
    reads them with read_file, the Files tab lists them, and the
    download endpoints deliver them like the files the model built."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not _chat_owned_by(chat_id, email):
        raise HTTPException(status_code=404, detail="Chat not found")
    if not files:
        raise HTTPException(status_code=400, detail="No files were sent")
    uploaded = []
    for upload in files:
        raw = await upload.read()
        if len(raw) > CHAT_FILE_MAX_PER_FILE:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"'{upload.filename}' is larger than the "
                    f"{CHAT_FILE_MAX_PER_FILE} character chat file limit"
                ),
            )
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"'{upload.filename}' is not a text file; only text "
                    "files can join the chat workspace"
                ),
            ) from exc
        try:
            path = _chat_file_path(upload.filename or "upload.txt")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _store_chat_file(chat_id, path, content)
        uploaded.append({"path": path, "bytes": len(content)})
    return {
        "files": chat_file_list(chat_id),
        "preview_token": chat_preview_token(chat_id),
        "uploaded": uploaded,
    }


@app.get("/api/mcp_servers")
def list_mcp_servers(request: Request):
    """The user's connected MCP servers (public shape: whether each one
    is authenticated, never the credentials themselves)."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {"servers": _public_mcp_servers(email)}


@app.post("/api/mcp_servers")
async def add_mcp_server(req: McpServerRequest, request: Request):
    """Connect a new MCP server by URL (added from the home page).

    The URL is validated and the server is contacted right away — with
    the submitted credentials when it has any — so its tool catalog
    must come back: a typo, dead URL, or rejected key is reported now,
    with the tool count it brings to the chat."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    name = req.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Server name cannot be empty")
    try:
        url = mcp_client.normalize_server_url(req.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    auth = None
    if req.auth_type != "none":
        auth = mcp_client.normalize_auth({
            "type": req.auth_type,
            "token": req.auth_token,
            "username": req.auth_username,
            "password": req.auth_password,
            "header_name": req.auth_header_name,
            "header_value": req.auth_header_value,
        })
        if auth is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"The {req.auth_type} authentication is missing its "
                    "credentials (and a custom header name must be "
                    "letters/digits/dashes)"
                ),
            )
    servers = _load_mcp_servers(email)
    if any(entry["name"] == name for entry in servers):
        raise HTTPException(
            status_code=400,
            detail=f"An MCP server named '{name}' is already connected",
        )
    if len(servers) >= MCP_SERVERS_MAX_PER_USER:
        raise HTTPException(
            status_code=400,
            detail=(
                f"At most {MCP_SERVERS_MAX_PER_USER} MCP servers can be "
                "connected; remove one first"
            ),
        )
    try:
        tools = await mcp_client.list_tools(url, force=True, auth=auth)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not connect to that MCP server: "
                f"{' '.join(str(exc).split())[:300]}"
            ),
        ) from exc
    _save_mcp_server(email, name, url, auth)
    return {
        "servers": _public_mcp_servers(email),
        "added": {
            "name": name,
            "url": url,
            "tools": len(tools),
            "authenticated": auth is not None,
        },
    }


@app.delete("/api/mcp_servers/{name}")
def remove_mcp_server(name: str, request: Request):
    """Disconnect one of the user's MCP servers."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    removed = _delete_mcp_server(email, name)
    if not removed:
        raise HTTPException(status_code=404, detail="MCP server not found")
    return {"servers": _public_mcp_servers(email)}


@app.post("/api/chat/{chat_id}/answer")
def submit_chat_answer(
    chat_id: str, req: AskUserAnswerRequest, request: Request
):
    """The user's answer to an ask_user question the chat asked.

    The chat stream is suspended waiting on the registry; this
    delivers the answer, which becomes the ask_user tool result."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not _chat_owned_by(chat_id, email):
        raise HTTPException(status_code=404, detail="Chat not found")
    if not req.answer.strip():
        raise HTTPException(status_code=400, detail="Answer cannot be empty")
    delivered = ask_user_registry.submit(f"chat:{chat_id}", req.answer.strip())
    if not delivered:
        raise HTTPException(
            status_code=409,
            detail="This chat is not waiting for an answer right now",
        )
    return {"delivered": True}


@app.get("/api/chat/{chat_id}/files")
def list_chat_files(chat_id: str, request: Request):
    """List the files the chat model built in temporary memory."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not _chat_owned_by(chat_id, email):
        raise HTTPException(status_code=404, detail="Chat not found")
    return {
        "files": chat_file_list(chat_id),
        "preview_token": chat_preview_token(chat_id),
    }


def _range_response(
    data: bytes, media_type: str, filename: str, request: Request
) -> Response:
    """A video file served inline, honoring Range requests.

    A <video> element asks for byte ranges (seeking, and Safari's
    initial probe only plays at all when 206 answers come back), so a
    single "bytes=start-end" header slices the clip; anything
    malformed falls back to the whole file.
    """
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Disposition": f'inline; filename="{filename}"',
    }
    range_header = request.headers.get("range")
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", (range_header or "").strip())
    if match:
        start_text, end_text = match.group(1), match.group(2)
        start = int(start_text) if start_text else 0
        end = int(end_text) if end_text else len(data) - 1
        if start < len(data) and start <= end:
            end = min(end, len(data) - 1)
            return Response(
                data[start : end + 1],
                status_code=206,
                media_type=media_type,
                headers={
                    **headers,
                    "Content-Range": f"bytes {start}-{end}/{len(data)}",
                },
            )
    return Response(data, media_type=media_type, headers=headers)


@app.get("/api/chat/{chat_id}/file/{file_path:path}")
def download_chat_file(chat_id: str, file_path: str, request: Request):
    """Deliver one file the chat model built (or a picture/video a tool
    generated). Images and videos render inline so the chat's <img> and
    <video> cards and the Files tab previews both load them; everything
    else downloads."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not _chat_owned_by(chat_id, email):
        raise HTTPException(status_code=404, detail="Chat not found")
    try:
        normalized = _chat_file_path(file_path)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="File not found") from exc
    content = (_CHAT_FILES.get(chat_id) or {}).get(normalized)
    if content is not None:
        return Response(
            content,
            media_type=mimetypes.guess_type(normalized)[0] or "text/plain",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{normalized.rsplit("/", 1)[-1]}"'
                ),
            },
        )
    image_bytes = (_CHAT_IMAGE_FILES.get(chat_id) or {}).get(normalized)
    if image_bytes is not None:
        media_type = (
            mimetypes.guess_type(normalized)[0]
            or "image/png"
        )
        return Response(
            image_bytes,
            media_type=media_type,
            headers={
                "Content-Disposition": (
                    f'inline; filename="{normalized.rsplit("/", 1)[-1]}"'
                ),
            },
        )
    video_bytes = (_CHAT_VIDEO_FILES.get(chat_id) or {}).get(normalized)
    if video_bytes is not None:
        media_type = (
            mimetypes.guess_type(normalized)[0]
            or "video/mp4"
        )
        return _range_response(
            video_bytes,
            media_type,
            normalized.rsplit("/", 1)[-1],
            request,
        )
    raise HTTPException(status_code=404, detail="File not found")


@app.get("/chat_preview/{chat_id}/{preview_token}/{file_path:path}")
def chat_preview(chat_id: str, preview_token: str, file_path: str, request: Request):
    """Serve one chat-built file inline for the chat Browser tab.

    Authenticated by the chat's random preview token instead of the session
    cookie: the preview iframe runs generated HTML under a CSP sandbox, so
    its opaque origin cannot send cookies, yet relative assets such as
    styles.css still resolve inside this URL tree and load with the token.
    Owner sessions may also fetch directly.
    """
    email = request.session.get("email")
    owned = bool(email) and _chat_owned_by(chat_id, email)
    token_ok = hmac.compare_digest(
        preview_token,
        _CHAT_PREVIEW_TOKENS.get(chat_id, ""),
    )
    if not (owned or token_ok):
        raise HTTPException(status_code=404, detail="File not found")
    try:
        normalized = _chat_file_path(file_path)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="File not found") from exc
    content = (_CHAT_FILES.get(chat_id) or {}).get(normalized)
    if content is None:
        raise HTTPException(status_code=404, detail="File not found")
    media_type = mimetypes.guess_type(normalized)[0] or "text/plain"
    headers = {"Cache-Control": "no-store"}
    if media_type == "text/html":
        # Generated HTML is untrusted: the sandbox keeps scripts running in
        # an opaque origin without allow-same-origin, so a previewed page
        # cannot reach TAUT's cookies, storage, or this page's DOM.
        headers["Content-Security-Policy"] = "sandbox allow-scripts allow-forms"
    return Response(content, media_type=media_type, headers=headers)


@app.get("/api/chat/{chat_id}/files.zip")
def download_chat_files_zip(chat_id: str, request: Request):
    """Deliver every file the chat model built as one ZIP."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not _chat_owned_by(chat_id, email):
        raise HTTPException(status_code=404, detail="Chat not found")
    files = _CHAT_FILES.get(chat_id) or {}
    images = _CHAT_IMAGE_FILES.get(chat_id) or {}
    videos = _CHAT_VIDEO_FILES.get(chat_id) or {}
    if not files and not images and not videos:
        raise HTTPException(status_code=404, detail="No files in this chat yet")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in files.items():
            archive.writestr(path, content)
        # Generated pictures ship as real image bytes in the archive.
        for path, content in images.items():
            archive.writestr(path, content)
        # And generated clips as real video bytes.
        for path, content in videos.items():
            archive.writestr(path, content)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", chat_id).strip("-") or "chat"
    return Response(
        buffer.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}-files.zip"',
        },
    )

@app.get("/agent/{agent_id}")
async def agent_page(agent_id: str, request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "index.html")

@app.get("/api/agents/{agent_id}/state")
async def get_agent_state(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.get_state(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

async def _start_agent_run(manager, agent_id, email, user_prompt, effort, plugins):
    """The shared body of the background agent-run endpoints."""
    manager._get_project(agent_id, email)

    # If an agent run is already active, do not start a duplicate.
    if manager._is_agent_running(agent_id):
        return {"status": "running", "agent_id": agent_id}

    # Persist the plugin selection sent with the run request so the MCP
    # server registers the plugin tools (for example web_search / web_read).
    if plugins is not None:
        await manager.save_plugins(agent_id, email, plugins)

    # Create an event queue so the /events endpoint can stream live updates.
    event_queue: asyncio.Queue = asyncio.Queue()
    _agent_event_queues[agent_id] = event_queue

    async def on_event(event: dict):
        try:
            await event_queue.put(event)
        except Exception:
            pass

    # Start the agent as a background task. It is NOT cancelled when the
    # HTTP request / SSE connection ends, so closing the browser tab does
    # not stop the agent. It keeps running until the task is complete.
    task = asyncio.create_task(
        manager.run_prompt(
            agent_id,
            email,
            user_prompt,
            effort,
            on_event=on_event,
        )
    )
    _agent_background_tasks[agent_id] = task

    def _cleanup(_t: asyncio.Task):
        _agent_background_tasks.pop(agent_id, None)
        _agent_event_queues.pop(agent_id, None)

    task.add_done_callback(_cleanup)

    return {"status": "started", "agent_id": agent_id}


@app.post("/agent/{agent_id}")
async def send_agent_message(agent_id: str, req: AgentRequest, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.user_prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    # Saved BYOK providers run the agent on the user's own
    # load-balanced pool; without them TAUT's own key does.
    _client, manager = _user_llm_lane(email)
    return await _start_agent_run(
        manager,
        agent_id,
        email,
        req.user_prompt,
        req.effort,
        req.plugins,
    )


@app.get("/api/agents/{agent_id}/events")
async def agent_events(agent_id: str, request: Request, from_event: int = 0):
    """Server-sent events for an agent run.

    Replays stored events from `from_event`, then tails live events from the
    background run queue. Closing the tab does not stop the agent; reopen the
    tab and reconnect to this endpoint to resume receiving updates.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")

    agent_manager._get_project(agent_id, email)

    async def stream_events():
        project = agent_manager._get_project(agent_id, email)
        responses = agent_manager._load_responses(project)
        stored_events = responses.get("events") or []
        if not isinstance(stored_events, list):
            stored_events = []
        # Snapshot the stored length now: the manager appends to this list
        # while the stream runs, so len(stored_events) at flush time would
        # already include events the queue delivered live (and would skip
        # them a second time, dropping the tail of the run).
        stored_count = len(stored_events)

        # Replay any stored events the client missed while disconnected.
        # Stored events wrap fields under "payload"; unwrap them to match
        # the live event format the frontend expects.
        for i in range(from_event, len(stored_events)):
            stored = stored_events[i]
            if not isinstance(stored, dict):
                continue
            payload = stored.get("payload", {}) or {}
            live_event = {"type": stored.get("type", ""), **payload}
            yield f"data: {json.dumps(live_event, ensure_ascii=False)}\n\n"

        # Tail live events while the agent is still running. Events are
        # persisted before they are queued, so any queue backlog was already
        # replayed above (or covered by the final flush below); drain it so a
        # mid-run reconnect does not re-deliver old events.
        queue = _agent_event_queues.get(agent_id)
        tailed = 0
        if queue is not None and not agent_manager._is_agent_running(agent_id):
            # A run that was just started may not have registered yet —
            # the POST creates the background task and returns before the
            # task's first await runs. Ending the stream here surfaced as
            # "Agent response stream ended before completion" in the UI,
            # so wait briefly for the run to appear instead.
            yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"
            deadline = time.monotonic() + 8.0
            while (
                not agent_manager._is_agent_running(agent_id)
                and _agent_event_queues.get(agent_id) is queue
                and time.monotonic() < deadline
            ):
                await asyncio.sleep(0.25)
        if queue is not None and agent_manager._is_agent_running(agent_id):
            while True:
                try:
                    drained = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                _ = drained
            while agent_manager._is_agent_running(agent_id):
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                    tailed += 1
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"

        # Final flush of events stored after tailing stopped. Skip the
        # events already delivered live from the queue (stored snapshot
        # length + tailed count) so they are not sent twice within one
        # connection.
        project = agent_manager._get_project(agent_id, email)
        responses = agent_manager._load_responses(project)
        final_events = responses.get("events") or []
        if not isinstance(final_events, list):
            final_events = []
        for i in range(stored_count + tailed, len(final_events)):
            stored = final_events[i]
            if not isinstance(stored, dict):
                continue
            payload = stored.get("payload", {}) or {}
            live_event = {"type": stored.get("type", ""), **payload}
            yield f"data: {json.dumps(live_event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _plan_agent_flow(manager, agent_id, email, req):
    manager._get_project(agent_id, email)
    # Sync the plugin selection sent with the request before the run starts.
    if req.plugins is not None:
        await manager.save_plugins(agent_id, email, req.plugins)
    return agent_event_stream(
        lambda emit: manager.create_plan(
            agent_id,
            email,
            req.user_prompt,
            req.effort,
            on_event=emit,
        )
    )


@app.post("/api/agents/{agent_id}/plan")
async def plan_agent(agent_id: str, req: AgentRequest, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.user_prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    _client, manager = _user_llm_lane(email)
    return await _plan_agent_flow(manager, agent_id, email, req)


async def _run_agent_task_flow(manager, agent_id, task_id, email, req):
    manager._get_project(agent_id, email)
    # Sync the plugin selection sent with the request before the task runs.
    if req.plugins is not None:
        await manager.save_plugins(agent_id, email, req.plugins)
    return agent_event_stream(
        lambda emit: manager.run_task(
            agent_id,
            email,
            task_id,
            req.effort,
            on_event=emit,
        )
    )


@app.post("/api/agents/{agent_id}/tasks/{task_id}/run")
async def run_agent_task(
    agent_id: str,
    task_id: str,
    req: AgentTaskRunRequest,
    request: Request,
):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    _client, manager = _user_llm_lane(email)
    return await _run_agent_task_flow(manager, agent_id, task_id, email, req)

@app.post("/api/agents/{agent_id}/answer")
def submit_agent_answer(
    agent_id: str, req: AskUserAnswerRequest, request: Request
):
    """The user's answer to an ask_user question a running task asked.

    The task's tool run is suspended waiting on the registry; this
    delivers the answer, which becomes the ask_user tool result."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        agent_manager._get_project(agent_id, email)
    except Exception as exc:
        raise HTTPException(status_code=404, detail="Agent not found") from exc
    if not req.answer.strip():
        raise HTTPException(status_code=400, detail="Answer cannot be empty")
    delivered = ask_user_registry.submit(f"agent:{agent_id}", req.answer.strip())
    if not delivered:
        raise HTTPException(
            status_code=409,
            detail="This agent is not waiting for an answer right now",
        )
    return {"delivered": True}

@app.post("/api/agents/{agent_id}/stop")
async def stop_agent(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return await agent_manager.stop_run(agent_id, email)

@app.post("/api/agents/{agent_id}/files/selection")
async def save_agent_file_selection(
    agent_id: str,
    req: AgentFileSelectionRequest,
    request: Request,
):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.save_file_selection(
            agent_id,
            email,
            req.selected_files,
        )
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/checkpoint")
async def checkpoint_agent_workspace(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.create_checkpoint(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.get("/api/agents/{agent_id}/files/{path:path}")
async def get_agent_saved_file(agent_id: str, path: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        content = await agent_manager.read_saved_file(agent_id, email, path)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(
        content=content,
        media_type=mimetypes.guess_type(path)[0] or "application/octet-stream",
    )

@app.get("/api/agents/{agent_id}/checkpoints/{checkpoint_id}/files/{path:path}")
async def get_agent_checkpoint_file(
    agent_id: str,
    checkpoint_id: str,
    path: str,
    request: Request,
):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        content = await agent_manager.read_checkpoint_file(
            agent_id,
            email,
            checkpoint_id,
            path,
        )
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(
        content=content,
        media_type=mimetypes.guess_type(path)[0] or "application/octet-stream",
    )

@app.get("/api/agents/{agent_id}/files.zip")
async def download_agent_workspace_zip(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        archive, filename = await agent_manager.download_workspace_zip(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(
        content=archive,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(len(archive)),
        },
    )

@app.post("/api/agents/{agent_id}/preview/auto")
async def ensure_agent_preview(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.ensure_preview(agent_id, email)
    except PreviewUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.delete("/api/agents/{agent_id}/preview")
async def stop_agent_preview(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.stop_preview(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/preview/activity")
async def agent_preview_activity(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.preview_activity(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.get("/api/agents/{agent_id}/browser_agent")
async def get_browser_agent(agent_id: str, request: Request):
    """The saved browser agent conversation for the preview panel."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return await agent_manager.browser_agent_state(agent_id, email)


@app.post("/api/agents/{agent_id}/browser_agent")
async def run_browser_agent(agent_id: str, req: BrowserAgentRequest, request: Request):
    """Run the QA browser agent against the agent's live preview.

    A separate LLM lane with its own system prompt: it drives the PyQt6
    preview browser (read elements, click, fill, scroll, console errors,
    screenshots), streams its findings as server-sent events, and finishes
    with a clickable fix prompt for the agent tab.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    # An empty prompt runs the backend's default find-the-loopholes scan;
    # any other text is a specific instruction for the browser agent.
    prompt = req.user_prompt.strip() or BROWSER_AGENT_SCAN_PROMPT

    # Saved BYOK providers run the browser agent on the user's own
    # load-balanced pool; without them TAUT's own key does.
    _client, manager = _user_llm_lane(email)
    return agent_event_stream(
        lambda emit_event: manager.run_browser_agent(
            agent_id,
            email,
            prompt,
            req.effort,
            on_event=emit_event,
        )
    )


@app.get("/api/agents/{agent_id}/google_agent")
async def get_agent_google_agent(agent_id: str, request: Request):
    """The saved Google apps conversation for this agent's Browser tab."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.google_agent_state(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/agents/{agent_id}/google_agent")
async def run_agent_google_agent(
    agent_id: str, req: BrowserAgentRequest, request: Request
):
    """Run the agent window's Google apps agent (Browser tab).

    The same Gmail / Tasks / Calendar lane the chat window has, saved
    with this agent: the coding agent itself keeps only its coding
    tools, and an email request never opens Gmail in the browser.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.user_prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    google_client = _google_client_for(
        email, request.session.get("provider")
    )
    if google_client is None:
        raise HTTPException(
            status_code=400,
            detail=google_gate_detail(request.session.get("provider")),
        )
    _client, manager = _user_llm_lane(email)
    return agent_event_stream(
        lambda emit_event: manager.run_agent_google_agent(
            agent_id,
            email,
            req.user_prompt.strip(),
            req.effort,
            google_client,
            on_event=emit_event,
        )
    )


@app.get("/preview/{agent_id}", include_in_schema=False)
async def open_agent_preview(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    destination = agent_manager.get_preview_redirect_url(agent_id, email)
    return RedirectResponse(
        destination,
        status_code=307,
        headers={"Cache-Control": "no-store"},
    )


_PREVIEW_REQUEST_HEADER_BLOCKLIST = {
    "host",
    "cookie",
    "authorization",
    "content-length",
    "connection",
    "accept-encoding",
    "x-forwarded-host",
    "x-forwarded-port",
    "x-forwarded-proto",
}
_PREVIEW_RESPONSE_HEADER_BLOCKLIST = {
    "content-length",
    "content-encoding",
    "transfer-encoding",
    "connection",
    "x-frame-options",
    "content-security-policy",
    "strict-transport-security",
}


@app.api_route(
    "/preview/{agent_id}/{file_path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
    include_in_schema=False,
)
async def proxy_agent_preview(agent_id: str, file_path: str, request: Request):
    """Serve an agent's local preview through TAUT's own domain.

    The preview process listens on a loopback port the user's browser
    cannot reach; this reverse proxy publishes it under
    ``/preview/{agent_id}/`` so the same URL works locally and on cloud
    hosts. Redirects back into the preview are rewritten to the proxy
    prefix, frame-blocking headers are dropped so the UI iframe works,
    and Set-Cookie paths are scoped to the prefix.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    agent_manager.get_preview_redirect_url(agent_id, email)
    port = agent_manager.local_previews.get_port(agent_id)
    if port is None:
        raise HTTPException(status_code=404, detail="Preview is not running")

    upstream_url = f"http://127.0.0.1:{port}/{file_path}"
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in _PREVIEW_REQUEST_HEADER_BLOCKLIST
    }
    body = await request.body()
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, connect=5.0),
            follow_redirects=False,
        ) as client:
            upstream = await client.request(
                request.method,
                upstream_url,
                params=dict(request.query_params),
                headers=headers,
                content=body if body else None,
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Preview is not reachable") from exc

    response_headers = {
        key: value
        for key, value in upstream.headers.items()
        if key.lower() not in _PREVIEW_RESPONSE_HEADER_BLOCKLIST
    }
    local_origin = f"http://127.0.0.1:{port}"
    location = response_headers.get("location")
    if location:
        if location.startswith(local_origin):
            response_headers["location"] = location.replace(
                local_origin, f"/preview/{agent_id}", 1
            )
        elif location.startswith("/"):
            response_headers["location"] = f"/preview/{agent_id}{location}"
    for cookie_key in [k for k in response_headers if k.lower() == "set-cookie"]:
        value = response_headers.pop(cookie_key)
        scoped = re.sub(
            r"(?i)\bpath=/[^;]*",
            f"Path=/preview/{agent_id}",
            value,
        )
        if "path=" not in value.lower():
            scoped = f"{scoped}; Path=/preview/{agent_id}"
        response_headers["set-cookie"] = scoped

    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers=response_headers,
    )


class BrowserControlRequest(BaseModel):
    kind: str = "click"
    x: int = 0
    y: int = 0
    button: str = "left"
    key: str = ""
    text: str = ""
    dx: int = 0
    dy: int = 0


class BrowserOpenRequest(BaseModel):
    url: str


class BrowserNavigateRequest(BaseModel):
    url: str
    new_tab: bool = False


class BrowserTabsRequest(BaseModel):
    action: str
    tab_id: str


async def _require_browser_daemon(request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not await browser_service.ensure_started():
        detail = browser_service.last_start_error
        raise HTTPException(
            status_code=503,
            detail="The browser is unavailable"
            + (f": {detail[-500:]}" if detail else ""),
        )
    return email


@app.get("/api/agents/{agent_id}/browser/stream")
async def stream_agent_browser(agent_id: str, request: Request):
    """Live view of the shared Chromium browser: SSE frames of the active
    tab, tab changes, and navigation events — everything the agent (or
    the user) does in the browser is visible here in real time."""
    await _require_browser_daemon(request)

    async def event_source():
        try:
            async for event in browser_service.stream_events():
                yield f"data: {json.dumps(event, separators=(',', ':'))}\n\n"
        except BrowserServiceError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
            return
        except asyncio.CancelledError:
            raise

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.post("/api/agents/{agent_id}/browser/control")
async def control_agent_browser(
    agent_id: str, req: BrowserControlRequest, request: Request
):
    """Drive the browser from the UI: click, double-click, scroll, press
    keys, or type text into the live view (used to sign into sites like
    Gmail once — the session persists in the browser profile)."""
    await _require_browser_daemon(request)
    try:
        return await browser_service.control(req.model_dump())
    except BrowserServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents/{agent_id}/browser/open")
async def open_url_in_agent_browser(
    agent_id: str, req: BrowserOpenRequest, request: Request
):
    """Open a public URL in a new browser tab from the UI."""
    await _require_browser_daemon(request)
    from taut_mcp.server.tools.browser import _is_public_http_url

    if not _is_public_http_url(req.url):
        raise HTTPException(status_code=400, detail="Only public http/https URLs can be opened")
    try:
        return await browser_service.call("open_tab", url=req.url)
    except BrowserServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/agents/{agent_id}/browser/tabs")
async def list_agent_browser_tabs(agent_id: str, request: Request):
    await _require_browser_daemon(request)
    try:
        return await browser_service.call("list_tabs")
    except BrowserServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents/{agent_id}/browser/tabs")
async def manage_agent_browser_tabs(
    agent_id: str, req: BrowserTabsRequest, request: Request
):
    """Switch the live view to another tab, or close one."""
    await _require_browser_daemon(request)
    if req.action not in {"switch", "close"}:
        raise HTTPException(status_code=400, detail="The action must be 'switch' or 'close'")
    if not re.fullmatch(r"tab-\d+", req.tab_id or ""):
        raise HTTPException(status_code=400, detail="A tab id like 'tab-3' is required")
    try:
        return await browser_service.call(f"{req.action}_tab", tab_id=req.tab_id)
    except BrowserServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Chat window Browser tab (the shared Chromium, no agent needed) ------
# The chat window's Browser tab drives the same shared daemon the agent
# window does: identical handlers, minus the (never-validated) agent_id
# path segment. A signed-in session is all that is required.

@app.get("/api/browser/stream")
async def stream_shared_browser(request: Request):
    """Live view of the shared Chromium browser for the chat window."""
    await _require_browser_daemon(request)

    async def event_source():
        try:
            async for event in browser_service.stream_events():
                yield f"data: {json.dumps(event, separators=(',', ':'))}\n\n"
        except BrowserServiceError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
            return
        except asyncio.CancelledError:
            raise

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.post("/api/browser/control")
async def control_shared_browser(req: BrowserControlRequest, request: Request):
    """Drive the shared browser from the chat window's Browser tab."""
    await _require_browser_daemon(request)
    try:
        return await browser_service.control(req.model_dump())
    except BrowserServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/browser/open")
async def open_url_in_shared_browser(req: BrowserOpenRequest, request: Request):
    """Open a public URL in a new tab of the shared browser."""
    await _require_browser_daemon(request)
    from taut_mcp.server.tools.browser import _is_public_http_url

    if not _is_public_http_url(req.url):
        raise HTTPException(status_code=400, detail="Only public http/https URLs can be opened")
    try:
        return await browser_service.call("open_tab", url=req.url)
    except BrowserServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/browser/navigate")
async def navigate_shared_browser(req: BrowserNavigateRequest, request: Request):
    """The Browser tab's address bar: like a real browser, it navigates the
    ACTIVE tab. When no tab is open yet (or the caller asked for one, the
    "+" new-tab button) it opens the URL in a fresh tab instead, so the
    bar always does something sensible."""
    await _require_browser_daemon(request)
    from taut_mcp.server.tools.browser import _is_public_http_url

    if not _is_public_http_url(req.url):
        raise HTTPException(status_code=400, detail="Only public http/https URLs can be opened")
    try:
        if not req.new_tab:
            tabs = await browser_service.call("list_tabs")
            open_tabs = [tab for tab in (tabs or {}).get("tabs", []) if tab.get("tab_id")]
            if open_tabs:
                return await browser_service.call("navigate", url=req.url)
        return await browser_service.call("open_tab", url=req.url)
    except BrowserServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/browser/tabs")
async def list_shared_browser_tabs(request: Request):
    await _require_browser_daemon(request)
    try:
        return await browser_service.call("list_tabs")
    except BrowserServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/browser/tabs")
async def manage_shared_browser_tabs(req: BrowserTabsRequest, request: Request):
    """Switch the chat Browser tab's live view, or close a tab."""
    await _require_browser_daemon(request)
    if req.action not in {"switch", "close"}:
        raise HTTPException(status_code=400, detail="The action must be 'switch' or 'close'")
    if not re.fullmatch(r"tab-\d+", req.tab_id or ""):
        raise HTTPException(status_code=400, detail="A tab id like 'tab-3' is required")
    try:
        return await browser_service.call(f"{req.action}_tab", tab_id=req.tab_id)
    except BrowserServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/github")
async def github_login(
    request: Request, return_to: str = Query("", alias="return")
):
    # Where to land after the OAuth dance: the mobile app asks for
    # "/mobile" so a phone sign-in returns to the mobile app instead of
    # the desktop site.
    request.session["github_return"] = _safe_return_path(return_to)
    return RedirectResponse(
        "https://github.com/login/oauth/authorize"
        "?client_id={}".format(CLIENT_ID)
        + "&scope=user%3Aemail+repo"
    )


def _select_github_email(email_entries: list) -> str | None:
    """The GitHub account's primary verified email, or None.

    Only a primary verified address may become the session identity:
    GitHub lets an account list ANY address as a secondary email (the
    owner never has to prove it), so accepting an unverified one would
    let a GitHub login land on — and reach the Google tools of — an
    email the user does not own.
    """
    return next(
        (
            entry["email"]
            for entry in email_entries
            if isinstance(entry, dict)
            and entry.get("primary")
            and entry.get("verified")
            and isinstance(entry.get("email"), str)
            and entry["email"].strip()
        ),
        None,
    )


@app.get("/api/callback")
async def github_callback(code: str, request: Request):
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(20.0, connect=10.0)
        ) as client:
            token_res = await client.post(
                "https://github.com/login/oauth/access_token",
                headers={"Accept": "application/json"},
                data={
                    "client_id": CLIENT_ID,
                    "client_secret": CLIENT_SECRET,
                    "code": code,
                },
            )
            token_data = token_res.json()
            access_token = token_data.get("access_token")
            if not access_token:
                raise HTTPException(status_code=400, detail=token_data)

            gh_headers = {
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/vnd.github+json",
            }

            user_res = await client.get(
                "https://api.github.com/user",
                headers=gh_headers,
            )
            github_user = user_res.json()
            email = github_user.get("email")

            if not email:
                emails_res = await client.get(
                    "https://api.github.com/user/emails",
                    headers=gh_headers,
                )
                if not emails_res.is_success:
                    raise HTTPException(
                        status_code=502,
                        detail="GitHub email lookup failed; reauthorize with the user:email scope.",
                    )
                emails = emails_res.json()
                if not isinstance(emails, list):
                    raise HTTPException(
                        status_code=502,
                        detail="GitHub returned an unexpected email response.",
                    )
                email_entries = [entry for entry in emails if isinstance(entry, dict)]
                email = _select_github_email(email_entries)
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="GitHub request timed out. Check your internet connection and try again.",
        ) from exc

    if not email:
        raise HTTPException(status_code=400, detail="No verified GitHub email found")

    # A fresh login is one identity: stale fields from the other
    # provider (a half-finished Google sign-in) must not ride along.
    for stale in ("github_auth", "google_oauth_state", "google_redirect_uri"):
        request.session.pop(stale, None)
    request.session["email"] = email
    request.session["user"] = github_user.get("login")
    request.session["github_token"] = access_token
    # How this session signed in: the Google tools check this and stay
    # away from a GitHub login even when its email matches a connected
    # Google account.
    request.session["provider"] = "github"

    return RedirectResponse(
        request.session.pop("github_return", None) or "/"
    )


# --- Login with Google ------------------------------------------------------


def _google_redirect_uri(request: Request) -> str:
    """The Google OAuth redirect URI for the origin of this HTTP request.

    Google matches the redirect_uri against the authorized redirect URIs
    registered on the OAuth client, so it must follow the origin the user
    is actually visiting: local development signs in from
    http://localhost:8000 while production signs in from
    https://taut.twss.shop. An explicit google_redirect_uri environment
    override still wins.
    """
    configured = (os.getenv("google_redirect_uri") or "").strip()
    if configured:
        return configured
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    scheme = forwarded_proto.split(",")[0].strip() or request.url.scheme
    host = request.headers.get("host") or request.url.netloc
    return f"{scheme}://{host}/api/auth/google/callback"


async def _upsert_google_account(email: str, token_data: dict, userinfo: dict):
    """Persist the Google login per user (taut_google_accounts, one row
    per email) so chat requests and background agent runs can use the
    account beyond the session cookie. Best effort: when the table does
    not exist yet the sign-in still works, only the Google tools stay
    unavailable until the table is created in Supabase."""
    refresh_token = token_data.get("refresh_token")
    try:
        expires_in = int(token_data.get("expires_in", 3600))
    except (TypeError, ValueError):
        expires_in = 3600
    payload = {
        "email": email,
        "google_email": email,
        "name": userinfo.get("name") or "",
        "picture": userinfo.get("picture") or "",
        "access_token": token_data.get("access_token") or "",
        "token_expires_at": int(time.time() + max(60, expires_in)),
        "scope": token_data.get("scope") or "",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        if not refresh_token:
            # Google only returns refresh_token on the first consent;
            # a later login must keep the stored one.
            existing = (
                sup.table("taut_google_accounts")
                .select("refresh_token")
                .eq("email", email)
                .limit(1)
                .execute()
            )
            rows = getattr(existing, "data", None) or []
            refresh_token = (
                rows[0].get("refresh_token")
                if rows and isinstance(rows[0], dict)
                else None
            )
        if refresh_token:
            payload["refresh_token"] = refresh_token
        sup.table("taut_google_accounts").upsert(
            payload, on_conflict="email"
        ).execute()
    except Exception:
        logger.warning(
            "Could not save the Google account connection. Create the "
            "taut_google_accounts table in Supabase (see README) so the "
            "Google tools work.",
            exc_info=True,
        )
    # Whatever the DB did: a cached client must never outlive the login.
    stale = _GOOGLE_CLIENTS.pop(email, None)
    if stale is not None:
        try:
            await stale.aclose()
        except Exception:
            pass


def _auth_error_page(
    title: str,
    detail: str,
    *,
    status_code: int = 400,
    retry_path: str | None = "/api/auth/google",
    redirect_uri: str | None = None,
) -> HTMLResponse:
    """A readable error page for the browser lanes of the OAuth flows.

    The Google sign-in runs as page navigations, so failures used to
    surface as raw JSON ({"detail": ...}) — unreadable for a human and
    unactionable. This page names the problem, offers a retry, and (for
    setup problems) shows the exact redirect URI that must be listed in
    the provider's console.
    """
    retry = ""
    if retry_path:
        retry = (
            f'<a class="retry" href="{retry_path}">Try the sign-in again</a>'
        )
    elif status_code < 500:
        retry = '<a class="retry" href="/">Back to TAUT</a>'
    uri_note = ""
    if redirect_uri:
        uri_note = (
            "<p class='note'>The redirect URI this origin sends is "
            f"<code>{redirect_uri}</code> — it must be listed under "
            "Google Cloud Console &rarr; APIs &amp; Services &rarr; "
            "Credentials &rarr; <em>Authorized redirect URIs</em>.</p>"
        )
    return HTMLResponse(
        status_code=status_code,
        content=f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign-in problem — TAUT</title>
<style>
  body {{ margin:0; background:#000; color:#fff; font-family:Arial,sans-serif;
         display:flex; min-height:100vh; align-items:center; justify-content:center; }}
  .card {{ max-width:480px; padding:32px 28px; margin:16px; border:1px solid #fff;
          border-radius:16px; box-shadow:0 0 14px #ffffff55; background:#000; }}
  h1 {{ font-size:20px; margin:0 0 12px; }}
  p {{ color:#c9c9d2; font-size:15px; line-height:1.5; margin:0 0 14px; }}
  p.note {{ color:#9a9aa4; font-size:13px; }}
  code {{ background:#16161c; border:1px solid #26262c; border-radius:6px;
         padding:2px 6px; font-size:12px; word-break:break-all; }}
  .retry {{ display:inline-block; margin-top:6px; padding:11px 18px; border-radius:12px;
           border:1px solid #fff; color:#fff; text-decoration:none; font-weight:600; }}
</style></head>
<body><div class="card">
  <h1>{title}</h1>
  <p>{detail}</p>
  {uri_note}
  {retry}
</div></body></html>""",
    )


@app.get("/api/auth/google")
async def google_login(
    request: Request, return_to: str = Query("", alias="return")
):
    config = _google_env_config()
    if config is None:
        # A browser (or the mobile app's WebView) lands here after
        # clicking "Sign in with Google": raw JSON is not an answer a
        # human can act on, so explain what is missing and what to do.
        return _auth_error_page(
            "Google sign-in is not configured",
            "This TAUT deployment has no Google OAuth client: set the "
            "<code>google_client_id</code> and "
            "<code>google_client_secret</code> environment variables on "
            "the Render service, then try again.",
            redirect_uri=_google_redirect_uri(request),
        )
    state = secrets.token_urlsafe(24)
    redirect_uri = _google_redirect_uri(request)
    request.session["google_oauth_state"] = state
    request.session["google_redirect_uri"] = redirect_uri
    # The mobile app passes return=/mobile so the finished sign-in lands
    # back in the mobile app, not on the desktop page.
    request.session["auth_return"] = _safe_return_path(return_to)
    return RedirectResponse(
        build_google_auth_url(config[0], redirect_uri, state)
    )


@app.get("/api/auth/google/callback")
async def google_callback(request: Request, code: str, state: str = ""):
    expected_state = request.session.pop("google_oauth_state", None)
    if not expected_state or state != expected_state:
        # Most often the session cookie was lost on the way through
        # Google (different browser, cookies cleared, or the sign-in
        # older than the session's day) — a retry fixes it.
        return _auth_error_page(
            "The Google sign-in expired",
            "This sign-in link is no longer valid — the session that "
            "started it is gone (cookies were cleared, a different "
            "browser finished it, or it took longer than a day). "
            "Starting again takes a few seconds.",
        )
    config = _google_env_config()
    if config is None:
        return _auth_error_page(
            "Google sign-in is not configured",
            "This TAUT deployment has no Google OAuth client: set the "
            "<code>google_client_id</code> and "
            "<code>google_client_secret</code> environment variables on "
            "the Render service, then try again.",
            redirect_uri=_google_redirect_uri(request),
        )
    redirect_uri = (
        request.session.pop("google_redirect_uri", None)
        or _google_redirect_uri(request)
    )
    try:
        token_data = await exchange_code_for_tokens(
            code, config[0], config[1], redirect_uri
        )
        userinfo = await fetch_google_userinfo(token_data["access_token"])
    except GoogleError as exc:
        return _auth_error_page(
            "Google refused the sign-in",
            f"{exc} — starting the sign-in again usually fixes a "
            "one-time code that was already used or expired.",
        )
    except httpx.TimeoutException as exc:
        return _auth_error_page(
            "Google did not answer in time",
            "The request to Google timed out; check your internet "
            "connection and try again.",
            status_code=504,
        )

    google_email = (userinfo.get("email") or "").strip()
    if not google_email or not userinfo.get("email_verified", True):
        return _auth_error_page(
            "The Google account has no verified email",
            "Google did not return a verified account email, so TAUT "
            "cannot use this account.",
        )

    await _upsert_google_account(google_email, token_data, userinfo)
    # A fresh login is one identity: stale GitHub tokens from a
    # previous login in this browser must not ride along.
    for stale in ("github_token", "github_auth", "github_installation_id"):
        request.session.pop(stale, None)
    request.session["email"] = google_email
    request.session["user"] = userinfo.get("name") or google_email
    # How this session signed in: only Google logins reach the Gmail /
    # Tasks / Calendar tools, so the gate needs this on the session.
    request.session["provider"] = "google"

    # Back to where the sign-in started — the mobile app when the phone
    # began it, the desktop page otherwise.
    return RedirectResponse(
        request.session.pop("auth_return", None) or "/"
    )


async def _clear_browser_sessions():
    """Clear every saved login of the shared Chromium browser.

    When the daemon is up, its clear_session action closes all tabs and
    wipes the profile's cookies (Gmail and other site logins live
    there). When it is down nothing holds the profile directory, so it
    is removed from disk and the next browser start recreates it empty.
    """
    import shutil

    from agents.browser_service import browser_service

    try:
        if browser_service.is_running:
            await browser_service.call("clear_session")
            return {"browser": "cleared"}
        profile_dir = os.getenv(
            "TAUT_BROWSER_PROFILE_DIR",
            str(Path(__file__).resolve().parents[1] / "browser_profile"),
        )
        shutil.rmtree(profile_dir, ignore_errors=True)
        return {"browser": "profile-removed"}
    except Exception as exc:
        # Logout must succeed even when the browser cannot be cleared.
        logger.warning("Could not clear the browser sessions: %s", exc)
        return {"browser": "unavailable"}


@app.post("/api/auth/logout")
async def logout(request: Request):
    """Log out completely: the app session, the browser's saved sessions,
    and the stored Google connection all go away.

    * the session cookie is cleared (the next page load shows the login),
    * the shared Chromium profile loses its cookies and tabs, so Gmail
      and other site logins made in the Browser tab do not survive,
    * the user's taut_google_accounts row is deleted, disconnecting the
      Gmail / Tasks / Calendar tools until the next Google login.
    """
    email = request.session.get("email")
    request.session.clear()
    browser_result = {"browser": "skipped"}
    google_result = {"google": "skipped"}
    if email:
        browser_result = await _clear_browser_sessions()
        try:
            stale = _GOOGLE_CLIENTS.pop(email, None)
            if stale is not None:
                try:
                    await stale.aclose()
                except Exception:
                    pass
            sup.table("taut_google_accounts").delete().eq(
                "email", email
            ).execute()
            google_result = {"google": "disconnected"}
        except Exception:
            # A missing table must not break the logout itself.
            logger.warning("Could not remove the Google account connection")
            google_result = {"google": "unavailable"}
    return {"logged_out": True, **browser_result, **google_result}


@app.get("/api/auth/logout")
async def logout_redirect(request: Request):
    """Browser-friendly logout: same cleanup, then back to the login page."""
    await logout(request)
    return RedirectResponse("/")

@app.get("/api/plugins")
def list_plugins():
    return {"plugins": github_app.plugin_catalog()}

@app.get("/api/github/app/repositories")
async def github_app_repositories(request: Request):
    """Repositories the signed-in user can reach through the GitHub App.

    A GitHub App user access token only reaches repositories where the App
    is installed (the OAuth 'repo' scope does not apply to GitHub Apps), so
    the GitHub plugin panel offers this list after sign-in instead of a
    blind owner/name guess. ``needs_install`` tells the UI to point the user
    at ``install_url`` (the install page runs install plus user
    authorization in one pass when "Request user authorization during
    installation" is enabled on the App), so a brand-new user self-serves
    without any manual setup.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    token = await session_github_token(request)
    if not token:
        return {
            "signed_in": False,
            "needs_install": True,
            "repositories": [],
            "listing_available": False,
            "install_url": github_app.app_install_url(),
        }
    try:
        repositories, app_slug = await github_app.list_accessible_repositories(token)
    except github_app.GithubAppError:
        # Classic OAuth tokens cannot list installations; the manual form
        # with a personal access token still works for those sessions.
        return {
            "signed_in": True,
            "needs_install": False,
            "repositories": [],
            "listing_available": False,
            "install_url": github_app.app_install_url(),
        }
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="GitHub request timed out. Check your internet connection and try again.",
        ) from exc
    return {
        "signed_in": True,
        "needs_install": not repositories,
        "repositories": repositories,
        "listing_available": True,
        "install_url": github_app.app_install_url(
            app_slug or github_app.github_app_slug()
        ),
    }


@app.get("/api/agents/{agent_id}/plugins")
async def get_agent_plugins(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.get_plugins(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/agents/{agent_id}/plugins/{plugin_id}")
async def toggle_agent_plugin(
    agent_id: str,
    plugin_id: str,
    req: AgentPluginToggleRequest,
    request: Request,
):
    """Enable or disable one catalog plugin for this agent.

    Any plugin advertised by ``plugin_catalog()`` toggles through this one
    generic endpoint, so adding a plugin to the catalog is the only change a
    new plugin needs — no per-plugin routes or frontend handlers.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if plugin_id not in github_app.catalog_plugin_ids():
        raise HTTPException(
            status_code=404,
            detail=f"Unknown plugin: {plugin_id}",
        )
    try:
        current = await agent_manager.get_plugins(agent_id, email)
        plugins = set(current.get("plugins", []))
        if req.enabled:
            plugins.add(plugin_id)
        else:
            plugins.discard(plugin_id)
        return await agent_manager.save_plugins(agent_id, email, sorted(plugins))
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/plugins")
async def save_agent_plugins(
    agent_id: str,
    req: AgentPluginsRequest,
    request: Request,
):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.save_plugins(agent_id, email, req.plugins)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


class WorkspacePruneRequest(BaseModel):
    max_workspaces: int | None = None


@app.get("/api/workspaces")
async def list_local_workspaces(request: Request):
    """Health view of this user's local workspace cache on the server."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return agent_manager.list_local_workspaces(email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/workspaces/prune")
async def prune_local_workspaces(
    request: Request,
    req: WorkspacePruneRequest | None = None,
):
    """Drop this user's least-recently-used local workspaces.

    Local workspaces are a cache of the Supabase checkpoints: eviction
    removes only the on-disk copy, and any evicted agent's workspace is
    restored from its checkpoint on the next run. Keeps the newest
    ``max_workspaces`` (the instance-wide default when omitted, everything
    unused when 0); workspaces of running agents and live previews are
    never evicted.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    max_workspaces = req.max_workspaces if req is not None else None
    try:
        return agent_manager.prune_local_workspaces(email, max_workspaces)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


def _github_app_request_redirect_uri(request: Request) -> str:
    """GitHub App redirect URI for the origin of this HTTP request.

    GitHub matches the redirect_uri against the callback URLs registered on
    the App, so it must follow the origin the user is actually visiting:
    local development signs in from http://localhost:8000 while production
    signs in from https://taut.twss.shop. An explicit
    github_app_redirect_uri environment override still wins.
    """

    configured = github_app.github_app_redirect_uri_config()
    if configured:
        return configured
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    scheme = forwarded_proto.split(",")[0].strip() or request.url.scheme
    host = request.headers.get("host") or request.url.netloc
    return f"{scheme}://{host}/github/app/callback"


@app.get("/github/app/authorize")
async def github_app_authorize(
    request: Request,
    agent: str | None = None,
    retry: bool = False,
    return_to: str = Query("", alias="return"),
):
    state = github_app.generate_state(retry)
    redirect_uri = _github_app_request_redirect_uri(request)
    request.session["github_app_state"] = state
    request.session["github_app_redirect_uri"] = redirect_uri
    # The mobile app passes return=/mobile so the finished sign-in lands
    # back in the mobile app instead of the desktop agent page; the
    # desktop keeps its /agent/{id} return.
    mobile_return = _safe_return_path(return_to)
    if mobile_return:
        request.session["github_app_return"] = mobile_return
    elif agent and re.fullmatch(github_app.AGENT_ID_PATTERN, agent):
        request.session["github_app_return"] = f"/agent/{agent}"
    else:
        request.session.pop("github_app_return", None)
    return RedirectResponse(github_app.authorize_url(state, redirect_uri))


def _github_app_agent_from_return(return_url: object) -> str | None:
    """Agent id from a stored '/agent/{id}' return path, if any."""
    if not isinstance(return_url, str):
        return None
    match = re.fullmatch(r"/agent/([A-Za-z0-9_-]{1,128})", return_url)
    return match.group(1) if match else None


def _github_app_start_authorize(
    request: Request, retry: bool = False
) -> RedirectResponse:
    """Restart the state-based user-token sign-in, keeping the return page.

    retry=True is used to self-heal a state mismatch (lost session cookie):
    it makes the authorize route mint a retry state so the next mismatch
    stops instead of bouncing the user through GitHub forever.
    """
    stored_return = request.session.get("github_app_return")
    agent = _github_app_agent_from_return(stored_return)
    params = []
    if agent:
        params.append(f"agent={agent}")
    elif isinstance(stored_return, str) and _safe_return_path(stored_return):
        # A mobile return path (/mobile) survives the retry too.
        params.append(f"return={quote(stored_return, safe='')}")
    if retry:
        params.append("retry=1")
    suffix = "?" + "&".join(params) if params else ""
    return RedirectResponse("/github/app/authorize" + suffix)


def _github_app_sign_in_error() -> HTMLResponse:
    """Browser page for a sign-in that cannot be verified even on retry."""
    return HTMLResponse(
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GitHub sign-in could not be verified</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 0;
         display: flex; min-height: 100vh; align-items: center;
         justify-content: center; background: #f6f8fa; color: #1f2328; }
  .card { background: #fff; border: 1px solid #d0d7de; border-radius: 12px;
          padding: 32px 40px; max-width: 480px; margin: 16px; }
  h1 { font-size: 20px; margin: 0 0 12px; }
  p { line-height: 1.6; margin: 0 0 12px; }
  a.button { display: inline-block; background: #1f2328; color: #fff;
             padding: 10px 20px; border-radius: 8px; text-decoration: none;
             font-weight: 600; }
  code { background: #f6f8fa; padding: 1px 6px; border-radius: 4px; }
</style>
</head>
<body>
<div class="card">
  <h1>GitHub sign-in could not be verified</h1>
  <p>The sign-in session could not be matched when GitHub redirected
     back to the app. This almost always means cookies for this site
     were blocked or dropped while you were on github.com.</p>
  <p>Allow cookies for this site (also in private or incognito windows)
     and start the sign-in again. Developers: a server reachable over
     plain <code>http://localhost</code> must not set
     <code>SESSION_COOKIE_SECURE=true</code>, or every session cookie is
     silently dropped.</p>
  <a class="button" href="/github/app/authorize">Start the sign-in again</a>
</div>
</body>
</html>""",
        status_code=400,
    )


def _github_app_sign_in(
    request: Request,
    token_data: dict,
    identity: dict,
    installation_id: str | None,
) -> RedirectResponse:
    """Store the GitHub App session and return the user to their agent."""
    # A fresh login is one identity: a half-finished Google sign-in
    # must not ride along.
    for stale in ("google_oauth_state", "google_redirect_uri"):
        request.session.pop(stale, None)
    request.session["email"] = identity["email"]
    request.session["user"] = identity["login"]
    for field, value in github_app.token_session_fields(token_data).items():
        request.session[field] = value
    request.session["github_auth"] = "github_app"
    # How this session signed in: a GitHub App login never reaches the
    # Google tools either.
    request.session["provider"] = "github_app"
    if installation_id:
        request.session["github_installation_id"] = installation_id
    destination = request.session.pop("github_app_return", None) or "/"
    return RedirectResponse(destination)


@app.get("/github/app/callback")
async def github_app_callback(
    request: Request,
    code: str = "",
    state: str = "",
    installation_id: str | None = None,
    setup_action: str | None = None,
):
    expected_state = request.session.pop("github_app_state", None)
    if not code and not installation_id:
        raise HTTPException(
            status_code=400,
            detail="GitHub App sign-in was missing the authorization code",
        )
    if not expected_state or expected_state != state:
        # GitHub redirects here right after the App is installed or updated.
        # That redirect starts on github.com, so it carries no OAuth state of
        # ours; with "Request user authorization during installation"
        # enabled on the App it also carries a one-time code, so a brand-new
        # user is signed in in the same pass instead of authorizing twice.
        if installation_id and setup_action:
            request.session["github_installation_id"] = installation_id
            if (
                request.session.get("github_auth") == "github_app"
                and request.session.get("github_token")
            ):
                # Already signed in through the App: the fresh installation
                # just widens repository access, so go straight back in.
                destination = (
                    request.session.pop("github_app_return", None) or "/"
                )
                return RedirectResponse(destination)
            if code:
                # Exchange the install-time code now. If that fails (for
                # example when the derived redirect URI misses the
                # registered callback URL), fall back to the state-based
                # flow rather than failing the whole onboarding.
                try:
                    token_data = await github_app.exchange_code(
                        code, _github_app_request_redirect_uri(request)
                    )
                    identity = await github_app.fetch_user_identity(
                        token_data["access_token"]
                    )
                except (github_app.GithubAppError, httpx.TimeoutException):
                    return _github_app_start_authorize(request)
                return _github_app_sign_in(
                    request, token_data, identity, installation_id
                )
            return _github_app_start_authorize(request)
        if not state:
            # A stateless code or bare installation id comes from a flow
            # GitHub itself started (install-time user authorization: the
            # account already had the App installed but had not authorized
            # it, so GitHub's interstitial redirects with a code only, and
            # a configuration redirect can arrive without setup_action).
            # Never exchange such a code: restart our own state-based
            # sign-in instead. GitHub sends an already-authorized user
            # straight back with a fresh code plus state, so this completes
            # with one invisible bounce and no login-CSRF surface.
            if installation_id:
                request.session["github_installation_id"] = installation_id
            return _github_app_start_authorize(request)
        if github_app.is_retry_state(state):
            # We already restarted once and the session cookie still did not
            # round-trip through github.com. Stop instead of looping and tell
            # the user what to fix in plain HTML, not raw JSON.
            return _github_app_sign_in_error()
        # The state exists but the session does not know it (dropped cookie,
        # server restart, or a second authorize tab overwrote it). Restart
        # the sign-in once: GitHub sends an already-authorized user straight
        # back, so this usually completes silently.
        return _github_app_start_authorize(request, retry=True)
    redirect_uri = request.session.pop(
        "github_app_redirect_uri", None
    ) or _github_app_request_redirect_uri(request)
    try:
        token_data = await github_app.exchange_code(code, redirect_uri)
        identity = await github_app.fetch_user_identity(token_data["access_token"])
    except github_app.GithubAppError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="GitHub request timed out. Check your internet connection and try again.",
        ) from exc

    return _github_app_sign_in(request, token_data, identity, installation_id)


async def session_github_token(request: Request) -> str | None:
    """Session GitHub token, refreshed through the GitHub App when expired."""

    token = request.session.get("github_token")
    if not token or not github_app.token_expired(
        request.session.get("github_token_expires_at")
    ):
        return token
    refresh_token = request.session.get("github_refresh_token")
    if not refresh_token:
        return token
    try:
        token_data = await github_app.refresh_access_token(refresh_token)
    except (github_app.GithubAppError, httpx.TimeoutException):
        return token
    for field, value in github_app.token_session_fields(token_data).items():
        request.session[field] = value
    return token_data["access_token"]

@app.get("/api/me")
def get_username(request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {
        "email": email,
        "user": request.session.get("user"),
        # How this session signed in ("google" / "github" / "github_app"):
        # the frontend can tell whether the Google tools are reachable.
        "provider": request.session.get("provider"),
    }


@app.get("/api/voice/config")
def voice_config(request: Request):
    """Whether the Deepgram Voice Agent is configured on this server.

    The mobile app fetches this at boot: when ``voice_agent`` is true,
    the hands-free loop (wake word + voice commands + spoken replies)
    is available to every signed-in phone with zero setup — the key
    itself never leaves the server (the browser talks to
    ``/ws/voice-agent``, which proxies to Deepgram server-side).
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {
        "voice_agent": bool((os.getenv("DEEPGRAM_API_KEY") or "").strip()),
    }
async def _create_chat_name_flow(chat_id, email, user_prompt, client):
    chat_result = (
        sup.table("taut_chats")
        .select("chat_name")
        .eq("chat_id", chat_id)
        .eq("email", email)
        .eq("role", "user")
        .limit(1)
        .execute()
    )
    if not chat_result.data:
        raise HTTPException(status_code=404, detail="Chat not found")

    chat_name = chat_result.data[0].get("chat_name") or "New Chat"
    if chat_name.strip().casefold() != "new chat":
        return {"chat_name": chat_name}

    new_name = (await client.helper_llm(user_prompt)).strip()
    if not new_name:
        raise HTTPException(status_code=502, detail="Could not generate a chat name")

    update_result = (
        sup.table("taut_chats")
        .update({"chat_name": new_name})
        .eq("chat_id", chat_id)
        .eq("email", email)
        .select("chat_name")
        .execute()
    )
    if not update_result.data:
        raise HTTPException(status_code=500, detail="Could not save the chat name")
    return {"chat_name": update_result.data[0]["chat_name"]}


@app.post("/api/create_chat_name/{chat_id}")
async def create_chat_name(
    chat_id: str,
    req: ChatTitleRequest,
    request: Request,
):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.user_prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    client, _manager = _user_llm_lane(email)
    return await _create_chat_name_flow(chat_id, email, req.user_prompt, client)


# --- Follow-up recommendations ---
# After a response finishes streaming, the frontend sends the prompt and
# the reply here; the LLM lane proposes two short follow-ups that render
# under the response as the clickable recomend1 / recomend2 pills.
RECOMMEND_SYSTEM_PROMPT = (
    "You write the user's next message in a chat. Read the user's prompt "
    "and the assistant's reply, then suggest exactly two follow-up "
    "messages the user could send next. Each follow-up must be fewer than "
    "10 words, plain text with no quotes, numbering, or markdown, and the "
    "two must be different from each other. Reply with ONLY a JSON array "
    'of two strings, for example ["show me the code", "explain step two"].'
)


def _parse_recommendations(raw: str) -> list[str]:
    """Pull up to two short follow-up strings out of an LLM reply.

    The model is told to answer with a bare JSON array of two strings,
    but free-form models wrap it in prose or code fences, so the parser
    handles those too — and enforces the fewer-than-10-words rule itself
    rather than trusting the model.
    """
    text = str(raw or "").strip()
    if not text:
        return []
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    picks: list[str] = []
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start:end + 1])
            if isinstance(parsed, list):
                picks = [str(item) for item in parsed if str(item).strip()]
        except (ValueError, TypeError):
            picks = []
    if not picks:
        # Fallbacks for models that ignored the JSON instruction: quoted
        # strings first, then plain non-empty lines.
        picks = re.findall(r'"([^"\n]{3,80})"', text) or [
            line.strip() for line in text.splitlines() if line.strip()
        ]
    cleaned: list[str] = []
    seen: set[str] = set()
    for pick in picks:
        words = pick.strip().strip('"\u201c\u201d').split()
        if not words:
            continue
        # Fewer than 10 words: cap at nine, and keep the pill short.
        short = " ".join(words[:9])[:90]
        key = short.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(short)
        if len(cleaned) == 2:
            break
    return cleaned


# @app.post("/api/recommend")
# async def recommend_follow_ups(req: RecommendRequest, request: Request):
#     """Two clickable follow-up suggestions for the chat and agent runs.

#     The reply goes to whichever LLM lane serves this user (their saved
#     BYOK pool or TAUT's own configured key); a failure is a 502 so the
#     frontend can simply skip rendering the pills.
#     """
#     email = request.session.get("email")
#     if not email:
#         raise HTTPException(status_code=401, detail="Not authenticated")
#     if not req.response.strip():
#         raise HTTPException(status_code=400, detail="Response cannot be empty")

#     client, _manager = _user_llm_lane(email)
#     conversation = (
#         f"User prompt:\n{req.prompt.strip()[:2000]}\n\n"
#         f"Assistant reply:\n{req.response.strip()[:4000]}"
#     )
#     try:
#         completion = await client.create_completion(
#             model=client.model,
#             messages=[
#                 {"role": "system", "content": RECOMMEND_SYSTEM_PROMPT},
#                 {"role": "user", "content": conversation},
#             ],
#             reasoning_effort="low",
#         )
#         raw = completion.choices[0].message.content
#     except Exception as exc:
#         raise HTTPException(
#             status_code=502,
#             detail=str(exc) or "Could not generate follow-ups",
#         ) from exc
#     picks = _parse_recommendations(raw)
#     if not picks:
#         raise HTTPException(status_code=502, detail="Could not generate follow-ups")
#     return {"recommendations": picks}


# --- Topic images (the chat tab's image side worker) ----------------------
# While the main /chat stream writes its reply, the frontend fires this
# SEPARATE endpoint in parallel: its own small LLM request decides
# whether pictures would help explain the topic (a framework, a recipe,
# a place, the news — not code fixes or greetings) and which image
# searches to run, then real web images plus their reference pages are
# collected and rendered beside the reply. The main chat stream never
# waits on any of it.

TOPIC_IMAGE_SYSTEM_PROMPT = (
    "You decide whether pictures would help explain a chat message. Read "
    "the user's message (and the assistant's reply when one is given). "
    "Pictures help when the topic is something visible — a framework or "
    "tool to explain, a recipe, a place, a person, an animal, a science "
    "or medical concept, or current news. Pictures do not help for code "
    "fixes, writing or translation tasks, greetings, math without "
    "geometry, opinions, or purely abstract requests. Reply with ONLY a "
    'JSON object like {"needs_images": true, "topic": "FastAPI", '
    '"queries": ["fastapi architecture diagram", "fastapi logo"]} — the '
    "queries are short English image-search phrases of two to six words, "
    'at most two, with no quotes inside them. When pictures would not '
    'help, reply with ONLY {"needs_images": false, "topic": "", '
    '"queries": []}.'
)

MAX_TOPIC_IMAGE_QUERIES = 2
MAX_TOPIC_IMAGES = 6
MAX_TOPIC_SITES = 4


def _clean_topic_panel(value) -> dict | None:
    """Validate and bound an image panel from any untrusted source.

    The panel travels through the browser (the side worker's reply is
    POSTed back for saving) and lives inside the chat row's JSON, so
    every field is checked, trimmed, and capped before it is stored or
    re-rendered. A panel without usable pictures is worthless: None
    (the frontend only renders panels with at least one image)."""
    if not isinstance(value, dict):
        return None

    def _text(raw, cap):
        text = str(raw or "").strip()
        return text[:cap]

    images = []
    for item in (value.get("images") or [])[:MAX_TOPIC_IMAGES]:
        if not isinstance(item, dict):
            continue
        url = _text(item.get("url"), 2000)
        if not url:
            continue
        images.append({
            "url": url,
            "alt": _text(item.get("alt"), 300),
            "source_url": _text(item.get("source_url"), 2000),
            "source_name": _text(item.get("source_name"), 200),
        })
    if not images:
        return None
    sites = []
    for item in (value.get("sites") or [])[:MAX_TOPIC_SITES]:
        if not isinstance(item, dict):
            continue
        url = _text(item.get("url"), 2000)
        if not url:
            continue
        sites.append({"title": _text(item.get("title"), 300), "url": url})
    queries = []
    for query in (value.get("queries") or [])[:MAX_TOPIC_IMAGE_QUERIES]:
        query = _text(query, 120)
        if query:
            queries.append(query)
    return {
        "topic": _text(value.get("topic"), 120),
        "queries": queries,
        "provider": _text(value.get("provider"), 120),
        "images": images,
        "sites": sites,
    }


def _merge_topic_panels(old, new) -> dict:
    """Fold a fresh panel into the saved one for the same message.

    The saved pictures keep their positions; any image or reference site
    not saved yet is inserted after them (deduped by URL), and the
    freshest topic / queries / provider win."""
    if not isinstance(old, dict):
        return new
    images = [
        image for image in (old.get("images") or [])
        if isinstance(image, dict)
    ]
    seen = {image.get("url") for image in images}
    for image in new.get("images") or []:
        if image.get("url") not in seen:
            seen.add(image.get("url"))
            images.append(image)
    sites = [
        site for site in (old.get("sites") or [])
        if isinstance(site, dict)
    ]
    seen_sites = {site.get("url") for site in sites}
    for site in new.get("sites") or []:
        if site.get("url") not in seen_sites:
            seen_sites.add(site.get("url"))
            sites.append(site)
    return _clean_topic_panel({
        "topic": new.get("topic") or old.get("topic"),
        "queries": new.get("queries") or old.get("queries"),
        "provider": new.get("provider") or old.get("provider"),
        "images": images[:MAX_TOPIC_IMAGES],
        "sites": sites[:MAX_TOPIC_SITES],
    })


def _parse_topic_image_plan(raw: str) -> dict | None:
    """Pull {needs_images, topic, queries} out of an LLM reply.

    The model is told to answer with one bare JSON object, but free-form
    models wrap it in prose or code fences, so the parser looks for the
    outermost braces first and then enforces the plan's shape itself:
    queries are capped at two, each trimmed to eight words, and
    case-insensitive duplicates drop out. Returns None when no usable
    plan can be recovered; needs_images also comes back False when the
    model said no pictures but the queries are unusable.
    """
    text = str(raw or "").strip()
    if not text:
        return None
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start:end + 1])
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    queries: list[str] = []
    seen: set[str] = set()
    for candidate in parsed.get("queries") or []:
        words = str(candidate or "").strip().split()
        if not words:
            continue
        query = " ".join(words[:8])[:80]
        key = query.casefold()
        if key in seen:
            continue
        seen.add(key)
        queries.append(query)
        if len(queries) == MAX_TOPIC_IMAGE_QUERIES:
            break
    needs = bool(parsed.get("needs_images")) and bool(queries)
    return {
        "needs_images": needs,
        "topic": str(parsed.get("topic") or "").strip()[:80],
        "queries": queries,
    }


@app.post("/api/chat/images")
async def chat_topic_images(req: TopicImagesRequest, request: Request):
    """The chat tab's image side worker.

    A separate endpoint with its own small LLM request (so the main chat
    stream never waits on it): plan the image searches for the topic,
    then collect real web images — each with the page it came from —
    plus reference sites, for the panel rendered beside the reply.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    context = req.prompt.strip()[:2000]
    if req.response.strip():
        context += "\n\nAssistant reply:\n" + req.response.strip()[:4000]

    client, _manager = _user_llm_lane(email)
    try:
        completion = await client.create_completion(
            model=client.model,
            messages=[
                {"role": "system", "content": TOPIC_IMAGE_SYSTEM_PROMPT},
                {"role": "user", "content": context},
            ],
            reasoning_effort="low",
        )
        raw = completion.choices[0].message.content
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc) or "Could not plan the image search",
        ) from exc

    plan = _parse_topic_image_plan(raw)
    if not plan or not plan["needs_images"]:
        # Nothing worth a picture here (or the model was unusable): an
        # empty panel, not an error — the reply itself is unaffected.
        return {
            "topic": "",
            "queries": [],
            "provider": "",
            "images": [],
            "sites": [],
        }

    from taut_mcp.server.tools.web import search_topic_images

    images, sites = [], []
    providers: list[str] = []
    seen_images: set[str] = set()
    seen_sites: set[str] = set()
    for query in plan["queries"]:
        try:
            result = await search_topic_images(query)
        except Exception:
            continue  # one failed search must not sink the panel
        provider = str(result.get("provider") or "").strip()
        if provider and provider not in providers:
            providers.append(provider)
        for image in result.get("images") or []:
            key = str(image.get("url") or "")
            if not key or key in seen_images:
                continue
            seen_images.add(key)
            images.append(image)
            if len(images) == MAX_TOPIC_IMAGES:
                break
        for site in result.get("sites") or []:
            key = str(site.get("url") or "")
            if not key or key in seen_sites:
                continue
            seen_sites.add(key)
            sites.append(site)
        if len(images) >= MAX_TOPIC_IMAGES:
            break
    return {
        "topic": plan["topic"],
        "queries": plan["queries"],
        "provider": " + ".join(providers),
        "images": images,
        "sites": sites[:MAX_TOPIC_SITES],
    }


@app.post("/api/chat/images/save")
async def save_chat_topic_images(req: TopicImageSaveRequest, request: Request):
    """Persist the image side worker's panel beside its message.

    The panel renders live the moment the side worker returns; this
    endpoint saves it into the chat's history — a {"role": "image"} entry
    right after the user message it belongs to — so a reload renders the
    pictures again instead of dropping them (the panel used to exist only
    in the live page). A later panel for the same message merges in: the
    saved pictures keep their positions and any new ones are inserted.

    The client calls this only after the reply stream completed, so the
    chat row already holds the message the panel belongs to.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    prompt = req.prompt.strip()
    if not req.chat_id.strip() or not prompt:
        raise HTTPException(
            status_code=400, detail="chat_id and prompt are required"
        )
    panel = _clean_topic_panel(req.panel)
    if panel is None:
        raise HTTPException(
            status_code=400, detail="The image panel has no usable pictures"
        )

    result = (
        sup.table("taut_chats")
        .select("content")
        .eq("chat_id", req.chat_id)
        .eq("email", email)
        .eq("role", "user")
        .limit(1)
        .execute()
    )
    rows = getattr(result, "data", None) or []
    if not rows:
        raise HTTPException(status_code=404, detail="Chat not found")

    # Read-modify-write on the chat row, guarded against the next reply's
    # persist rewriting it first: the base content is re-checked right
    # before the write, and a changed base simply restarts the merge on
    # the fresh row (so a concurrent save can never drop a message).
    base_content = rows[0].get("content")
    for _attempt in range(3):
        entries = chat_row_entries({"content": base_content})
        # The LAST matching user message: a re-sent prompt must not
        # attach its panel to an older, identical message.
        index = None
        for position, entry in enumerate(entries):
            if entry["role"] == "user" and entry["content"] == prompt:
                index = position
        if index is None:
            raise HTTPException(status_code=404, detail="Message not found")

        existing = (
            entries[index + 1]
            if index + 1 < len(entries) and entries[index + 1]["role"] == "image"
            else None
        )
        merged = _merge_topic_panels(
            existing["panel"] if existing is not None else None, panel
        )
        image_entry = {"role": "image", "content": "", "panel": merged}
        if existing is not None:
            entries[index + 1] = image_entry
        else:
            entries.insert(index + 1, image_entry)
        payload = json.dumps(entries, ensure_ascii=False)

        check = (
            sup.table("taut_chats")
            .select("content")
            .eq("chat_id", req.chat_id)
            .eq("email", email)
            .eq("role", "user")
            .limit(1)
            .execute()
        )
        check_rows = getattr(check, "data", None) or []
        if not check_rows:
            raise HTTPException(status_code=404, detail="Chat not found")
        latest = check_rows[0].get("content")
        if latest != base_content:
            base_content = latest
            continue
        sup.table("taut_chats").update({
            "content": payload,
        }).eq("chat_id", req.chat_id).eq("email", email).eq(
            "role", "user"
        ).execute()
        return {"saved": True, "panel": merged}
    raise HTTPException(
        status_code=503,
        detail="The chat is busy; try saving the images again",
    )


@app.post("/api/create_agent/{agent_id}")
def create_agent(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")

    response = sup.table("taut_projects").insert(
        {
            "id": agent_id,
            "title": "New Agent",
            "email": email,
        }
    ).select("id", "title").execute()
    if not response.data:
        raise HTTPException(status_code=500, detail="Could not create agent")

    created_agent = response.data[0]
    return {
        "agent_id": created_agent["id"],
        "agent_name": created_agent["title"],
    }

async def _create_agent_name_flow(agent_id, email, user_prompt, client):
    agent_result = (
        sup.table("taut_projects")
        .select("title")
        .eq("id", agent_id)
        .eq("email", email)
        .limit(1)
        .execute()
    )
    if not agent_result.data:
        raise HTTPException(status_code=404, detail="Agent not found")

    title = agent_result.data[0].get("title") or "New Agent"
    if title.strip().casefold() != "new agent":
        return {"agent_name": title}

    new_title = (await client.helper_llm(user_prompt)).strip()
    if not new_title:
        raise HTTPException(status_code=502, detail="Could not generate an agent name")
    update_result = (
        sup.table("taut_projects")
        .update({"title": new_title})
        .eq("id", agent_id)
        .eq("email", email)
        .select("title")
        .execute()
    )
    if not update_result.data:
        raise HTTPException(status_code=500, detail="Could not save the agent name")
    return {"agent_name": update_result.data[0]["title"]}


@app.post("/api/create_agent_name/{agent_id}")
async def create_agent_name(
    agent_id: str,
    req: ChatTitleRequest,
    request: Request,
):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.user_prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    client, _manager = _user_llm_lane(email)
    return await _create_agent_name_flow(agent_id, email, req.user_prompt, client)

@app.get("/api/load_agents")
def load_agents(request: Request):
    if not request.session.get("email"):
        raise HTTPException(status_code=401, detail="Not authenticated")

    response = (
        sup.table("taut_projects")
        .select("id, title")
        .eq("email", request.session["email"])
        .execute()
    )
    agent_data = []
    seen = set()
    for row in response.data or []:
        agent_id = row.get("id")
        if agent_id and agent_id not in seen:
            seen.add(agent_id)
            agent_data.append({
                "agent_id": agent_id,
                "agent_name": row.get("title") or "Agent",
            })
    return {"agent_data": agent_data}

@app.get("/api/agent_name")
def get_agent_name(request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    # The model label above the chat and agent text areas: the user's
    # saved BYOK models (with the load-balanced key count), otherwise
    # TAUT's own configured model.
    client = _user_llm(email)
    if client is not None:
        label = (
            f"{client.model_label} "
            f"(yours, {client.key_count} keys load balanced)"
        )
    else:
        label = llm.model or "unknown"
    return {"agent_name": label}

@app.get("/api/agents/{agent_id}/github")
async def get_agent_github(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.github_status(agent_id, email)
    except AgentWorkflowError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/github/connect")
async def connect_agent_github(agent_id: str, req: AgentGithubConnectRequest, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    token = req.token or await session_github_token(request)
    if not token:
        raise HTTPException(
            status_code=400,
            detail="No GitHub token is available; sign in again to grant repo "
            "access, or paste a personal access token with repo scope",
        )
    if not req.token:
        # GitHub App session token: the App must be installed on the target
        # repository for the token to reach it at all. Check the accessible
        # list first so the failure message tells the user what to do.
        try:
            repositories, _slug = await github_app.list_accessible_repositories(token)
        except (github_app.GithubAppError, httpx.TimeoutException):
            repositories = None
        if repositories is not None:
            names = {repo["full_name"].casefold() for repo in repositories}
            if req.repo.strip().strip("/").casefold() not in names:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "The EntropyApp-agent GitHub App is not installed on "
                        f"{req.repo.strip().strip('/')}; open the install page "
                        "for the GitHub App, install it on that repository, and "
                        "refresh the repository list — or paste a personal "
                        "access token with repo scope below"
                    ),
                )
    try:
        return await agent_manager.connect_github(
            agent_id,
            email,
            req.repo,
            token,
            req.branch,
        )
    except AgentWorkflowError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/github/disconnect")
async def disconnect_agent_github(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.disconnect_github(agent_id, email)
    except AgentWorkflowError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/github/pull")
async def pull_agent_github(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.github_pull(agent_id, email)
    except AgentWorkflowError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/github/push")
async def push_agent_github(agent_id: str, req: AgentGithubPushRequest, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.commit_message.strip():
        raise HTTPException(status_code=400, detail="Commit message cannot be empty")
    try:
        return await agent_manager.github_push(
            agent_id,
            email,
            req.commit_message,
        )
    except AgentWorkflowError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc



@app.get("/privacy", response_class=FileResponse)
async def privacy_policy():
    path = ROOT_DIR / "privacy-policy.md"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Privacy policy not found")
    return FileResponse(path, media_type="text/markdown; charset=utf-8")


@app.get("/terms", response_class=FileResponse)
async def terms_of_service():
    path = ROOT_DIR / "terms-of-service.md"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Terms of service not found")
    return FileResponse(path, media_type="text/markdown; charset=utf-8")
