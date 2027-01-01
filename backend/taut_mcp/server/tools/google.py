"""Google account tools for the TAUT local workspace MCP harness.

These tools let a connected agent work on the signed-in user's real Google
account: Gmail (search, read, send, reply), Google Tasks (list, create,
complete), and Google Calendar (list, create events). All tool output is
bounded so mailbox and calendar contents never consume the agent context
budget.

The connection is OAuth-based: TAUT's "Login with Google" flow stores a
refresh token per user, and the manager hands the credentials to the MCP
subprocess through TAUT_GOOGLE_* environment variables (exactly how the
GitHub plugin passes its token).
"""

import asyncio
import base64
import html as html_lib
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import parseaddr
from urllib.parse import urlencode

import httpx
from mcp.server.fastmcp import FastMCP


GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
GMAIL_API_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"
TASKS_API_BASE = "https://tasks.googleapis.com/tasks/v1"
CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3"

# One consent screen grants everything the tools need: login identity plus
# Gmail read/send, Google Tasks, and Calendar events on the primary
# calendar.
GOOGLE_SCOPES = [
    "openid",
    "email",
    "profile",
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/tasks",
    "https://www.googleapis.com/auth/calendar.events",
]
GOOGLE_SCOPE_STRING = " ".join(GOOGLE_SCOPES)

MAX_MAIL_RESULTS = 20
MAX_MESSAGE_CHARS = 20000
MAX_TASKS_RESULTS = 50
MAX_EVENT_RESULTS = 50
MAX_EMAIL_RECIPIENTS = 10
MAX_SUBJECT_CHARS = 500
MAX_BODY_CHARS = 100_000
MAX_NOTES_CHARS = 5000
MAX_FIELD_CHARS = 500

MAX_LIST_DAYS = 365
DEFAULT_LIST_DAYS = 31

_CONNECT_TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=60.0, pool=10.0)

_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MINUTE_PRECISION = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$")

# Any of these tags in a body means the LLM wrote HTML even when it
# forgot to set is_html — the sender then flips to a text/html part so
# Gmail renders the layout instead of dumping raw tags on the reader.
_HTML_TAG_RE = re.compile(
    r"<\s*(html|body|head|table|tr|td|th|div|p|br|hr|h[1-6]|a|ul|ol|li"
    r"|img|b|i|strong|em|span|style|center|blockquote|section|article)\b",
    re.I,
)
_IMG_SRC_RE = re.compile(
    r"(<img\b[^>]*?\bsrc\s*=\s*[\"'])([^\"']+)([\"'])",
    re.I,
)

MAX_INLINE_IMAGES = 10
MAX_INLINE_IMAGE_TOTAL_BYTES = 10 * 1024 * 1024


class GoogleError(ValueError):
    """Raised for every Google-side failure so tool output stays a clean
    message instead of a raw httpx traceback."""


def _looks_like_html(body: str) -> bool:
    """True when the body carries real HTML tags, so it should be sent as
    a text/html part even if the caller forgot is_html=True."""
    return bool(_HTML_TAG_RE.search(body or ""))


def _strip_html(html: str) -> str:
    """A readable plain-text fallback for an HTML body (multipart/
    alternative needs a text/plain part for clients that refuse HTML)."""
    text = re.sub(r"<br\s*/?>", "\n", html or "", flags=re.I)
    text = re.sub(r"</\s*(p|div|h[1-6]|li|tr)>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_lib.unescape(text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _safe_content_id(filename: str) -> str:
    """Content-ID values are RFC-ish message ids: keep them ASCII and
    unique-ish per file."""
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", filename.rsplit("/", 1)[-1])
    return f"{stem}@taut.inline"


def _normalize_inline_images(inline_images) -> list[dict]:
    """Validate/normalize image payloads to
    [{"filename", "content" (raw bytes)}], enforcing the count and
    total-size caps."""
    if not inline_images:
        return []
    if isinstance(inline_images, dict):
        inline_images = [
            {"filename": name, "content": content}
            for name, content in inline_images.items()
        ]
    normalized: list[dict] = []
    total = 0
    for item in inline_images:
        if not isinstance(item, dict):
            continue
        filename = str(item.get("filename") or "").strip()
        content = item.get("content")
        if isinstance(content, str):
            try:
                content = base64.b64decode(
                    content + "=" * (-len(content) % 4)
                )
            except Exception as exc:  # bad base64 from the model
                raise GoogleError(
                    f"The image '{filename}' is not valid base64"
                ) from exc
        if not filename or not isinstance(content, (bytes, bytearray)):
            continue
        content = bytes(content)
        total += len(content)
        if total > MAX_INLINE_IMAGE_TOTAL_BYTES:
            raise GoogleError(
                "The inline images are too large to email (over "
                f"{MAX_INLINE_IMAGE_TOTAL_BYTES // (1024 * 1024)} MB)"
            )
        normalized.append({"filename": filename, "content": content})
        if len(normalized) >= MAX_INLINE_IMAGES:
            break
    return normalized


def _attach_inline_images(html_body: str, images: list[dict]) -> tuple[str, set]:
    """Point every <img src="..."> that names one of the attached files
    at its cid: instead — local placeholders (a generated picture's saved
    filename, a /api/chat/... path) render directly in the inbox, while
    real http(s) URLs (web-search images) are left untouched.

    Returns the rewritten body plus the filenames that are now
    referenced, so the caller can append any unreferenced image (it
    would otherwise ride along invisibly)."""
    if not images:
        return html_body, set()
    by_name = {
        item["filename"].rsplit("/", 1)[-1].lower(): item
        for item in images
    }
    used: set = set()

    def _swap(match: "re.Match") -> str:
        src = match.group(2).strip()
        if src.lower().startswith(("http://", "https://", "cid:", "data:")):
            return match.group(0)
        name = src.rsplit("/", 1)[-1].split("?")[0].lower()
        item = by_name.get(name)
        if item is None:
            return match.group(0)
        used.add(name)
        return f"{match.group(1)}cid:{_safe_content_id(item['filename'])}{match.group(3)}"

    return _IMG_SRC_RE.sub(_swap, html_body), used


def build_gmail_raw_message(
    to_email: str,
    subject: str,
    body: str,
    cc: str = "",
    is_html: bool = False,
    inline_images=None,
    extra_headers: dict | None = None,
) -> tuple[dict, str]:
    """Build the Gmail API ``{"raw": ...}`` payload.

    Plain bodies stay a single text/plain part. HTML bodies (is_html
    set by the model, or auto-detected from real tags) become
    multipart/alternative with a stripped-text fallback, and inline
    images upgrade the structure to multipart/related with a cid:
    part per image so generated pictures render inside the email.

    Returns ``(payload, content_type)`` where content_type is "html" or
    "text" — callers surface it so the chat can say which one went out.
    """
    images = _normalize_inline_images(inline_images)
    auto_html = bool(is_html) or _looks_like_html(body)
    extra_headers = extra_headers or {}

    if not auto_html and not images:
        message = MIMEText(body, "plain", "utf-8")
        content_type = "text"
    else:
        content_type = "html" if auto_html else "text"
        html_body = body
        if not auto_html:
            # Plain body plus attached pictures: wrap the text in minimal
            # HTML so the images can sit inline under it.
            html_body = (
                "<div>" + html_lib.escape(body).replace("\n", "<br>") + "</div>"
            )
        html_body, referenced = _attach_inline_images(html_body, images)
        # Any attached image the body never referenced is appended, or
        # it would ride along as an invisible orphan part.
        for item in images:
            stem = item["filename"].rsplit("/", 1)[-1].lower()
            if stem in referenced:
                continue
            html_body += (
                f'<div><img src="cid:{_safe_content_id(item["filename"])}" '
                'style="max-width:100%"></div>'
            )

        if images:
            message = MIMEMultipart("related")
            alternative = MIMEMultipart("alternative")
            alternative.attach(MIMEText(_strip_html(html_body), "plain", "utf-8"))
            alternative.attach(MIMEText(html_body, "html", "utf-8"))
            message.attach(alternative)
            for item in images:
                image = MIMEImage(item["content"])
                filename = item["filename"].rsplit("/", 1)[-1]
                image.add_header(
                    "Content-Disposition", f'inline; filename="{filename}"'
                )
                image.add_header("Content-ID", f"<{_safe_content_id(filename)}>")
                message.attach(image)
        else:
            message = MIMEMultipart("alternative")
            message.attach(MIMEText(_strip_html(html_body), "plain", "utf-8"))
            message.attach(MIMEText(html_body, "html", "utf-8"))

    message["To"] = to_email
    if cc:
        message["Cc"] = cc
    message["Subject"] = subject
    for header, value in extra_headers.items():
        if header and value:
            message[header] = value

    raw = base64.urlsafe_b64encode(message.as_bytes()).decode("utf-8")
    return {"raw": raw}, content_type


def _parse_inline_images_param(images_json: str) -> list[dict]:
    """Parse the MCP tool's 'images' parameter (a JSON array of
    {"filename", "content_base64"}) into client payloads."""
    text = (images_json or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except ValueError:
        raise GoogleError(
            "'images' must be a JSON array like "
            '[{"filename": "chart.png", "content_base64": "..."}]'
        )
    if not isinstance(parsed, list):
        raise GoogleError("'images' must be a JSON array of image objects")
    return [
        {"filename": item.get("filename"), "content": item.get("content_base64")}
        for item in parsed
        if isinstance(item, dict)
    ]


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
        if isinstance(body, dict):
            detail = body.get("error", {})
            if isinstance(detail, dict) and detail.get("message"):
                return str(detail["message"])[:500]
            if isinstance(detail, str):
                return detail[:500]
    except ValueError:
        pass
    return response.text[:200]


def normalize_timestamp(value: str) -> str:
    """Accept the timestamp shapes a model actually types and return one
    RFC3339 UTC string: YYYY-MM-DD, YYYY-MM-DDTHH:MM, a full RFC3339 with
    offset, or an already-Zulu value."""
    if not isinstance(value, str):
        raise GoogleError("Timestamps must be strings")
    value = value.strip()
    if _DATE_ONLY.fullmatch(value):
        return f"{value}T00:00:00Z"
    if _MINUTE_PRECISION.fullmatch(value):
        return f"{value}:00Z"
    if _DATE_ONLY.fullmatch(value[:10]) and len(value) > 10:
        # Full RFC3339 (with Z or an offset) passes through untouched;
        # a bare seconds value without a zone is read as UTC.
        if value.endswith(("Z", "z")) or re.search(r"[+-]\d{2}:\d{2}$", value):
            return value
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", value):
            return f"{value}Z"
    raise GoogleError(
        "Timestamps must look like 2026-12-31, 2026-12-31T15:00, or a full "
        "RFC3339 time such as 2026-12-31T15:00:00Z"
    )


def _event_time(value: str) -> dict:
    """One Google Calendar start/end: a date-only value becomes an all-day
    event ({'date': ...}), anything else a timed one ({'dateTime': ...})."""
    value = value.strip()
    if _DATE_ONLY.fullmatch(value):
        return {"date": value}
    return {"dateTime": normalize_timestamp(value)}


def _next_date(value: str) -> str:
    day = datetime.strptime(value, "%Y-%m-%d") + timedelta(days=1)
    return day.strftime("%Y-%m-%d")


def _plus_one_hour(value: str) -> str:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (parsed + timedelta(hours=1)).astimezone(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _html_to_text(html: str) -> str:
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</(p|div|tr)>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _b64url_decode(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def _decode_text(data: str) -> str:
    return _b64url_decode(data).decode("utf-8", errors="replace")


def _header(payload: dict, name: str) -> str:
    for header in payload.get("headers", []) or []:
        if isinstance(header, dict) and str(
            header.get("name", "")
        ).casefold() == name.casefold():
            return str(header.get("value", ""))
    return ""


def _extract_body(payload: dict) -> str:
    """The readable text of one Gmail message: plain text preferred, HTML
    stripped as a fallback, nested multipart walked depth-first."""

    plain = ""
    html = ""

    def walk(part):
        nonlocal plain, html
        if not isinstance(part, dict):
            return
        body = part.get("body") or {}
        data = body.get("data")
        mime = str(part.get("mimeType", ""))
        if data and mime == "text/plain" and not plain:
            plain = _decode_text(data)
        elif data and mime == "text/html" and not html:
            html = _decode_text(data)
        for nested in part.get("parts", []) or []:
            walk(nested)

    walk(payload)
    if plain:
        return plain
    if html:
        return _html_to_text(html)
    return ""


def _split_recipients(value: str) -> list[str]:
    recipients = [
        candidate.strip()
        for candidate in re.split(r"[,;]", value or "")
        if candidate.strip()
    ]
    if not recipients:
        raise GoogleError("At least one recipient email address is required")
    if len(recipients) > MAX_EMAIL_RECIPIENTS:
        raise GoogleError(
            f"A message can address at most {MAX_EMAIL_RECIPIENTS} recipients"
        )
    for recipient in recipients:
        if "@" not in parseaddr(recipient)[1]:
            raise GoogleError(
                f"'{recipient}' does not look like an email address"
            )
    return recipients


class GoogleClient:
    """Small async Google REST client used by the Google workspace tools.

    Holds only a refresh token; the short-lived access token is acquired
    and cached on demand. All failures surface as :class:`GoogleError`
    with an actionable message ("log in with Google again" style), never a
    raw provider payload.
    """

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        refresh_token: str,
        account_email: str = "",
        http_client: httpx.AsyncClient | None = None,
    ):
        self.client_id = client_id
        self.client_secret = client_secret
        self.refresh_token = refresh_token
        self.account_email = account_email
        self._access_token = ""
        self._access_expires_at = 0.0
        self._client = http_client or httpx.AsyncClient(timeout=_CONNECT_TIMEOUT)

    async def aclose(self):
        await self._client.aclose()

    # --- auth -------------------------------------------------------------

    async def _acquire_access_token(self) -> str:
        if self._access_token and time.time() < self._access_expires_at - 60:
            return self._access_token
        if not self.refresh_token:
            raise GoogleError(
                "The Google account has no refresh token; log in with Google again"
            )
        response = await self._client.post(
            GOOGLE_TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "refresh_token": self.refresh_token,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
            },
        )
        if response.status_code != 200:
            raise GoogleError(
                "Google rejected the saved login"
                f" (HTTP {response.status_code}: {_error_detail(response)}); "
                "log in with Google again"
            )
        data = response.json()
        access_token = data.get("access_token")
        if not access_token:
            raise GoogleError("Google returned no access token; log in with Google again")
        try:
            expires_in = int(data.get("expires_in", 3600))
        except (TypeError, ValueError):
            expires_in = 3600
        self._access_token = access_token
        self._access_expires_at = time.time() + max(60, expires_in)
        return access_token

    async def _api(
        self,
        method: str,
        url: str,
        **kwargs,
    ) -> httpx.Response:
        token = await self._acquire_access_token()
        headers = dict(kwargs.pop("headers", {}) or {})
        headers["Authorization"] = f"Bearer {token}"
        response = await self._client.request(method, url, headers=headers, **kwargs)
        if response.status_code in (400, 401) and "invalid" in _error_detail(
            response
        ).lower():
            raise GoogleError(
                "Google rejected the saved login; log in with Google again"
            )
        if response.status_code == 401:
            raise GoogleError(
                "Google rejected the access token; log in with Google again"
            )
        if response.status_code == 403:
            detail = _error_detail(response)
            if "scope" in detail.lower():
                raise GoogleError(
                    "The Google account has not granted the needed permission "
                    "scope; log in with Google again and accept the requested "
                    "permissions"
                )
            raise GoogleError(f"Google returned 403: {detail}")
        if response.status_code >= 400:
            raise GoogleError(
                f"Google request failed (HTTP {response.status_code}): "
                f"{_error_detail(response)}"
            )
        return response

    # --- Gmail ------------------------------------------------------------

    async def gmail_search(self, query: str, max_results: int = 10) -> dict:
        query = (query or "").strip()
        if not query:
            raise GoogleError("The Gmail search query must not be empty")
        try:
            max_results = max(1, min(int(max_results), MAX_MAIL_RESULTS))
        except (TypeError, ValueError):
            max_results = 10

        listing = await self._api(
            "GET",
            f"{GMAIL_API_BASE}/messages",
            params={"q": query, "maxResults": max_results},
        )
        ids = [
            item.get("id")
            for item in (listing.json().get("messages") or [])
            if isinstance(item, dict) and item.get("id")
        ][:max_results]

        async def fetch_summary(message_id: str) -> dict:
            response = await self._api(
                "GET",
                f"{GMAIL_API_BASE}/messages/{message_id}",
                params={
                    "format": "metadata",
                    "metadataHeaders": ["From", "Subject", "Date"],
                },
            )
            payload = response.json()
            metadata = payload.get("payload") or {}
            return {
                "id": message_id,
                "from": _header(metadata, "From"),
                "subject": _header(metadata, "Subject"),
                "date": _header(metadata, "Date"),
                "snippet": str(payload.get("snippet") or ""),
            }

        semaphore = asyncio.Semaphore(5)

        async def bounded(message_id: str) -> dict:
            async with semaphore:
                try:
                    return await fetch_summary(message_id)
                except GoogleError as exc:
                    return {"id": message_id, "error": str(exc)}

        messages = await asyncio.gather(*(bounded(i) for i in ids))
        return {
            "query": query,
            "count": len(messages),
            "messages": list(messages),
        }

    async def gmail_read(
        self, message_id: str, max_chars: int = MAX_MESSAGE_CHARS
    ) -> dict:
        message_id = (message_id or "").strip()
        if not message_id:
            raise GoogleError("A Gmail message id is required")
        try:
            max_chars = max(200, min(int(max_chars), MAX_MESSAGE_CHARS))
        except (TypeError, ValueError):
            max_chars = MAX_MESSAGE_CHARS
        response = await self._api(
            "GET",
            f"{GMAIL_API_BASE}/messages/{message_id}",
            params={"format": "full"},
        )
        message = response.json()
        payload = message.get("payload") or {}
        body = _extract_body(payload)
        truncated = len(body) > max_chars
        return {
            "id": message.get("id") or message_id,
            "from": _header(payload, "From"),
            "to": _header(payload, "To"),
            "subject": _header(payload, "Subject"),
            "date": _header(payload, "Date"),
            "snippet": str(message.get("snippet") or ""),
            "body": body[:max_chars],
            "truncated": truncated,
        }

    async def gmail_send(
        self,
        to: str,
        subject: str,
        body: str,
        cc: str = "",
        is_html: bool = False,
        inline_images=None,
    ) -> dict:
        recipients = _split_recipients(to)
        cc_recipients = _split_recipients(cc) if (cc or "").strip() else []
        subject = (subject or "").strip()[:MAX_SUBJECT_CHARS]
        if not subject:
            raise GoogleError("The email subject must not be empty")
        body = body or ""
        if not body.strip():
            raise GoogleError("The email body must not be empty")
        if len(body) > MAX_BODY_CHARS:
            body = body[:MAX_BODY_CHARS]

        # HTML bodies (flagged by the model or auto-detected) go out as
        # multipart/alternative with a plain fallback; inline images ride
        # along as related cid: parts so they render in the inbox.
        raw_payload, content_type = build_gmail_raw_message(
            ", ".join(recipients),
            subject,
            body,
            cc=", ".join(cc_recipients),
            is_html=is_html,
            inline_images=inline_images,
        )

        response = await self._api(
            "POST", f"{GMAIL_API_BASE}/messages/send", json=raw_payload
        )
        sent = response.json()
        return {
            "sent": True,
            "to": recipients,
            "cc": cc_recipients,
            "subject": subject,
            "content_type": content_type,
            "message_id": sent.get("id"),
            "thread_id": sent.get("threadId"),
        }

    async def gmail_reply(
        self, message_id: str, body: str, is_html: bool = False
    ) -> dict:
        message_id = (message_id or "").strip()
        if not message_id:
            raise GoogleError("A Gmail message id to reply to is required")
        body = body or ""
        if not body.strip():
            raise GoogleError("The reply body must not be empty")
        if len(body) > MAX_BODY_CHARS:
            body = body[:MAX_BODY_CHARS]

        response = await self._api(
            "GET",
            f"{GMAIL_API_BASE}/messages/{message_id}",
            params={
                "format": "metadata",
                "metadataHeaders": [
                    "From",
                    "Subject",
                    "Message-ID",
                    "References",
                ],
            },
        )
        metadata = (response.json().get("payload") or {})
        reply_to = _header(metadata, "From")
        if "@" not in parseaddr(reply_to)[1]:
            raise GoogleError(
                "The original message has no usable reply address"
            )
        subject = _header(metadata, "Subject") or "(no subject)"
        if not subject.lower().startswith("re:"):
            subject = f"Re: {subject}"
        original_message_id = _header(metadata, "Message-ID")
        references = _header(metadata, "References")

        raw_payload, content_type = build_gmail_raw_message(
            reply_to,
            subject[:MAX_SUBJECT_CHARS],
            body,
            is_html=is_html,
            extra_headers={
                "In-Reply-To": original_message_id,
                "References": " ".join(
                    part
                    for part in (references, original_message_id)
                    if part
                ),
            },
        )

        response = await self._api(
            "POST", f"{GMAIL_API_BASE}/messages/send", json=raw_payload
        )
        sent = response.json()
        return {
            "sent": True,
            "to": reply_to,
            "subject": subject,
            "content_type": content_type,
            "message_id": sent.get("id"),
            "thread_id": sent.get("threadId"),
        }

    # --- Google Tasks -----------------------------------------------------

    async def tasks_list(self, max_results: int = 25) -> dict:
        try:
            max_results = max(1, min(int(max_results), MAX_TASKS_RESULTS))
        except (TypeError, ValueError):
            max_results = 25
        response = await self._api(
            "GET",
            f"{TASKS_API_BASE}/lists/@default/tasks",
            params={"showCompleted": "true", "maxResults": max_results},
        )
        items = response.json().get("items") or []
        tasks = []
        for item in items:
            if not isinstance(item, dict):
                continue
            tasks.append({
                "id": item.get("id"),
                "title": item.get("title"),
                "status": item.get("status"),
                "due": item.get("due"),
                "notes": (item.get("notes") or "")[:500],
            })
        return {"count": len(tasks), "tasks": tasks}

    async def tasks_create(
        self, title: str, notes: str = "", due: str = ""
    ) -> dict:
        title = (title or "").strip()[:MAX_FIELD_CHARS]
        if not title:
            raise GoogleError("The task title must not be empty")
        task: dict = {"title": title}
        notes = (notes or "").strip()
        if notes:
            task["notes"] = notes[:MAX_NOTES_CHARS]
        if (due or "").strip():
            task["due"] = normalize_timestamp(due)
        response = await self._api(
            "POST", f"{TASKS_API_BASE}/lists/@default/tasks", json=task
        )
        created = response.json()
        return {
            "created": True,
            "id": created.get("id"),
            "title": created.get("title"),
            "status": created.get("status"),
            "due": created.get("due"),
        }

    async def tasks_complete(self, task_id: str) -> dict:
        task_id = (task_id or "").strip()
        if not task_id:
            raise GoogleError("A Google Task id is required")
        response = await self._api(
            "PATCH",
            f"{TASKS_API_BASE}/lists/@default/tasks/{task_id}",
            json={"id": task_id, "status": "completed"},
        )
        updated = response.json()
        return {
            "completed": updated.get("status") == "completed",
            "id": updated.get("id"),
            "title": updated.get("title"),
            "status": updated.get("status"),
        }

    # --- Google Calendar --------------------------------------------------

    async def calendar_list_events(
        self, max_results: int = 10, days: int = DEFAULT_LIST_DAYS
    ) -> dict:
        try:
            max_results = max(1, min(int(max_results), MAX_EVENT_RESULTS))
        except (TypeError, ValueError):
            max_results = 10
        try:
            days = max(1, min(int(days), MAX_LIST_DAYS))
        except (TypeError, ValueError):
            days = DEFAULT_LIST_DAYS
        now = datetime.now(timezone.utc)
        params = {
            "timeMin": now.isoformat(),
            "maxResults": max_results,
            "singleEvents": "true",
            "orderBy": "startTime",
        }
        if days:
            params["timeMax"] = (now + timedelta(days=days)).isoformat()
        response = await self._api(
            "GET", f"{CALENDAR_API_BASE}/calendars/primary/events", params=params
        )
        events = []
        for item in response.json().get("items") or []:
            if not isinstance(item, dict):
                continue
            events.append({
                "id": item.get("id"),
                "summary": item.get("summary"),
                "start": item.get("start"),
                "end": item.get("end"),
                "location": (item.get("location") or "")[:MAX_FIELD_CHARS],
                "description": (
                    item.get("description") or ""
                )[:MAX_FIELD_CHARS],
            })
        return {"count": len(events), "events": events}

    async def calendar_create_event(
        self,
        title: str,
        start: str,
        end: str = "",
        description: str = "",
        location: str = "",
    ) -> dict:
        title = (title or "").strip()[:MAX_FIELD_CHARS]
        if not title:
            raise GoogleError("The event title must not be empty")
        if not (start or "").strip():
            raise GoogleError("The event start is required")
        start_value = start.strip()
        start_time = _event_time(start_value)
        if end.strip():
            end_time = _event_time(end)
        elif "date" in start_time:
            end_time = {"date": _next_date(start_time["date"])}
        else:
            end_time = {"dateTime": _plus_one_hour(start_time["dateTime"])}

        event: dict = {"summary": title, "start": start_time, "end": end_time}
        if (description or "").strip():
            event["description"] = description.strip()[:MAX_NOTES_CHARS]
        if (location or "").strip():
            event["location"] = location.strip()[:MAX_FIELD_CHARS]

        response = await self._api(
            "POST", f"{CALENDAR_API_BASE}/calendars/primary/events", json=event
        )
        created = response.json()
        return {
            "created": True,
            "id": created.get("id"),
            "summary": created.get("summary"),
            "start": created.get("start"),
            "end": created.get("end"),
            "html_link": created.get("htmlLink"),
        }


# --- OAuth helpers used by the FastAPI app ---------------------------------


def build_google_auth_url(
    client_id: str, redirect_uri: str, state: str
) -> str:
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": GOOGLE_SCOPE_STRING,
        "access_type": "offline",
        "include_granted_scopes": "true",
        # consent keeps the refresh token fresh on every login, and
        # select_account makes Google open the account picker first —
        # on phones the device's already-logged-in Google accounts show
        # as one-tap choices instead of a fresh "enter your email" form.
        "prompt": "consent select_account",
        "state": state,
    }
    return f"{GOOGLE_AUTH_URL}?{urlencode(params)}"


async def exchange_code_for_tokens(
    code: str, client_id: str, client_secret: str, redirect_uri: str
) -> dict:
    async with httpx.AsyncClient(timeout=_CONNECT_TIMEOUT) as client:
        response = await client.post(
            GOOGLE_TOKEN_URL,
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
        )
    if response.status_code != 200:
        raise GoogleError(
            "Google did not accept the login code"
            f" (HTTP {response.status_code}: {_error_detail(response)})"
        )
    token_data = response.json()
    if not token_data.get("access_token"):
        raise GoogleError("Google returned no access token")
    return token_data


async def fetch_google_userinfo(access_token: str) -> dict:
    async with httpx.AsyncClient(timeout=_CONNECT_TIMEOUT) as client:
        response = await client.get(
            GOOGLE_USERINFO_URL,
            headers={"Authorization": f"Bearer {access_token}"},
        )
    if response.status_code != 200:
        raise GoogleError(
            "Could not read the Google account profile"
            f" (HTTP {response.status_code}: {_error_detail(response)})"
        )
    userinfo = response.json()
    if not isinstance(userinfo, dict) or not userinfo.get("email"):
        raise GoogleError("Google returned no account email")
    return userinfo


# --- MCP registration ------------------------------------------------------


def connection_from_environment() -> GoogleClient | None:
    """Build the Google client from TAUT_GOOGLE_* env vars, or None when
    the run has no connected Google account (mirrors the GitHub plugin's
    connection_from_environment)."""
    client_id = os.getenv("TAUT_GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.getenv("TAUT_GOOGLE_CLIENT_SECRET", "").strip()
    refresh_token = os.getenv("TAUT_GOOGLE_REFRESH_TOKEN", "").strip()
    account_email = os.getenv("TAUT_GOOGLE_ACCOUNT_EMAIL", "").strip()
    if not client_id or not client_secret or not refresh_token:
        return None
    return GoogleClient(
        client_id, client_secret, refresh_token, account_email
    )


def register_google_tools(mcp: FastMCP):
    """Register Gmail / Tasks / Calendar tools when a Google account is
    connected for this run."""
    connection = connection_from_environment()
    if connection is None:
        return None
    client = connection

    @mcp.tool()
    async def gmail_search(query: str, max_results: int = 10) -> dict:
        """Search the signed-in user's Gmail and list matching messages.

        Use Gmail search operators, e.g. 'from:boss@gmail.com report' or
        'subject:invoice has:attachment newer_than:7d'. Returns each
        message's id, sender, subject, date, and snippet.
        """
        return await client.gmail_search(query, max_results=max_results)

    @mcp.tool()
    async def gmail_read(message_id: str, max_chars: int = 20000) -> dict:
        """Read one Gmail message in full (headers plus readable body).

        Pass the id returned by gmail_search.
        """
        return await client.gmail_read(message_id, max_chars=max_chars)

    @mcp.tool()
    async def gmail_send(
        to: str,
        subject: str,
        body: str,
        cc: str = "",
        is_html: bool = False,
        images: str = "",
    ) -> dict:
        """Send an email from the signed-in user's Gmail account.

        'to' accepts comma-separated addresses. Set is_html=True when
        'body' is formatted HTML (HTML is also auto-detected from real
        tags). 'images' is an optional JSON array like
        [{"filename": "chart.png", "content_base64": "..."}]; each
        image is embedded inline, and <img src="filename"> references
        in the body are rewritten to cid: so they render in the inbox.
        Only send when the user clearly asked you to send this email.
        """
        return await client.gmail_send(
            to,
            subject,
            body,
            cc=cc,
            is_html=is_html,
            inline_images=_parse_inline_images_param(images),
        )

    @mcp.tool()
    async def gmail_reply(
        message_id: str, body: str, is_html: bool = False
    ) -> dict:
        """Reply to one Gmail message, keeping it in its thread.

        Pass the id from gmail_search or gmail_read. Set is_html=True
        when the reply body is formatted HTML (auto-detected otherwise).
        """
        return await client.gmail_reply(message_id, body, is_html=is_html)

    @mcp.tool()
    async def tasks_list(max_results: int = 25) -> dict:
        """List the signed-in user's Google Tasks (default task list)."""
        return await client.tasks_list(max_results=max_results)

    @mcp.tool()
    async def tasks_create(
        title: str, notes: str = "", due: str = ""
    ) -> dict:
        """Create a Google Task on the signed-in user's default task list.

        'due' accepts a date (2026-12-31) or a full timestamp.
        """
        return await client.tasks_create(title, notes=notes, due=due)

    @mcp.tool()
    async def tasks_complete(task_id: str) -> dict:
        """Mark one Google Task as completed. Pass the id from tasks_list."""
        return await client.tasks_complete(task_id)

    @mcp.tool()
    async def calendar_list_events(
        max_results: int = 10, days: int = 31
    ) -> dict:
        """List the signed-in user's upcoming Google Calendar events.

        Covers the next 'days' days starting now.
        """
        return await client.calendar_list_events(
            max_results=max_results, days=days
        )

    @mcp.tool()
    async def calendar_create_event(
        title: str,
        start: str,
        end: str = "",
        description: str = "",
        location: str = "",
    ) -> dict:
        """Create an event on the signed-in user's primary Google Calendar.

        'start' and 'end' accept a date (2026-12-31, an all-day event) or
        a timestamp (2026-12-31T15:00). 'end' defaults to one hour after
        a timed start, or the next day for an all-day event.
        """
        return await client.calendar_create_event(
            title,
            start,
            end=end,
            description=description,
            location=location,
        )

    return connection
