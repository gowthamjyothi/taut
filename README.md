# TAUT agent previews

## Rendered chat and agent responses

Assistant replies render as markdown in both the chat and the agent
window: pipe tables become bordered tables, fenced code becomes a code
block with a language label and a **Copy** button (inline code, lists,
headings, quotes, and links render too). While a reply is still being
produced, a *thinking* pill with the live status shows in place of the
text, and it is replaced by the streaming response as soon as the first
tokens arrive. While a tool runs, its status line is live ("Searching
the web...") — when the run completes, the line flips to the past tense
("Searched the web.") so a finished step never reads as still running.
In the agent window the emitted plan is a collapsible
dropdown (progress count in the header, open while work remains) and
this run's tool calls render as status chips under the responses —
running tools pulse, completed ones go slate. The chat bubbles ride a
pure black background (`body { background: #000; }`): the user prompt
is a black bubble with a white rim and a soft white glow
(`0 0 14px #ffffff88`), and each assistant reply is its own black
bubble with the same white rim and a softer glow
(`0 0 14px #ffffff55`), both with 16px corners. The **Share** control
in the tab bar renders as an SVG icon (labeled for screen readers),
keeping its quiet-gray-on-black look until hover. The renderer escapes
every character of the model output before adding its own tags, so
responses can never inject HTML.

## ask_user: the model can ask when the prompt is unclear

Both the chat and the agent carry an `ask_user` tool. When a request is
unclear, confusing, or missing a detail that changes what the model
would do, it calls `ask_user` with one clear question (and up to five
clickable option pills) instead of guessing: the run suspends, a
question card appears in the chat / agent window, and the user's typed
or clicked answer — POSTed to `POST /api/chat/{id}/answer` or
`POST /api/agents/{id}/answer` — becomes the tool result, so the model
continues with the real answer. It may ask as many questions, one at a
time, as are genuinely needed. An unanswered question times out after
15 minutes and the model says what it could not do. On the agent side
the tool is listed through the MCP server's catalog and intercepted in
the task executor (`agents/manager._execute_task`); both lanes share one
registry (`agents/ask_user`).

## MCP servers: connect your own by URL — with or without auth

TAUT ships an MCP *server*; it is also an MCP *client*. Every user can
connect external MCP servers by URL (streamable HTTP or HTTP+SSE):
click **＋MCP** beside the attach button in the composer (or the **MCP
servers** link beside BYOK, or the entry in the Your Works dropdown),
enter a name and the server URL, and TAUT connects immediately — the
dialog reports how many tools it found. Those tools join every chat
request as `mcp__<server>__<tool>` functions the model calls like any
other tool, dispatched through `agents/mcp_client.py`. Unreachable
servers are skipped per turn with a note in the prompt instead of
failing the message; tool catalogs are cached per URL for five minutes.

Servers that require credentials work too: pick **Bearer token (API
key)**, **Basic (username + password)**, or **Custom header** (e.g.
`X-API-Key`) and fill in the secret — the connection is attempted with
it right away, so a rejected key is reported at add time. Authenticated
and non-authenticated servers sit side by side (the authenticated ones
show a 🔒 badge), and the credentials ride every catalog listing and
tool call for that server. They are stored in the `taut_mcp_servers`
table's `auth` column as JSON and never echoed back to any browser (the
list endpoint reports only `authenticated` + `auth_type`).

Servers persist in the `taut_mcp_servers` table. Create it once in
Supabase (SQL editor → New query):

```sql
create table if not exists taut_mcp_servers (
    email      text not null,
    name       text not null,
    url        text not null,
    auth       text,
    created_at timestamptz not null default now(),
    primary key (email, name)
);
```

The primary key makes re-adding a server under the same name an update
instead of a duplicate row, and `created_at` orders the list (newest
last). The `auth` column holds the credentials as JSON — a table
created before it existed just needs
`alter table taut_mcp_servers add column auth text;` (until then the
credentials work but stay in memory for the process). When the table
itself is missing, connected servers stay in memory for the process —
so the feature works either way, but a restart loses them: create the
table, then restart the service. RLS can stay off (TAUT's backend
connects with one key and does its own user authentication; a service
role key bypasses RLS anyway). Up to 10 servers per user; remove one
from the same dialog (`DELETE /api/mcp_servers/{name}`).

## Chat file uploads and read_file

The chat composer carries a **📎 attach button**: picked text files
POST to `POST /api/chat/{chat_id}/upload` (multipart) and land in the
chat's temporary file workspace — the same store `create_file` writes —
so they show in the Files tab, download through
`GET /api/chat/{chat_id}/file/{path}`, and appear in the next message's
system prompt as a file listing the model can `read_file` (the new
`read_file` chat tool returns one file's content, capped at 8,000
characters). Binary files are rejected with a clear message; the
per-file and per-chat caps of the file store apply.

## Agent plugins and the GitHub repository plugin

Agent capabilities are plugins, not hardcoded panels. The agent window's
**+ plugin** button opens a picker backed by `GET /api/plugins`; plugins are
added per agent from that menu, and a stored repository connection keeps the
GitHub tab visible for that agent. The frontend builds every plugin's tab
and panel from that catalog (a generic status panel for `auth.kind "none"`
plugins, an authorize link for `auth.kind "oauth"` plugins), so a new plugin
needs a `plugin_catalog()` entry and its tools — no per-plugin frontend code.
The per-agent selection is persisted with
the agent: `GET /api/agents/{agent_id}/plugins` reports the enabled plugins,
`POST /api/agents/{agent_id}/plugins` with `{"plugins": ["web"]}` stores
them, and the generic per-plugin route
`POST /api/agents/{agent_id}/plugins/{plugin_id}` with `{"enabled": true}`
toggles one catalog plugin (the picker calls it automatically, falling back
to the bulk sync on older backends, and the send, plan, and run-task
requests also accept a `plugins` array that is saved before the run starts).
Enabled plugins gate the optional MCP tools registered for the run — for
example the web plugin must be enabled for the agent to get `web_search` and
`web_read`; file tools are always available. The **Google Apps plugin**
(Gmail, Tasks, Calendar) is back in the picker too, so the agent tab carries
every app capability: files, the shared Chromium browser, GitHub, live web,
and the connected Google account. The Google tools register only when the
plugin is enabled **and** the signed-in user may use the stored Google
connection — the same rule as the chat's Google lane (inside a request only
a Google sign-in reaches it; a GitHub login with the same email gets
nothing, and a run with no request falls back to the stored per-account
consent). Its tools are the same nine MCP tools (`gmail_search`,
`gmail_read`, `gmail_send`, `gmail_reply`, `tasks_list`, `tasks_create`,
`tasks_complete`, `calendar_list_events`, `calendar_create_event`),
including the HTML mail and inline-image options. `GET /api/agents/{agent_id}/state`
reports the enabled plugins so a reload or another device restores the picker.
The GitHub plugin panel offers
**Sign in with the EntropyApp-agent GitHub App**, which runs the GitHub App
OAuth web flow through `GET /github/app/authorize` (optionally
`?agent=<agent_id>` so the browser returns to that agent afterwards) and
`GET /github/app/callback`. Set the app client secret in
`github_app_client_secret` (it falls back to `github_secret`); override the
client ID with `github_app_client_id`. The redirect URI sent to GitHub is
derived from the origin of each request (`x-forwarded-proto` and `Host`
headers, so a proxy at https://taut.twss.shop produces
`https://taut.twss.shop/github/app/callback` and local development produces
`http://localhost:8000/github/app/callback`); pin it with
`github_app_redirect_uri` when the proxy does not forward those headers.
GitHub only accepts redirect URIs registered on the App, so every origin
users sign in from must be listed in the GitHub App settings (GitHub Apps
allow up to ten callback URLs).
GitHub App user tokens expire (typically after 8 hours), so the session
refreshes them from the stored refresh token when connecting a repository;
the classic OAuth sign-in (`/api/github`) and personal access tokens remain
available as fallbacks.

A GitHub App user access token only reaches repositories where the App is
installed — the OAuth `repo` scope does not apply to GitHub Apps. After
sign-in, `GET /api/github/app/repositories` lists the repositories the App
can reach for this user (`signed_in`, `needs_install`, `repositories`,
`listing_available`, and `install_url`). `needs_install` is the flag the
GitHub tab acts on: it shows one primary **Install & Connect GitHub** button
pointing at `install_url` (slug override `github_app_slug`) instead of
requiring the manual owner/name + token form, and it refreshes the list
automatically when the browser returns from the install. The repositories
themselves render with one-click connect; connecting a repository the App
cannot reach fails with a 400 that points at the install page, and the App
needs the repository Contents read & write permission for `github_push`.

After someone installs the App, GitHub redirects the browser to the App's
registered setup/callback URL with `installation_id` and `setup_action` (and
no OAuth state, because that flow starts on github.com). With "Request user
authorization (OAuth) during installation" enabled on the App, that redirect
carries a one-time code too, and the callback exchanges it and signs the user
in in the same pass — one click for a brand-new user. If the exchange fails
(for example when the derived redirect URI misses the registered callback
URL), the callback falls back to the state-based sign-in at
`/github/app/authorize`, and a redirect without a code goes there directly,
so installing the App never dead-ends in a "state mismatch" error. Codes
GitHub itself initiated (install-time user authorization for an account
that had the App installed but not yet authorized: a code with no state
and no install parameters) are never exchanged either; the callback
restarts the state-based sign-in, which GitHub completes instantly for the
now-authorized account, so signing in with a second GitHub account works
after one invisible extra bounce.

The state-based sign-in also self-heals: if GitHub redirects back with a
state the session does not recognize (a dropped session cookie, a server
restart, or a second authorize tab overwriting it), the callback restarts
the sign-in once instead of failing. Only when the retried sign-in still
cannot be verified does it show a plain-HTML page explaining that cookies
are required. Two settings make those cookies reliable: `SESSION_SECRET`
must be a fixed value shared by every server instance (Render sets it via
`render.yaml`; a random per-process secret breaks the sign-in whenever the
server restarts or scales), and `SESSION_COOKIE_SECURE=true` is correct only
for an HTTPS deployment — a server reached over plain `http://localhost`
must leave it unset, or the browser silently drops every session cookie.

**Deploying behind a domain (for example https://taut.twss.shop):** in the
GitHub App settings (GitHub → Settings → Developer settings → GitHub Apps
→ EntropyApp-agent) add `https://taut.twss.shop/github/app/callback` to the
callback URLs — leave `http://localhost:8000/github/app/callback` listed
too if you also develop locally — and set the setup URL to
`https://taut.twss.shop/github/app/callback` so the post-install redirect
lands back in the app instead of on localhost.

Each agent can connect one GitHub repository from the plugin panel. Use
`POST /api/agents/{agent_id}/github/connect` with an `owner/name` repository
(and optionally a branch and a personal access token with `repo` scope), or the
form in the agent's GitHub tab. Connecting validates
repo and branch access, stores the connection with the agent, and immediately
loads the repository files into the agent workspace.

The agent then works on those files with the normal MCP file tools, and three
GitHub tools are added to the harness: `github_status` (connection and last
sync summary), `github_pull` (download the repository tarball into the
workspace; `replace` clears the workspace first, `merge` overlays), and
`github_push` with a commit message, which commits modified, new, and deleted
files to the connected branch as one commit through the GitHub Git Data API.
`GET /api/agents/{agent_id}/github` reports the connection, and
`POST /api/agents/{agent_id}/github/pull` plus
`POST /api/agents/{agent_id}/github/push` with `commit_message` run the same
operations from the UI. `POST /api/agents/{agent_id}/github/disconnect`
removes the connection. A pull records the synced commit in
`.taut/github-sync.json` inside the workspace; a push refuses to run if the
remote branch moved after the last pull, so repository history is never
overwritten silently. Repository archives and pushes are size- and
file-count-bounded, and tool output stays capped so repository contents never
consume the agent context budget.

The access token is stored in the agent's saved state (Supabase `taut_projects`),
never returned by status endpoints, never exposed to the model, and redacted
from MCP stderr logs. Rotate or revoke it if it leaks, or disconnect the
repository to delete it.

Agent runs use **MED** reasoning by default. The selected effort is passed to both
planning and implementation, whose system instructions require completing the
requested work and reporting only verified results.

The executor's tool loop is bounded by effort-scaled round budgets
(`AGENT_ROUND_BUDGETS`: low 12, medium 36, high 60 tool rounds). A round
averages a few seconds — one model call plus its tool runs — so the default
medium effort keeps a healthy task working for about **two to three
minutes** before the forced final-answer round, and single tool runs got
the same range: `run_check` now defaults to the full 180-second allowance
(previously 120s), so a slow pytest or unittest run is no longer cut off
at two minutes. The no-progress and consecutive-failure guards still stop a
spinning model regardless of the budget.

Each agent's working files are restored from its private Supabase Storage
checkpoint into `backend/workspaces/<agent_id>/`. MCP file operations use only
that local directory, and every successful file mutation is checkpointed back
to Supabase. Use **Save checkpoint** to create a named checkpoint manually.
When planning, execution, or a manual checkpoint is finished and no preview is
running, TAUT checkpoints the workspace and removes its local directory. The
next operation restores it from Supabase; the Files tab reads the saved copy.
These local workspaces are ignored by Git.

Local workspaces are a least-recently-used cache capped at five directories
(`TAUT_MAX_LOCAL_WORKSPACES`): when a sixth agent loads its workspace, the
oldest non-running one is evicted, and a startup sweep drops the stale ones
left behind by crashed runs. Because every checkpoint lives in Supabase, an
evicted agent's workspace is simply restored on its next run. Workspaces of
running agents, in-flight operations, and live local previews are never
evicted. `GET /api/workspaces` lists the user's cached workspaces (size, last
use, whether protected), and `POST /api/workspaces/prune` evicts the user's
least-recently-used workspaces beyond `{"max_workspaces": n}` (the instance
default when omitted, everything unused when 0).

A checkpoint whose Supabase upload is rejected (for example by a WAF block
page) no longer stops the agent run: the loop logs the failure, emits a
`workspace_checkpoint_failed` event, keeps the previous snapshot, and retries
on the next mutation, while the finished work stays in the local workspace.

The existing **Send** flow plans and executes the full request. For separate
task control, `POST /api/agents/{agent_id}/plan` stores a plan without running
it, and `POST /api/agents/{agent_id}/tasks/{task_id}/run` streams one selected
task. The plan view exposes a **Run task** action for each pending task.
Planning and task execution stream user-facing progress and the actionable plan
to the agent page. The context meter shows an approximate token estimate against
a 48,000-token working budget by default. Set
`TAUT_AGENT_CONTEXT_WINDOW_TOKENS` to a value from 4,096 to 128,000 to tune it
for the configured model. Older complete tool-call rounds are dropped when
needed, and oversized tool output is clipped. This is a working-context estimate,
not the provider's exact tokenizer or model limit. Private chain-of-thought is
not shown. The activity panel reports each tool as it starts and completes,
without exposing file contents or internal reasoning.

The local MCP harness exposes recursive file listing, bounded/ranged reads,
`search_files`, `read_selected`, exact-block `apply_patch`, `report_progress`,
file writes/deletes, and bounded `run_check` options (`python-compile`, `python-unittest`, and
`pytest`). The check choice is schema-constrained, and recoverable tool errors
are returned to the model so it can correct the call rather than immediately
blocking the task. It does not expose an unrestricted shell. Tool outputs are
capped to keep irrelevant file contents from consuming the agent context. Unit tests and
pytest execute project code with the backend user's permissions, so use them
only for workspaces you trust.

After a successful run, TAUT automatically starts a local preview when it finds
a root or `frontend/` `package.json` with a `dev` or `start` script, or a root/
`frontend/` `index.html`. Preview dependencies are installed in the local agent
workspace, and the preview binds to `127.0.0.1`. It appears in the agent's
**Browser** tab; use **Open preview in a new tab** if the app cannot be embedded.
Selecting **Browser** also starts a detected preview for an existing workspace.
Use the preview controls to stop it; selecting **Browser** starts it again.
While an agent is running, the
composer switches from **Send** to **Stop agent**. Agent messages, task state,
and file checkpoints remain associated with that agent ID and refresh while
its run is active.

Small, single-scope requests use a focused one-step task instead of a separate
planner call. Multi-part requests and work involving a backend, API, database,
authentication, or deployment use the planner and execute its saved tasks in
order. Plans, task statuses, and completed outputs are persisted per agent.
After reloading an agent, use **Resume saved plan** or resend the original
request to continue from unfinished tasks; completed tasks and their outputs
are reused rather than planned or executed again. **Plan tasks** remains
available when an explicit plan is wanted. Each execution automatically adds
the persisted plan statuses, blockers, completed-task outputs, and original
request to the agent context; this memory is derived from the agent's saved
state and does not need to be pasted manually.

Vercel Sandbox support has been removed. All previews — local and cloud —
now run with the backend user's operating-system permissions and are
served through TAUT's own domain via the authenticated
`/preview/{agent_id}/` reverse proxy; only run workspaces and dependency
scripts you trust.

## The shared Chromium browser

TAUT runs one long-lived headless Chromium (Playwright) owned by the
backend. It is free, needs no Vercel tokens, and works on any host —
including Render — because it needs no display.

* **Agent browser tools** — whenever the daemon is up, every agent run
  gets the browser tool set: `browser_open` (any public URL, like a real
  browser), `browser_search` (search the web in a live tab),
  `browser_read_page` (condensed page text), tabs, click, fill, scroll,
  console errors, and Gmail (`browser_gmail_status`, `browser_gmail_send`).
* **Live view** — the Browser tab in the agent window streams the active
  tab as live frames (CDP screencast over SSE): the user sees everything
  the agent does, and can click, scroll, and type into the view to take
  over — for example to sign into Gmail once. The persistent browser
  profile keeps that login for the agent's later `browser_gmail_send`.
* **Token discipline** — every tool response is capped: 40 elements per
  read, 4,000 characters per page read, 8 search results, 20 console
  errors; screenshots are saved as workspace files instead of base64 in
  the model context.
* **Auto-open previews** — when a preview starts it opens automatically
  in a Chromium tab, so the agent always has it and the user always sees
  it.

The browser daemon starts in the background while the web server binds
its port immediately, so a slow Chromium launch can never stall a
deploy. If the host's build never downloaded Chromium (for example a
manually configured Render service), the daemon downloads it on first
boot and retries; if Chromium truly cannot launch, TAUT keeps serving
and every browser route reports why it is unavailable.

Local previews execute project commands with the backend user's
operating-system permissions; only run workspaces and dependency scripts
you trust.

LLM requests use the same `base_url` and `LLM_MODEL` with round-robin key
selection across configured `api_key`, legacy `api_key1`, and `api_key2`
settings. For an explicit transient 429 rate-limit response, the request
retries once on each other configured key and streams a status update. Billing,
free-tier, and exhausted-quota errors are not retried on another key; configure
valid capacity rather than using key rotation to bypass provider allowances.

## Bring your own keys (BYOK)

The **Your Works** dropdown in the header has two entries: **Your Works**
(the token-usage dashboard) and **BYOK** (your own api keys and base urls).
The BYOK page saves any number of OpenAI-compatible providers — each one a
base url, a model name, and as many api keys as you have — in the `taut_byok`
table for the signed-in user. Create the table once in Supabase:

```sql
create table if not exists taut_byok (
    email text primary key,
    providers jsonb not null default '[]'::jsonb
);
alter table taut_byok enable row level security;
create policy "users read and write their own providers" on taut_byok
    for all using (email = auth.jwt() ->> 'email');
```

Saving is all it takes: every chat, agent run, plan, task run, and chat or
agent title request now runs on the user's own pool instead of TAUT's
`os.getenv`-configured key. Each (base url, api key) pair becomes one entry in
a round-robin pool, so the keys and base urls are load balanced — more keys
or more providers means more parallel capacity and faster runs, a 429 cools
down just that entry while the request fails over to the next one, and each
request carries the model of whichever provider serves it. The per-user
client is cached so the rotation and cooldowns carry across requests, and a
save or clear invalidates it immediately. The model label above the chat and
agent text areas reports the active pool: every distinct model the user saved
("yours, N keys load balanced"), or TAUT's own model when no providers are
saved.

**Use TAUT default** on the BYOK page forgets the saved providers and
everything runs on TAUT's own key again. Provider details are stored for the
user and returned only to that user's authenticated session, exactly like
their chats and agents; rotate or clear them there. The 48,000-token working
context budget applies to every request regardless of which provider or key
served it.

To let an agent inspect, click, and check console errors in a running preview,
nothing extra is required — the shared Chromium browser daemon starts lazily
on the first browser request (opening the Browser tab, running a preview, or
an agent browser check) and is torn down again after
`TAUT_BROWSER_IDLE_SHUTDOWN_SECONDS` of idle time, so a 512MB instance only
holds Chromium's memory while the browser is actually used. Ask the agent to
check the app in the browser; its navigation is restricted to the preview
origin during those checks, while `browser_open` and `browser_search` reach
the public internet. The daemon needs `playwright install chromium` once on
the host (Render's build command does this automatically).

## Google: Login with Google, Gmail, Tasks, and Calendar

The auth page offers **Login with Google** next to Login with GitHub. The
Google tools (`gmail_search`, `gmail_read`, `gmail_send`, `gmail_reply`,
`tasks_list`, `tasks_create`, `tasks_complete`, `calendar_list_events`,
and `calendar_create_event` — the Gmail MCP server's own toolset) are
**normal chat tools**:

- **The main chat carries them directly.** Ask in the plain chat —
  "send an email for me: To …, Subject …, Body …", "create a Google
  Task", "what's on my calendar this week" — and the chat model calls
  `gmail_send` / `tasks_create` / `calendar_list_events` like its web
  and file tools, through your connected Google account. The exchange
  is saved with the chat like any other message. An email request
  never opens Gmail in a browser and never asks for a sign-in there.
- **The agent window keeps a "Google apps" lane in its Browser tab**
  with a dropdown of ready use cases (search my inbox, send an email,
  create a task, my upcoming events, …). Picking one drops a filled-in
  prompt into its composer; sending runs the lane, which calls the
  same Gmail / Tasks / Calendar tools on the connected account. The
  chat window's Browser tab is browsers-only (the live browser plus
  the browser agent).
- **Everyone else gets an honest answer, not an error.** A GitHub
  login's chat explains the tools need a Google login; a Google login
  whose connection could not be stored (the `taut_google_accounts`
  table missing or blocked) explains exactly that — see the setup
  steps below.

`python scripts/check_browser_google_front.py` statically verifies the
frontend wiring.

Setup (once):

1. In the [Google Cloud Console](https://console.cloud.google.com/) project
   that owns your OAuth client, enable the **Gmail API**, **Google Tasks
   API**, and **Google Calendar API**.
2. On the OAuth consent screen, add the scopes `openid`, `email`,
   `profile`, `.../auth/gmail.readonly`, `.../auth/gmail.send`,
   `.../auth/tasks`, and `.../auth/calendar.events`, then publish the app
   (or add your Google account as a test user while it is in testing).
3. On the OAuth client, add the authorized redirect URI
   `https://taut.twss.shop/api/auth/google/callback` (and
   `http://localhost:8000/api/auth/google/callback` for local dev).
4. Set the `google_client_id` and `google_client_secret` environment
   variables on Render — the same client id / secret you already created.
5. Create the token table once in Supabase:

```sql
create table if not exists taut_google_accounts (
    email text primary key,
    google_email text,
    name text,
    picture text,
    access_token text,
    refresh_token text,
    token_expires_at bigint,
    scope text,
    updated_at timestamptz default now()
);
alter table taut_google_accounts enable row level security;
```

The backend stores only the refresh token per user (the short-lived
access token is refreshed on demand), never exposes it to the browser, and
scopes every tool call to the signed-in user's own account. Without the
env vars or the table, the Google login and tools simply stay hidden.

**The Google plugin stays attached for every login.** The session
records how the user signed in (`provider`: `google`, `github`, or
`github_app`), and the *real connection* (the stored refresh token)
still only unlocks for a Google login: a GitHub login never reaches
the stored connection, even when its email matches a connected Google
account. But the tools themselves are now listed whenever Google login
is configured: a session that did not sign in with Google may still
call one, the tool answers "Google is not connected", and the chat
renders a **Connect Google** button — it opens the Google sign-in tab
(`/api/auth/google`), which returns to TAUT signed in with Google, so
the user resends their message and the same tools now run for real. A
Google login without a stored refresh token (the table above missing
or blocked in Supabase) is told exactly that instead of being sent
around the same login loop. The GitHub login itself only accepts the
account's primary **verified** email (an unverified secondary email
proves nothing about ownership).

## Logout

**Your Works → Logout** (or `POST /api/auth/logout`, with a
browser-friendly `GET` variant) ends everything at once:

- the app session cookie is cleared (the next page load shows the
  login page),
- the shared Chromium's sessions are wiped — every tab closed, the
  profile's cookies and permissions cleared (or the profile directory
  removed when the daemon is stopped), so Gmail and other site logins
  made in the Browser tab do not survive,
- the stored Google connection (`taut_google_accounts` row) is deleted,
  disconnecting the Gmail / Tasks / Calendar tools until the next
  Google login.

## Shared chats and agents

Every response carries the time it was saved (`created_at` stored inside
the chat's entry JSON — it rides the stream's `complete` event live and
`/api/get_chat` on reload) with **Copy** and **Download** buttons beside
it; the download is that one response as a markdown file.

The **Share** button in a chat's or agent's composer header creates a
public, read-only link for that conversation: `create_share_chat()`
upserts a row keyed by the chat uuid, `/share/{chat_id}` (share.html)
shows it to **anyone without a login** — the username, every request and
response with its times and saved image panels, and for an agent the
read-only file list of its workspace (each file and the whole `.zip` are
served through `/api/share/...` links). The share record is the only
gate for those endpoints: no visitor session is ever consulted, and
nothing on the page can write — no composer, no editing, no file
changes. Sharing again just refreshes the row, so an existing link keeps
working. Create the table once in Supabase:

```sql
create table if not exists taut_share_chats (
    id bigint generated by default as identity primary key,
    chat_id text not null,
    kind text not null default 'chat',
    email text not null,
    username text,
    created_at timestamptz not null default now(),
    unique (chat_id, kind)
);
alter table taut_share_chats enable row level security;
```

The chat uuid doubles as the unguessable share token, so treat share
links like passwords: anyone holding one can read that conversation
forever (until the row is deleted in Supabase).

## Chat topic images

Beside a visible-topic reply (a framework, a place, a concept), a
parallel side worker plans a couple of image searches and renders a
panel of real web pictures under the message. The panel is also saved
into the chat's history (a `role: "image"` entry right after the user
message): a reload renders the saved pictures again instead of losing
them, and a later panel for the same message inserts its new pictures
after the saved ones (`python scripts/check_topic_images_front.py`
statically verifies the frontend wiring).

## Render deployment and preview safety

`render.yaml` configures the TAUT web service. Previews run on the
service's loopback interface and are published through the authenticated
`/preview/{agent_id}/` reverse proxy — no external sandbox, no Vercel
tokens. Project commands run with the service's permissions; only deploy
workspaces you trust. The Chromium browser is installed during the build
(`playwright install chromium`); point `TAUT_BROWSER_PROFILE_DIR` at a
persistent disk to keep logins across deploys. Local development uses the
same loopback previews through the same proxy.

## TAUT mobile app (PWA)

`/mobile` serves an installable phone client of the same product: every
feature runs against the same backend, session, and tables — only the UI
is new. Sign in on the phone at `https://taut.twss.shop/mobile` (Google or
GitHub, same accounts as desktop), and the tab bar offers **Chats**,
**Agents**, **MCP**, and **Settings**.

- **Chats** — create, open, and stream chats exactly like the desktop
  composer: the reply streams as markdown (shared `js/markdown.js`
  renderer, so tables, code blocks with Copy, lists, and headings render
  identically), the *Thinking* disclosure shows live tool statuses, tool
  cards (sources, files) stream under the reply, `ask_user` question
  cards collect answers, the **📎** button uploads text files into the
  chat workspace, the Files sheet lists and downloads them, effort
  (low/medium/high/max) is a composer chip, and finished replies get the
  two follow-up pills. The **Share** action publishes the same public
  `/share/{id}` link.
- **Agents** — the agent window streams the emitted plan as a live
  checklist (active task pulsing, completed checked), tool activity,
  response deltas, and workspace checkpoints; Stop cancels a run; the
  plugins sheet toggles the same catalog (`GET /api/plugins`) including
  the GitHub App authorize link; the agent files sheet lists the
  workspace, downloads files, and saves the selected-files set.
  Reconnects resume from the last seen event (`from_event`), and a state
  poller takes over if the live stream is lost.
- **MCP** — add and remove MCP servers by URL on the phone; the same
  `taut_mcp_servers` store, the same `mcp__<server>__<tool>` functions
  in every chat and agent run.
- **Voice** — the composer mic records a WAV (16 kHz mono, silence-based
  end detection) and transcribes it with Sarvam `saaras:v4`
  (`POST https://api.sarvam.ai/speech-to-text`, `mode` transcribe or
  translate). Say **“Taut”** — the recognizers often return *tot, tout,
  taught, thought, टॉट* — to wake the app hands-free: the wake listener
  prefers the browser's on-device SpeechRecognition (free) and falls
  back to Sarvam chunk transcription when unavailable. The transcript
  lands in the composer of the open view and can auto-send. The Sarvam
  key is stored in the phone's local storage (Settings → Voice) and is
  only sent to Sarvam.
- **Install** — `/mobile-manifest.json` + a pass-through
  `/mobile-sw.js` (never caches, so streams always hit the network) make
  the page installable to the home screen ("Add to Home Screen" on iOS,
  the install prompt on Android/Chrome).

Backend additions: `GET /mobile` (auth-gated `frontend/mobile.html`),
`GET /mobile-manifest.json`, `GET /mobile-sw.js`, and the two app icons
under `frontend/icons/`.

### Google sign-in on mobile and readable error pages

The Google OAuth redirect URI follows the visiting origin —
`https://taut.twss.shop/api/auth/google/callback` in production (pin it
with the `google_redirect_uri` environment variable when a proxy does
not forward `x-forwarded-proto`/`Host`). Both Google routes now answer
sign-in failures with a readable dark error page instead of raw JSON:
a missing `google_client_id`/`google_client_secret` (naming the env
vars and the redirect URI to register in Google Cloud Console), an
expired or replayed sign-in state, a refused code exchange, or a
timeout — each with a retry link. The Android app additionally
presents itself as the phone's Chrome (the WebView's `; wv`
user-agent marker is stripped at startup), because accounts.google.com
rejects OAuth requests from embedded user agents with its generic
"400 … malformed" page.

### The hands-free voice loop

Voice runs as one chain: the wake listener records ~3 s chunks and
transcribes them with Sarvam `saaras:v4` (chunks with no voice activity
are skipped before they can cost a call); when “Taut” (or a homophone —
tot, tout, taught, thought, टॉट — the `keyterms` list biases the
recognizer toward the literal word) appears in the transcript, the rest
of the same utterance (“Taut, open my chats”) is the command — no
second recording — and it is sent to the chat or agent automatically:
the LLM answers without a tap, and the reply is read aloud with the
device's built-in speech engine (`speechSynthesis`, free, works in the
Android WebView; toggle **Speak replies** in Settings). Speaking again
cancels the spoken reply. `GET /api/voice/config` serves the Sarvam key
from the `SARVAM_API_KEY` environment variable to signed-in sessions,
so a phone needs no setup; a key typed in Settings → Voice overrides
it. Android's WebView has no on-device SpeechRecognition, so the wake
engine there is always the Sarvam cloud loop — which is also the
default everywhere (“Sarvam cloud” in Settings; “Auto” switches to the
free browser engine first where available).

### The Home tab, the Deepgram voice agent, and MCP images

The mobile app opens on **Home** — the website's home screen, mobile:
the hero and capability cards, **＋ New Chat / ＋ New Agent**, and the
example prompt pills (chats, agents, Google & GitHub) that create the
chat or agent and send the prompt in one tap.

Voice is now the **Deepgram Voice Agent** (`backend/app/voice_agent.py`):
one browser WebSocket (`/ws/voice-agent`) proxies to
`wss://agent.deepgram.com/v1/agent/converse` with the server's
`DEEPGRAM_API_KEY` — the key never reaches the browser, and the route is
gated on the signed-in session. The browser streams mic PCM through an
AudioWorklet (linear16 at the device's real rate), plays the returned
24 kHz frames, and **barge-in** (`UserStartedSpeaking`) clears buffered
playback instantly — Alexa-style. Saying **"Taut, write a goal to my
friend"** hands the command to TAUT's own chat/agent APIs; the reply
streams into the chat and is spoken back through the same Deepgram
voice (`InjectAgentSpeak`). Deepgram's managed LLM handles the small
talk briefly (see `DEFAULT_AGENT_PROMPT`). `GET /api/voice/config`
tells the app whether the key is configured; the Sarvam pipeline is
gone.

MCP tools that **generate images** now surface them: image content
items (base64 + mimeType) and image URLs in structured results are
collected (`mcp_client.call_tool`, `tool_display.extract_tool_images`)
and ride the chat and agent `tool_activity` events — they render inline
in the tool cards (live and on reload, capped at 4 pictures) and get a
gallery in the Files tab of the chat or agent.

### MCP tool cards, generated images, and what the model sees

MCP tool calls render as cards in both UIs (the desktop's generic
`mcp__server__tool` card joins the specific ones), with readable args
and results — never a stringified object. Generated pictures are
extracted from every common shape: MCP image content items (base64),
`b64_json` / `b64` / `base64` fields in structured output, image URLs
under image-ish keys or ending in a picture extension, and markdown or
bare image links in the tool's text. They ride the `tool_activity`
event (capped at 4 pictures) and render inline in the card plus the
Files tab, live and on reload.

The LLM never sees the payloads: `result_for_model` swaps them for a
one-line note ("N image(s) were generated and are shown to the user")
and collapses any oversized embedded base64 — a generated picture is
megabytes, which would only blow the 8,000-character tool-message cap
and corrupt the run with truncated JSON. Tool names that collide (two
servers with the same slug, a repeated tool name) take the next free
variant (`_2`, `_3`, …) instead of being silently dropped.

MCP tools that **generate videos** (CogVideoX, Veo, and friends) get
the same treatment with their own lane: `extract_tool_videos` collects
hosted MP4/WebM URLs (structured `video_url` / `videos` lists, bare or
markdown links in the text, capping at 2 clips per run) and any base64
video items. In the chat, `persist_chat_tool_videos` saves each clip
into the chat's video workspace (`videos/generated-<hash>.mp4`) with
its own caps (60 MB per clip, 180 MB per chat) — the event stream only
ever carries local or hosted URLs, never megabytes of base64. The file
endpoint answers Range requests (206) so seeking and Safari work, and
the clip plays right in the chat card (`<video controls>`, web + app +
share page) with a compact player in the Files tab and real video
bytes in the zip downloads. The agent window renders hosted video URLs
the same way (`python scripts/check_generated_videos_front.py` and
`backend/test_generated_videos.py` cover the whole lane).
