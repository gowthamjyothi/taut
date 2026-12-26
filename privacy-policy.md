# Privacy Policy for TAUT

**Effective Date:** December 26, 2026  
**Last Updated:** December 26, 2026

[Your Name / Company] ("we," "our," or "us") operates **TAUT**, accessible at `https://taut.twss.shop`. This Privacy Policy explains how we collect, use, store, and protect your information when you use our application, including integrations with Google (Gmail, Tasks, Calendar) and GitHub.

## 1. Information We Collect

- **Account & Authentication Data:** When you sign in with Google or GitHub, we receive basic profile details (such as your name, email address, and account identifier) and OAuth access/refresh tokens required to authenticate your session.
- **Google Workspace Data (Gmail, Tasks, Calendar):** If you enable Google integrations, our agents only access, read, or modify the specific Gmail messages, Google Tasks, or Google Calendar events necessary to execute the requests you explicitly submit.
- **GitHub Repository Data:** When you connect a GitHub repository via the EntropyApp-agent GitHub App, classic OAuth, or a Personal Access Token (PAT), we access repository metadata and files for the repositories you authorize in order to load, edit, pull, and push code at your direction.
- **Agent Workspaces & Prompts:** We store your chat messages, agent plans, task statuses, and workspace file checkpoints so you can resume work across sessions.
- **Technical & Session Data:** We use session cookies (signed with a server secret) to keep you logged in and prevent cross-site request forgery.

## 2. How We Use Your Information

We use the collected information solely to:
- Provide, maintain, and operate TAUT's chat, agent execution, and live preview features.
- Execute tool calls you explicitly request (e.g., reading/sending emails, managing tasks/calendar events, syncing GitHub repositories, or browsing public web pages via our headless Chromium browser).
- Persist and restore your agent workspaces and checkpoints.
- Maintain security, prevent abuse, and debug operational errors.

We **do not** sell your personal data, and we **do not** use your Google Workspace data or GitHub repository contents to train third-party AI models.

## 3. Google API Limited Use Disclosure

TAUT's use and transfer to any other app of information received from Google APIs will adhere to the [Google API Services User Data Policy](https://developers.google.com/terms/api-services-user-data-policy), including the Limited Use requirements.

## 4. Data Storage and Security

- **Tokens & Credentials:** GitHub access tokens and OAuth credentials are stored inside your agent's saved state in Supabase (`taut_projects`). They are never returned by status endpoints, never exposed to the AI model, and redacted from server logs.
- **Workspaces & Checkpoints:** Agent working files are stored in private Supabase Storage checkpoints and temporarily restored to a local workspace cache while in use.
- **HTML/Output Escaping:** Assistant replies are escaped before rendering to prevent HTML injection.
- **Session Security:** Production deployments use HTTPS-only secure session cookies (`SESSION_COOKIE_SECURE=true`).

## 5. Data Retention and Deletion

- You can disconnect a GitHub repository at any time from the GitHub plugin tab, which removes the stored repository connection and deletes the associated access token.
- You can revoke Google or GitHub OAuth access directly from your Google Account or GitHub Account security settings.
- To request full deletion of your account data, checkpoints, and agent history, contact us at **[Your Contact Email]**.

## 6. Third-Party Services

TAUT relies on the following third-party services to operate:
- **Supabase** (database and private file storage checkpoints)
- **Render** (application hosting)
- **Google APIs** (authentication, Gmail, Tasks, Calendar)
- **GitHub APIs** (authentication and repository synchronization)

## 7. Contact Us

If you have questions about this Privacy Policy or your data, please contact:
- **Email:** [Your Contact Email]
- **Website:** https://taut.twss.shop
- **Repository:** https://github.com/kartheekbvs/taut
