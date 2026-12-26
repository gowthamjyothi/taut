# Terms of Service for TAUT

**Effective Date:** December 26, 2026  
**Last Updated:** December 26, 2026

Welcome to **TAUT** (`https://taut.twss.shop`), operated by [Your Name / Company] ("we," "our," or "us"). By accessing or using TAUT, you agree to be bound by these Terms of Service ("Terms").

## 1. Description of Service

TAUT is an AI agent workspace that allows users to plan and execute tasks, edit code, run checks, preview web applications, browse public web pages via a shared headless Chromium browser, and connect external plugins such as GitHub, Gmail, Google Tasks, and Google Calendar.

## 2. Accounts and Authorization

- You are responsible for maintaining the security of your connected Google and GitHub accounts and any Personal Access Tokens you supply.
- You must only connect repositories, email accounts, calendars, and workspaces that you own or have explicit permission to access and modify.

## 3. Code Execution and Previews

TAUT executes unit tests (`python-compile`, `python-unittest`, `pytest`), installs preview dependencies, and serves application previews through an authenticated reverse proxy using the backend server's operating-system permissions. **You should only run workspaces, repositories, and dependency scripts that you trust.**

## 4. Acceptable Use

You agree not to:
- Use TAUT to violate any applicable laws or third-party rights.
- Attempt to bypass workspace isolation, reverse-proxy authentication, or server security controls.
- Use the shared Chromium browser or agent tools to scrape private systems, launch denial-of-service attacks, send spam, or distribute malware.
- Upload malicious code intended to compromise the host server or other users' sessions.

## 5. Your Content and Code

You retain all ownership rights to your prompts, code, repositories, emails, and data. By using TAUT, you grant us a limited, temporary license to process, store (as Supabase checkpoints), and transmit your content strictly as needed to provide the service.

## 6. Third-Party Integrations

Your use of GitHub, Google (Gmail, Tasks, Calendar), and any external websites accessed through TAUT's browser tools is also governed by those third parties' terms of service and privacy policies. We are not responsible for outages, rate limits, or policy changes by third-party providers.

## 7. Disclaimer of Warranties

TAUT is provided **"as is"** and **"as available"** without warranties of any kind, whether express or implied. We do not guarantee that AI-generated code, actions, or plans will be error-free, secure, or uninterrupted. Always review AI-generated changes (especially before pushing to production repositories or sending emails).

## 8. Limitation of Liability

To the maximum extent permitted by law, [Your Name / Company] shall not be liable for any indirect, incidental, consequential, or punitive damages, including loss of data, repository history, or profits, arising from your use of TAUT.

## 9. Changes to These Terms

We may update these Terms from time to time. Continued use of TAUT after changes are posted constitutes your acceptance of the updated Terms.

## 10. Contact Us

For questions regarding these Terms, please contact:
- **Email:** [Your Contact Email]
- **Website:** https://taut.twss.shop
- **Repository:** https://github.com/kartheekbvs/taut
