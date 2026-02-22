#!/usr/bin/env python3
"""
Daily Email Todo Summary
Reads emails from the past N days via Gmail IMAP, extracts action items using
Claude, and sends a concise todo summary to your inbox via Gmail SMTP.

Setup:
  1. Enable IMAP in Gmail Settings → See All Settings → Forwarding and POP/IMAP
  2. Create an App Password: Google Account → Security → App Passwords
  3. Copy .env.example to .env and fill in your values
  4. pip install -r requirements.txt
  5. python daily_email_todo_summary.py

Schedule (cron example — run every day at 07:00):
  0 7 * * * cd /path/to/project && python daily_email_todo_summary.py
"""

import imaplib
import smtplib
import email
import os
import logging
import sys
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.header import decode_header, make_header
from typing import Optional

import anthropic
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration (from environment variables)
# ---------------------------------------------------------------------------

GMAIL_USER = os.environ["GMAIL_USER"]          # your.email@gmail.com
GMAIL_APP_PASSWORD = os.environ["GMAIL_APP_PASSWORD"]  # 16-char App Password

# Where the summary is sent — defaults to your own inbox
SUMMARY_RECIPIENT = os.getenv("SUMMARY_RECIPIENT", GMAIL_USER)

# How many days of email to look back (default: 1 = yesterday + today)
LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "1"))

# Max emails to process per run (avoid huge token bills on busy inboxes)
MAX_EMAILS = int(os.getenv("MAX_EMAILS", "50"))

# Max characters to send from a single email body (truncated if longer)
MAX_BODY_CHARS = int(os.getenv("MAX_BODY_CHARS", "2000"))

IMAP_HOST = "imap.gmail.com"
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")  # optional — SDK reads env


# ---------------------------------------------------------------------------
# Email reading
# ---------------------------------------------------------------------------

def _decode_header_value(raw: Optional[str]) -> str:
    """Decode an RFC-2047 encoded email header to a plain string."""
    if not raw:
        return ""
    return str(make_header(decode_header(raw)))


def _extract_body(msg: email.message.Message) -> str:
    """Return the best plain-text body we can find in the message."""
    body_parts = []

    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            disposition = str(part.get("Content-Disposition", ""))
            if content_type == "text/plain" and "attachment" not in disposition:
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    body_parts.append(payload.decode(charset, errors="replace"))
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            body_parts.append(payload.decode(charset, errors="replace"))

    return "\n".join(body_parts).strip()


def fetch_recent_emails(lookback_days: int, max_emails: int) -> list[dict]:
    """
    Connect to Gmail IMAP and return emails from the past `lookback_days` days.
    Each item in the returned list has keys: subject, sender, date, body.
    """
    since_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%d-%b-%Y")
    log.info("Connecting to Gmail IMAP as %s …", GMAIL_USER)

    conn = imaplib.IMAP4_SSL(IMAP_HOST)
    conn.login(GMAIL_USER, GMAIL_APP_PASSWORD)
    conn.select("INBOX", readonly=True)

    _status, msg_ids = conn.search(None, f'(SINCE "{since_date}")')
    ids = msg_ids[0].split()
    log.info("Found %d emails since %s", len(ids), since_date)

    # Take the most recent `max_emails` to stay within token budgets
    ids = ids[-max_emails:]

    emails = []
    for uid in ids:
        _res, data = conn.fetch(uid, "(RFC822)")
        if not data or not data[0]:
            continue
        raw = data[0][1]
        msg = email.message_from_bytes(raw)

        subject = _decode_header_value(msg.get("Subject"))
        sender = _decode_header_value(msg.get("From"))
        date_str = msg.get("Date", "")
        body = _extract_body(msg)

        emails.append(
            {
                "subject": subject or "(no subject)",
                "sender": sender,
                "date": date_str,
                "body": body[:MAX_BODY_CHARS],
            }
        )

    conn.logout()
    log.info("Fetched %d emails for summarisation", len(emails))
    return emails


# ---------------------------------------------------------------------------
# Claude summarisation
# ---------------------------------------------------------------------------

def _build_prompt(emails: list[dict]) -> str:
    """Construct the user message that Claude will summarise."""
    lines = [
        f"Today is {datetime.now().strftime('%A, %d %B %Y')}.",
        "",
        "Below are emails received in the past day. "
        "Please extract every action item, task, deadline, or follow-up "
        "mentioned in them and return a clean, prioritised todo list.",
        "",
        "Format the output as:",
        "## Daily Todo Summary",
        "- [ ] <action item> — from: <sender/subject> [<deadline if mentioned>]",
        "",
        "Group items by priority (Urgent / Important / Nice-to-have) "
        "and add a one-sentence 'Key Takeaway' section at the end.",
        "If no actionable items are found, say so clearly.",
        "",
        "---",
        "",
    ]

    for i, em in enumerate(emails, 1):
        lines.append(f"### Email {i}")
        lines.append(f"**From:** {em['sender']}")
        lines.append(f"**Subject:** {em['subject']}")
        lines.append(f"**Date:** {em['date']}")
        lines.append("")
        lines.append(em["body"] or "(empty body)")
        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)


def summarise_with_claude(emails: list[dict]) -> str:
    """Send emails to Claude and return the todo summary text."""
    if not emails:
        return "No emails found in the requested time window."

    client = anthropic.Anthropic(
        **({"api_key": ANTHROPIC_API_KEY} if ANTHROPIC_API_KEY else {})
    )

    prompt = _build_prompt(emails)
    log.info("Sending %d emails to Claude for summarisation …", len(emails))

    with client.messages.stream(
        model="claude-opus-4-6",
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=(
            "You are a highly organised personal assistant. "
            "Your job is to read emails and extract clear, concise action items. "
            "Be specific, include deadlines when mentioned, and avoid duplication."
        ),
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        final = stream.get_final_message()

    # Extract only the text blocks (skip thinking blocks)
    text_parts = [
        block.text for block in final.content if block.type == "text"
    ]
    summary = "\n\n".join(text_parts).strip()
    log.info("Claude summarisation complete (%d output tokens)", final.usage.output_tokens)
    return summary


# ---------------------------------------------------------------------------
# Email sending
# ---------------------------------------------------------------------------

def send_summary_email(summary: str) -> None:
    """Send the todo summary to SUMMARY_RECIPIENT via Gmail SMTP."""
    date_label = datetime.now().strftime("%A, %d %B %Y")
    subject = f"📋 Daily Todo Summary — {date_label}"

    # Plain-text version
    plain = summary

    # Minimal HTML version (convert markdown-ish bullets to HTML)
    html_body = (
        summary
        .replace("## ", "<h2>").replace("\n## ", "\n<h2>")
        .replace("### ", "<h3>").replace("\n### ", "\n<h3>")
        .replace("- [ ] ", "☐ ")
        .replace("\n", "<br>\n")
    )
    html = f"<html><body style='font-family:sans-serif;line-height:1.6'>{html_body}</body></html>"

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = GMAIL_USER
    msg["To"] = SUMMARY_RECIPIENT

    msg.attach(MIMEText(plain, "plain"))
    msg.attach(MIMEText(html, "html"))

    log.info("Sending summary email to %s …", SUMMARY_RECIPIENT)
    with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
        server.ehlo()
        server.starttls()
        server.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        server.sendmail(GMAIL_USER, SUMMARY_RECIPIENT, msg.as_string())

    log.info("Summary email sent successfully.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    log.info("=== Daily Email Todo Summary starting ===")
    try:
        emails = fetch_recent_emails(LOOKBACK_DAYS, MAX_EMAILS)
        summary = summarise_with_claude(emails)
        print("\n" + summary + "\n")   # print to stdout for cron logs
        send_summary_email(summary)
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception as exc:
        log.exception("Fatal error: %s", exc)
        sys.exit(1)
    log.info("=== Done ===")


if __name__ == "__main__":
    main()
