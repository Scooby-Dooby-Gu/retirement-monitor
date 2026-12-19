"""Email rendering and delivery. Without SMTP settings (or with dry_run), emails are written to out/."""
from __future__ import annotations

import logging
import re
import smtplib
import time
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import make_msgid
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from . import db, fmt
from .config import OUT_DIR, env

log = logging.getLogger(__name__)

_jinja = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "templates"),
    autoescape=select_autoescape(["html"]),
    trim_blocks=True, lstrip_blocks=True,
)
_jinja.filters.update(money=fmt.money, signed_money=fmt.signed_money, pct=fmt.pct, kmoney=fmt.kmoney)


def render(template: str, **ctx) -> str:
    return _jinja.get_template(template).render(**ctx)


def recipients() -> list[str]:
    return [r.strip() for r in env("EMAIL_TO").split(",") if r.strip()]


def smtp_configured() -> bool:
    return all(env(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD")) and bool(recipients())


def _plain(html: str) -> str:
    text = re.sub(r"<(style|head)[^>]*>.*?</\1>", "", html, flags=re.S)
    text = re.sub(r"<br\s*/?>|</(p|tr|h\d|li|div)>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


# Waits (seconds) between send attempts. A dropped connection or a Mac that sleeps mid-send
# usually works again on the next try.
RETRY_WAITS = (10, 30)
# How long an unsent email keeps being retried before we give up on it.
OUTBOX_MAX_AGE = timedelta(days=7)


def is_transient(e: BaseException) -> bool:
    """True for errors worth retrying (timeouts, dropped connections, 4xx); False for e.g. a wrong password."""
    if isinstance(e, smtplib.SMTPResponseException):
        return 400 <= e.smtp_code < 500
    if isinstance(e, smtplib.SMTPServerDisconnected):
        return True
    if isinstance(e, smtplib.SMTPException):
        return False
    return isinstance(e, OSError)  # socket timeouts, connection refused/reset, DNS


def _smtp_send(msg: EmailMessage) -> None:
    with smtplib.SMTP(env("SMTP_HOST"), int(env("SMTP_PORT", "587")), timeout=30) as s:
        s.starttls()
        s.login(env("SMTP_USER"), env("SMTP_PASSWORD"))
        s.send_message(msg)


def _message(subject: str, html: str, headers: dict | None = None) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = env("EMAIL_FROM") or env("SMTP_USER")
    msg["To"] = ", ".join(recipients())
    msg["Message-ID"] = make_msgid(domain="retirement-monitor.local")
    msg["X-Retire-Monitor"] = "1"   # replies are read for plan approvals; our own emails are never commands
    for k, v in (headers or {}).items():   # e.g. In-Reply-To / References, to stay in an email thread
        if v:
            msg[k] = v
    msg.set_content(_plain(html))
    msg.add_alternative(html, subtype="html")
    return msg


class NotConfigured(RuntimeError):
    """SMTP settings are missing from .env, and file-only mode (EMAIL_MODE=file) wasn't asked for."""


def file_mode() -> bool:
    return env("EMAIL_MODE").lower() == "file"


def send(subject: str, html: str, kind: str, dry_run: bool = False, retry: bool = True,
         headers: dict | None = None) -> str:
    """Send to everyone in EMAIL_TO, retrying transient failures. Returns where it went; raises if it couldn't.

    Missing SMTP settings raise NotConfigured (so deliver() keeps the email in the outbox) instead of quietly
    writing a file, unless EMAIL_MODE=file is set in .env for a deliberately email-free setup."""
    if not dry_run and not smtp_configured() and not file_mode():
        missing = [k for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "EMAIL_TO") if not env(k)]
        raise NotConfigured(f"email settings missing from .env: {', '.join(missing)} "
                            "(set EMAIL_MODE=file to write emails to out/ instead)")
    if dry_run or not smtp_configured():
        path = OUT_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{kind}.html"
        path.write_text(html.replace("<title></title>", f"<title>{subject}</title>"))
        log.info("dry run: wrote %s", path)
        return f"written to {path}"

    waits = RETRY_WAITS if retry else ()
    for attempt in range(len(waits) + 1):
        msg = _message(subject, html, headers)  # fresh Message-ID per attempt
        try:
            _smtp_send(msg)
            break
        except Exception as e:  # noqa: BLE001
            if attempt == len(waits) or not is_transient(e):
                raise
            log.warning("send attempt %d for %r failed (%s: %s); retrying in %ss",
                        attempt + 1, subject, type(e).__name__, e, waits[attempt])
            time.sleep(waits[attempt])
    log.info("emailed %s: %s", msg["To"], subject)
    return f"emailed {msg['To']}"


def deliver(subject: str, html: str, kind: str, dry_run: bool = False, headers: dict | None = None) -> str:
    """Like send(), but never raises for a delivery problem: an email that can't go out now is
    saved to the outbox and retried by flush_outbox() on the next tick."""
    try:
        return send(subject, html, kind, dry_run=dry_run, headers=headers)
    except Exception as e:  # noqa: BLE001
        if dry_run:
            raise
        error = f"{type(e).__name__}: {e}"
        with db.connect() as conn:
            db.queue_email(conn, kind, subject, html, error)
        log.error("could not send %r (%s); queued for retry", subject, error)
        return f"queued for retry ({error})"


def flush_outbox() -> dict:
    """Retry queued emails, oldest first. Stops at the first failure so a dead server doesn't stall the tick."""
    with db.connect() as conn:
        rows = db.pending_emails(conn)
    result = {"sent": [], "gave_up": [], "pending": 0}
    now = datetime.now(timezone.utc)
    for i, row in enumerate(rows):
        created = datetime.fromisoformat(row["created_at"])
        if now - created > OUTBOX_MAX_AGE:
            with db.connect() as conn:
                db.update_email(conn, row["id"], "gave_up")
            log.error("gave up on queued email %r from %s", row["subject"], row["created_at"])
            result["gave_up"].append(row["subject"])
            continue
        subject = f"(Delayed from {created.astimezone():%b %-d}) {row['subject']}"
        try:
            send(subject, row["html"], row["kind"], retry=False)
        except Exception as e:  # noqa: BLE001
            with db.connect() as conn:
                db.update_email(conn, row["id"], "pending", f"{type(e).__name__}: {e}")
            log.warning("queued email %r still failing: %s", row["subject"], e)
            result["pending"] = len(rows) - i
            break
        with db.connect() as conn:
            db.update_email(conn, row["id"], "sent")
        result["sent"].append(row["subject"])
    return result
