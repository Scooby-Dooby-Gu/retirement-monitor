"""Approve plans by email, from a phone, in two steps. Off by default (config `approvals.email_enabled`).

1. Each plan email carries a one-time code: reply `APPROVE <plan> <code>`.
2. The Mac reads the inbox over IMAP (outbound only; `retire approvals check`, every minute by launchd while
   anything is pending), checks the reply, and emails a fresh preview from live quotes for every account, with
   the warnings. Reply `SEND <plan> S19 V27 <6-digit authenticator code>` (shares per account, by
   the labels in the preview) within 15 minutes, or `STOP <plan>`.
3. A valid SEND goes through the same gate as `retire plans approve` (retire/broker.py, profile 'approved'),
   and the result (orders, fills, refusals) is emailed back.

A reply is accepted only if it comes from an address in EMAIL_TO, its Authentication-Results show dkim=pass or
spf=pass for that address's domain (config `approvals.require_auth`: "always"; "if_present", the default, also
accepts a reply with no such header, as Gmail sends a message to yourself; "off"), it is not one of our own
emails, and its
code is right, unused and unexpired. Every message read is logged in order_audit with the reason; a rejected
reply gets no answer unless it came, authenticated, from an EMAIL_TO address (then a short "not accepted").
The authenticator secret (APPROVAL_TOTP_SECRET in .env) is made by `retire approvals setup` and never printed.
"""
from __future__ import annotations

import base64
import email
import hashlib
import hmac
import html as htmllib
import imaplib
import json
import logging
import re
import secrets
import struct
import time
from datetime import datetime, timedelta, timezone
from email.message import Message
from email.utils import getaddresses, parseaddr
from pathlib import Path
from typing import Callable

from . import broker, db, notify
from .config import DATA_DIR, ROOT, Settings, env

log = logging.getLogger(__name__)

DEFAULTS = {"email_enabled": False, "poll_seconds": 60, "code_ttl_hours": 24, "preview_ttl_minutes": 15,
            "require_auth": "if_present", "imap_host": "imap.gmail.com"}
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"     # no 0/O, 1/I
OUR_HEADER = "X-Retire-Monitor"
SCHEMA = """
CREATE TABLE IF NOT EXISTS approval_codes (    -- the one-time APPROVE code in each plan email (hashed)
    plan_id    INTEGER PRIMARY KEY REFERENCES plans(id),
    code_hash  TEXT NOT NULL,
    created_at TEXT NOT NULL,
    used_at    TEXT
);
CREATE TABLE IF NOT EXISTS approval_previews ( -- the fresh preview emailed after APPROVE; SEND must match it
    id           INTEGER PRIMARY KEY,
    plan_id      INTEGER NOT NULL REFERENCES plans(id),
    created_at   TEXT NOT NULL,
    total_shares INTEGER NOT NULL,
    orders       TEXT NOT NULL,             -- JSON: what the preview showed
    status       TEXT NOT NULL              -- open | sent | stopped | expired
);
CREATE TABLE IF NOT EXISTS approval_messages ( -- every email read, so none is acted on twice
    message_id TEXT PRIMARY KEY,
    seen_at    TEXT NOT NULL,
    outcome    TEXT NOT NULL,
    reason     TEXT
);
CREATE TABLE IF NOT EXISTS totp_used (         -- authenticator time steps already used (no replay)
    step    INTEGER PRIMARY KEY,
    used_at TEXT NOT NULL
);
"""


def cfg(settings: Settings | None) -> dict:
    return DEFAULTS | (((settings.raw if settings else {}) or {}).get("approvals") or {})


def ensure_schema(conn) -> None:
    broker.ensure_schema(conn)
    conn.executescript(SCHEMA)


def _hash(code: str) -> str:
    return hashlib.sha256(code.strip().upper().encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ TOTP (RFC 6238)

def totp_at(secret: str, step: int, digits: int = 6) -> str:
    key = base64.b32decode(secret.upper() + "=" * (-len(secret) % 8))
    mac = hmac.new(key, struct.pack(">Q", step), hashlib.sha1).digest()
    off = mac[-1] & 0x0F
    n = struct.unpack(">I", mac[off:off + 4])[0] & 0x7FFFFFFF
    return str(n % 10 ** digits).zfill(digits)


def totp_verify(conn, secret: str, code: str, now: float | None = None) -> bool:
    """True once per time step: the code for now, 30 s before or 30 s after, not used before."""
    if not secret or not re.fullmatch(r"\d{6}", code or ""):
        return False
    step = int((now or time.time()) // 30)
    for s in (step, step - 1, step + 1):
        if hmac.compare_digest(totp_at(secret, s), code):
            if conn.execute("SELECT 1 FROM totp_used WHERE step = ?", (s,)).fetchone():
                return False
            conn.execute("INSERT INTO totp_used(step, used_at) VALUES (?, ?)", (s, db.now_iso()))
            return True
    return False


def setup(env_path: Path = ROOT / ".env", out_dir: Path = DATA_DIR, rotate: bool = False) -> Path:
    """Make the authenticator secret, store it in .env and write the otpauth link to a private file in data/.
    Never prints the secret. Returns the file to open (and delete after scanning)."""
    text = env_path.read_text() if env_path.exists() else ""
    if re.search(r"^APPROVAL_TOTP_SECRET=\S", text, re.M) and not rotate:
        raise RuntimeError("APPROVAL_TOTP_SECRET is already in .env; use --rotate to replace it")
    secret = base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")
    lines = [ln for ln in text.splitlines() if not ln.startswith("APPROVAL_TOTP_SECRET=")]
    lines.append(f"APPROVAL_TOTP_SECRET={secret}")
    tmp = env_path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.chmod(0o600)
    tmp.replace(env_path)
    uri = f"otpauth://totp/Retirement%20Monitor:plans?secret={secret}&issuer=Retirement%20Monitor&digits=6&period=30"
    out = out_dir / "approval_authenticator.txt"
    out.write_text("Add to your authenticator app, then delete this file.\n\n"
                   f"Setup key (enter manually, time-based): {secret}\n\notpauth link (for a QR maker on this Mac):\n"
                   f"{uri}\n")
    out.chmod(0o600)
    try:
        import segno  # optional: a QR image if the library is installed
        png = out_dir / "approval_authenticator.png"
        segno.make(uri).save(png, scale=8)
        png.chmod(0o600)
        return png
    except ImportError:
        return out


# ------------------------------------------------------------------------------------------------ plan emails

def new_code(conn, plan_id: int) -> str:
    """A one-time code for the plan email (stored hashed). Replaces any earlier code for the plan."""
    ensure_schema(conn)
    code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(6))
    conn.execute("INSERT OR REPLACE INTO approval_codes(plan_id, code_hash, created_at, used_at) VALUES (?,?,?,NULL)",
                 (plan_id, _hash(code), db.now_iso()))
    return code


def code_for_email(settings: Settings, plan_id: int) -> str | None:
    """The code to print in a plan email, or None when email approvals are off."""
    c = cfg(settings)
    if not (c["email_enabled"] and broker.cfg(settings)["enabled"]):
        return None
    with db.connect() as conn:
        return new_code(conn, plan_id)


# ------------------------------------------------------------------------------------------------ reading replies

def _body(msg: Message) -> str:
    part = None
    if msg.is_multipart():
        for p in msg.walk():
            if p.get_content_type() == "text/plain" and not p.get_filename():
                part = p
                break
        if part is None:
            part = next((p for p in msg.walk() if p.get_content_type() == "text/html"), None)
    else:
        part = msg
    if part is None:
        return ""
    raw = part.get_payload(decode=True) or b""
    text = raw.decode(part.get_content_charset() or "utf-8", "replace")
    if part.get_content_type() == "text/html":
        text = htmllib.unescape(re.sub(r"<[^>]+>", "\n", text))
    return text


def command(msg: Message) -> tuple[str, int, list[str]] | None:
    """The first non-empty line written above any quoted text: (verb, plan id, the rest)."""
    for line in _body(msg).splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(">") or re.match(r"^On .+wrote:$", s) or s.startswith("-----"):
            return None
        m = re.match(r"^(APPROVE|SEND|STOP)\s+#?(\d+)\b(.*)$", s, re.I)
        return (m.group(1).upper(), int(m.group(2)), m.group(3).split()) if m else None
    return None


def sender_ok(msg: Message, allowed: list[str], require_auth: bool | str) -> tuple[bool, str, bool]:
    """(accepted, reason, from_an_allowed_authenticated_address)."""
    addr = parseaddr(msg.get("From", ""))[1].lower()
    if msg.get(OUR_HEADER):
        return False, "one of the monitor's own emails", False
    if addr not in [a.lower() for a in allowed]:
        return False, f"sender {addr or '?'} is not in EMAIL_TO", False
    mode = "always" if require_auth is True else str(require_auth or "off").lower()
    # Only the topmost Authentication-Results counts: the receiving server (Gmail) adds it last, on top, so a
    # header a sender wrote into the message themselves sits below it and is ignored.
    headers = msg.get_all("Authentication-Results") or []
    if mode in ("always", "if_present") and (headers or mode == "always"):
        domain = addr.rsplit("@", 1)[-1]
        results = (headers[0] if headers else "").lower()
        if re.search(r"\b(dkim|spf|dmarc)=(fail|softfail)\b", results):
            return False, "the sender's authentication failed (dkim/spf/dmarc fail)", False
        dkim = re.search(rf"dkim=pass[^;]*header\.(?:i|d)=@?[\w.-]*{re.escape(domain)}", results)
        spf = re.search(rf"spf=pass[^;]*(?:smtp\.mailfrom|envelope-from)=[^;\s]*{re.escape(domain)}", results)
        if not (dkim or spf):
            return False, "no dkim=pass or spf=pass for the sender's domain", False
    return True, "", True


def imap_fetch(settings: Settings, since: datetime) -> list[Message]:
    """Replies about plans since `since`, read without marking them seen."""
    c = cfg(settings)
    host = env("IMAP_HOST") or c["imap_host"]
    user = env("IMAP_USER") or env("SMTP_USER")
    password = env("IMAP_PASSWORD") or env("SMTP_PASSWORD")
    if not (user and password):
        raise RuntimeError("IMAP_USER/IMAP_PASSWORD (or the SMTP ones) are not set in .env")
    out = []
    with imaplib.IMAP4_SSL(host, timeout=30) as m:
        m.login(user, password)
        m.select("INBOX", readonly=True)
        _, data = m.search(None, "SINCE", since.strftime("%d-%b-%Y"), "SUBJECT", '"plan #"')
        for num in (data[0] or b"").split()[-50:]:
            _, parts = m.fetch(num, "(BODY.PEEK[])")
            raw = next((p[1] for p in parts if isinstance(p, tuple)), None)
            if raw:
                out.append(email.message_from_bytes(raw))
    return out


# ------------------------------------------------------------------------------------------------ the poll

def _send_email(settings, subject: str, body_html: str, kind: str, headers: dict | None = None) -> None:
    html = notify.render("approval.html", title=subject, body=body_html)
    notify.deliver(subject, html, kind=kind, headers=headers)


def thread_of(msg: Message) -> tuple[str, dict]:
    """Subject and headers that keep an answer in the same thread as the message it answers."""
    subj = (msg.get("Subject") or "").strip()
    subj = subj if re.match(r"^re:", subj, re.I) else f"Re: {subj}"
    mid = (msg.get("Message-ID") or "").strip()
    refs = " ".join(x for x in ((msg.get("References") or "").strip(), mid) if x)
    return subj, {"In-Reply-To": mid, "References": refs}


def _audit(conn, plan_id, outcome: str, reason: str, detail: dict | None = None) -> None:
    conn.execute("INSERT INTO order_audit(created_at, mode, plan_id, outcome, failed_check, checks) "
                 "VALUES (?,?,?,?,?,?)", (db.now_iso(), "email", plan_id, outcome, reason,
                                          json.dumps([detail or {}])))


def pending(conn, settings: Settings, now: datetime) -> bool:
    """Anything a reply could still be about: a plan code or preview from the last two code lifetimes (so a late
    or repeated reply still gets its "not accepted"), or an order not yet filled (STOP)."""
    ensure_schema(conn)
    c = cfg(settings)
    since = (now - timedelta(hours=2 * float(c["code_ttl_hours"]))).isoformat()
    return bool(conn.execute("SELECT 1 FROM approval_codes WHERE created_at >= ?", (since,)).fetchone()
                or conn.execute("SELECT 1 FROM approval_previews WHERE created_at >= ?", (since,)).fetchone()
                or conn.execute("SELECT 1 FROM orders WHERE status IN ('working', 'partial')").fetchone())


def check(settings: Settings, *, fetch: Callable[[Settings, datetime], list[Message]] = imap_fetch,
          get_broker=None, now: datetime | None = None, totp_now: float | None = None, send_email=None,
          force: bool = False) -> dict:
    """One poll: read replies, act on valid ones. Never raises for a bad message."""
    c = cfg(settings)
    if not (c["email_enabled"] and broker.cfg(settings)["enabled"]):
        return {"status": "ok", "skipped": "email approvals are off"}
    now = now or datetime.now(timezone.utc)
    send_email = send_email or _send_email
    with db.connect() as conn:
        if not force and not pending(conn, settings, now):
            return {"status": "ok", "skipped": "nothing pending"}
    msgs = fetch(settings, now - timedelta(days=2))
    out = {"status": "ok", "read": len(msgs), "accepted": [], "rejected": []}
    allowed = notify.recipients()
    for msg in msgs:
        mid = (msg.get("Message-ID") or "").strip() or hashlib.sha256(msg.as_bytes()).hexdigest()
        with db.connect() as conn:
            ensure_schema(conn)
            if conn.execute("SELECT 1 FROM approval_messages WHERE message_id = ?", (mid,)).fetchone():
                continue
            cmd = command(msg)
            ok, reason, trusted = sender_ok(msg, allowed, c["require_auth"])
            if cmd is None and ok:
                ok, reason = False, "no APPROVE/SEND/STOP line above the quoted text"
            plan_id = cmd[1] if cmd else None
            result = None
            subj, hdrs = thread_of(msg)

            def reply(st, _title, body, kind, _s=subj, _h=hdrs):
                send_email(st, _s, body, kind, _h)
            if ok:
                try:
                    result = _act(conn, settings, c, cmd, now, totp_now, get_broker, reply)
                except Rejected as r:
                    ok, reason = False, str(r)
                except Exception as exc:  # noqa: BLE001
                    log.exception("approval message failed")
                    ok, reason = False, f"error: {type(exc).__name__}: {exc}"
            conn.execute("INSERT INTO approval_messages(message_id, seen_at, outcome, reason) VALUES (?,?,?,?)",
                         (mid, db.now_iso(), "accepted" if ok else "rejected", reason))
            _audit(conn, plan_id, "email_accepted" if ok else "email_rejected", reason or (cmd[0] if cmd else ""),
                   {"from": parseaddr(msg.get("From", ""))[1], "verb": cmd[0] if cmd else None})
            conn.commit()
            if ok:
                out["accepted"].append(result)
            else:
                out["rejected"].append({"plan": plan_id, "reason": reason})
                log.warning("approval email rejected: %s", reason)
                if trusted and cmd:     # the owner's own, authenticated reply: say why
                    reply(settings, f"Not accepted: {cmd[0]} for plan #{plan_id}",
                               f"<p>Your {cmd[0]} for plan #{plan_id} was not accepted: {htmllib.escape(reason)}.</p>"
                               "<p>Nothing was sent to the broker.</p>", f"approval-reject-{plan_id}")
    return out


class Rejected(Exception):
    pass


def _act(conn, settings, c, cmd, now, totp_now, get_broker, send_email) -> dict:
    verb, plan_id, rest = cmd
    plan = db.get_plan(conn, plan_id)
    if plan is None:
        raise Rejected(f"no plan #{plan_id}")
    brk = (get_broker or broker.get_broker)(settings)
    if verb == "APPROVE":
        return _approve(conn, settings, c, plan, rest, now, brk, send_email)
    if verb == "SEND":
        return _send(conn, settings, c, plan, rest, now, totp_now, brk, send_email)
    return _stop(conn, settings, plan, brk, send_email)


def labels(settings: Settings, orders: list[dict]) -> dict[tuple[str, str], str]:
    """A short reply label per order: the owner's initial (S, V) when the plan has one ticker, the initial plus
    the ticker (STEAM) when it has several; A, B, C... if two owners share an initial."""
    owners = {p.account: p.owner for p in settings.positions}
    accts = sorted({o["account"] for o in orders})
    initial = {a: (re.sub(r"[^A-Za-z]", "", owners.get(a, a)) or "X")[0].upper() for a in accts}
    if len(set(initial.values())) < len(accts):
        initial = {a: CODE_ALPHABET[i] if i < 26 else f"A{i}" for i, a in enumerate(accts)}
    multi = len({o["ticker"] for o in orders}) > 1
    return {(o["account"], o["ticker"]): initial[o["account"]] + (re.sub(r"[^A-Z]", "", o["ticker"].upper())
                                                                  if multi else "") for o in orders}


def open_steps(conn, plan_row) -> list[tuple[str, str]]:
    """(account, ticker) steps of the plan with no live or filled order yet."""
    out = []
    for acct in broker.accounts_in_plan(plan_row):
        for st in broker.plan_steps(plan_row, acct):
            if not conn.execute("SELECT 1 FROM orders WHERE plan_id = ? AND account = ? AND ticker = ? AND status IN "
                                "('sending','working','partial','filled','unknown')",
                                (plan_row["id"], acct, st["ticker"])).fetchone():
                out.append((acct, st["ticker"]))
    return out


def _approve(conn, settings, c, plan, rest, now, brk, send_email) -> dict:
    pid = plan["id"]
    row = conn.execute("SELECT * FROM approval_codes WHERE plan_id = ?", (pid,)).fetchone()
    if row is None or not rest:
        raise Rejected("missing or unknown approval code")
    if row["used_at"]:
        raise Rejected("this approval code was already used: every order of the plan was sent")
    if datetime.fromisoformat(row["created_at"]) < now - timedelta(hours=float(c["code_ttl_hours"])):
        raise Rejected(f"the approval code is older than {c['code_ttl_hours']} hours")
    if not hmac.compare_digest(row["code_hash"], _hash(rest[0])):
        raise Rejected("wrong approval code")
    todo = open_steps(conn, plan)
    if not todo:
        raise Rejected("every order of this plan was already sent")
    # The code stays valid until every step of the plan has an order (or it expires); a new APPROVE closes
    # older previews, so only the newest can be sent.
    if plan["status"] != "approved":
        db.set_plan_status(conn, pid, "approved", "approved by email")
    conn.execute("UPDATE approval_previews SET status = 'expired' WHERE plan_id = ? AND status = 'open'", (pid,))
    orders, refused = [], []
    for acct in sorted({a for a, _ in todo}):
        for r in broker.place_order(conn, settings, brk, pid, acct, confirmed=True, send=False, now=now):
            if r["ticker"] and (acct, r["ticker"]) not in todo:    # already sent earlier: not in this preview
                continue
            if r["outcome"] == "refused":
                refused.append({"account": acct, "ticker": r["ticker"], "reason": f"{r['failed_check']}: {r['detail']}"})
            else:
                orders.append(r["order"] | {"warnings": r["warnings"],
                                            "estimated": r["preview"].get("estimated_proceeds")})
    if not orders:
        send_email(settings, f"Plan #{pid}: nothing can be sent",
                   _refusals_html(refused) + "<p>No order passed the checks; nothing was sent.</p>",
                   f"approval-preview-{pid}")
        return {"plan": pid, "verb": "APPROVE", "orders": 0}
    lab = labels(settings, orders)
    owners = {p.account: p.owner for p in settings.positions}
    for o in orders:
        o["label"] = lab[(o["account"], o["ticker"])]
        o["owner"] = owners.get(o["account"], o["account"])
    total = sum(o["shares"] for o in orders)
    conn.execute("INSERT INTO approval_previews(plan_id, created_at, total_shares, orders, status) "
                 "VALUES (?,?,?,?, 'open')", (pid, now.isoformat(), total, json.dumps(orders)))
    ttl = c["preview_ttl_minutes"]
    send_email(settings, f"Confirm plan #{pid} (reply within {ttl} min)",
               preview_html(pid, orders, refused, ttl, code=rest[0].upper()), f"approval-preview-{pid}")
    return {"plan": pid, "verb": "APPROVE", "orders": len(orders), "total": total,
            "reply": send_line(pid, orders)}


def send_line(pid: int, orders: list[dict]) -> str:
    return f"SEND {pid} " + " ".join(f"{o['label']}{o['shares']}" for o in orders)


def parse_counts(tokens: list[str], orders: list[dict]) -> dict[str, int]:
    """{label: shares} from tokens like S19 V27 (any order). Raises Rejected for anything it can't take."""
    by_label = {o["label"]: o for o in orders}
    counts: dict[str, int] = {}
    for tok in tokens:
        m = re.fullmatch(r"([A-Za-z]+)[:=]?(\d+)", tok)
        if not m:
            example = " ".join(f"{o['label']}{o['shares']}" for o in orders)
            raise Rejected(f"can't read {tok!r}: give shares per account, like {example}")
        lab, n = m.group(1).upper(), int(m.group(2))
        if lab not in by_label:
            raise Rejected(f"unknown account label {lab}; the preview uses {', '.join(by_label)}")
        if lab in counts:
            raise Rejected(f"{lab} is given twice")
        if n > by_label[lab]["shares"]:
            raise Rejected(f"{lab} asked {n} but the preview was {by_label[lab]['shares']}; reply APPROVE for a "
                           "new preview")
        counts[lab] = n
    if not any(counts.values()):
        raise Rejected("no shares asked for any account; nothing was sent")
    return counts


def _send(conn, settings, c, plan, rest, now, totp_now, brk, send_email) -> dict:
    pid = plan["id"]
    pv = conn.execute("SELECT * FROM approval_previews WHERE plan_id = ? ORDER BY id DESC LIMIT 1", (pid,)).fetchone()
    if pv is None or pv["status"] != "open":
        raise Rejected("no open preview for this plan; reply APPROVE first" if pv is None
                       else f"the preview is {pv['status']}")
    if datetime.fromisoformat(pv["created_at"]) < now - timedelta(minutes=float(c["preview_ttl_minutes"])):
        conn.execute("UPDATE approval_previews SET status = 'expired' WHERE id = ?", (pv["id"],))
        raise Rejected(f"the preview is older than {c['preview_ttl_minutes']} minutes; nothing was sent")
    orders = json.loads(pv["orders"])
    if len(rest) < 2 or not re.fullmatch(r"\d{6}", rest[-1]):
        raise Rejected(f"SEND needs shares per account and the authenticator code, like "
                       f"{send_line(pid, orders)} 123456")
    counts = parse_counts(rest[:-1], orders)
    if not totp_verify(conn, env("APPROVAL_TOTP_SECRET"), rest[-1], totp_now):
        raise Rejected("authenticator code wrong, expired or already used")
    conn.execute("UPDATE approval_previews SET status = 'sent' WHERE id = ?", (pv["id"],))
    conn.commit()
    lines, sent = [], 0
    for acct in sorted({o["account"] for o in orders}):
        mine = [o for o in orders if o["account"] == acct]
        want = {o["ticker"]: counts.get(o["label"], 0) for o in mine}
        for o in mine:
            if not want[o["ticker"]]:
                lines.append(f"SKIPPED {o['label']} {o['owner']} {o['ticker']}: 0 shares asked")
        if not any(want.values()):
            continue
        for r in broker.place_order(conn, settings, brk, pid, acct, confirmed=True, now=now, shares=want):
            if r["outcome"] == "sent":
                sent += 1
                lines.append(f"SENT {acct} {r['order']['side']} {r['order']['shares']} {r['ticker']} limit "
                             f"{r['order']['limit_price']:.2f}: order #{r['order_id']}, {r['status']}")
            else:
                lines.append(f"{r['outcome'].upper()} {acct} {r['ticker'] or ''}: "
                             f"{r.get('failed_check') or ''} {r.get('detail') or ''}")
    left = open_steps(conn, db.get_plan(conn, pid))
    if not left:
        conn.execute("UPDATE approval_codes SET used_at = ? WHERE plan_id = ?", (db.now_iso(), pid))
    tail = (f"<p>Not sent yet: {htmllib.escape(', '.join(f'{a} {t}' for a, t in left))}. Reply APPROVE {pid} "
            "&lt;code&gt; for a new preview to send it later (the code from the plan email works for 24 hours).</p>"
            if left else "")
    send_email(settings, f"Plan #{pid}: {sent} order{'s' if sent != 1 else ''} sent",
               "<p>" + "<br>".join(htmllib.escape(x) for x in lines) + "</p>" + tail +
               f"<p>Reply STOP {pid} to cancel any order that has not filled.</p>", f"approval-result-{pid}")
    return {"plan": pid, "verb": "SEND", "sent": sent, "lines": lines, "left": left}


def _stop(conn, settings, plan, brk, send_email) -> dict:
    pid = plan["id"]
    conn.execute("UPDATE approval_previews SET status = 'stopped' WHERE plan_id = ? AND status = 'open'", (pid,))
    canceled = []
    for o in conn.execute("SELECT * FROM orders WHERE plan_id = ? AND status IN ('working', 'partial')", (pid,)):
        brk.cancel(o["broker_id"])
        conn.execute("UPDATE orders SET status = 'canceled', updated_at = ? WHERE id = ?", (db.now_iso(), o["id"]))
        canceled.append(o["id"])
    send_email(settings, f"Plan #{pid}: stopped",
               f"<p>Preview closed. {len(canceled)} open order(s) canceled"
               f"{': #' + ', #'.join(map(str, canceled)) if canceled else ''}.</p>", f"approval-stop-{pid}")
    return {"plan": pid, "verb": "STOP", "canceled": canceled}


def _refusals_html(refused: list[dict]) -> str:
    if not refused:
        return ""
    return "<p>Refused:<br>" + "<br>".join(htmllib.escape(f"{r['account']} {r['ticker'] or ''}: {r['reason']}")
                                           for r in refused) + "</p>"


def preview_html(pid: int, orders: list[dict], refused: list[dict], ttl, code: str = "<code>") -> str:
    rows, warn_lines = [], []
    for o in orders:
        warn_lines += [f"⚠ {o['owner']} {o['ticker']}: {w}" for w in o["warnings"]]
        rows.append(f"<tr><td style='padding:4px 8px'><b>{htmllib.escape(o['label'])}</b></td>"
                    f"<td style='padding:4px 8px'>{htmllib.escape(o['owner'])}</td>"
                    f"<td style='padding:4px 8px'>{o['side'].upper()} {o['shares']} {o['ticker']}</td>"
                    f"<td style='padding:4px 8px'>{o['order_type']} {o['limit_price']:.2f} {o['duration']}</td>"
                    f"<td style='padding:4px 8px'>est. ${o['estimated'] or 0:,.2f}</td></tr>")
    top = ("<p style='color:#b45309'><b>" + "<br>".join(htmllib.escape(w) for w in warn_lines) + "</b></p>"
           if warn_lines else "<p>No warnings.</p>")
    labs = ", ".join(f"{o['label']} = {o['owner']}" + (f" {o['ticker']}" if len(o['label']) > 1 else "")
                     for o in orders)
    return (top + f"<p>Live preview for plan #{pid}. Nothing has been sent.</p>"
            f"<table style='border-collapse:collapse;font-size:14px'>{''.join(rows)}</table>"
            + _refusals_html(refused) +
            f"<p><b>To send, reply within {ttl} minutes:</b><br><code>{htmllib.escape(send_line(pid, orders))} "
            f"&lt;6-digit code from your authenticator app&gt;</code><br>"
            f"One count per account ({htmllib.escape(labs)}). A smaller number sends fewer shares; 0, or leaving an "
            "account out, sends nothing for it (you can send it later with a new APPROVE).<br>"
            f"To cancel: <code>STOP {pid}</code><br>Missed the window? Reply "
            f"<code>APPROVE {pid} {htmllib.escape(code)}</code> again for a fresh preview.</p>"
            "<p>The orders are checked again when you reply; prices may have moved.</p>")
