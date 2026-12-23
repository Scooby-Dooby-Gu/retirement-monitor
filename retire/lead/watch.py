"""Watch the lead trader's Discord channels and email their moves, with the share deltas for each account.

How it works (every tick while enabled, see data/lead/watch.yaml):
  1. A headless Chrome, using its own saved Discord sign-in (data/discord-profile), reads the latest
     messages in the channels named in LEAD_DISCORD_CHANNELS. Nothing is ever typed or posted in Discord.
  2. New messages are stored in the `lead_messages` table. The first run only records what is there.
  3. New messages from the trader (watch.yaml `authors`) go through Python's trade rule; trades are always
     emailed, and the rest are sorted by Jev (see `classifier`). With classifier "opus", they are sent, with
     their pictures, to Claude Opus, which pulls out the moves
     (ticker, action, weight before/after) and sorts the batch: "trade" (a buy, sell, weight change or
     hedge), "view_change" (a view on an index, sector or stock that differs from his last 6 months of
     posts and call notes) or "chatter". Code then turns each stated weight into share counts for
     each account at the latest price.
  4. Only trades and view changes are emailed. Chatter is kept in lead_messages (alerted=2) and appended
     to data/lead/suppressed.jsonl, so nothing is lost. If Opus is unavailable or over budget, the email
     still goes out with the raw messages (fail open). Set email_chatter: true in watch.yaml to email all.

Sign in once with `retire lead login`. Reading Discord is in discord.py, the trade rule in parse.py, the model
reads in readers.py, the trader's context in context.py, and the share arithmetic in book.py.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from .. import db, market, notify, states
from ..states import LeadPost
from ..config import Settings
from . import LEAD_DIR, book, cfg, discord, readers
from .parse import looks_like_trade

log = logging.getLogger(__name__)

SUPPRESSED_LOG = LEAD_DIR / "suppressed.jsonl"   # every batch judged chatter, one JSON line each


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS lead_messages (
    id TEXT PRIMARY KEY,          -- Discord message id
    channel TEXT NOT NULL,
    posted_at TEXT,
    author TEXT,
    text TEXT,
    images TEXT,                  -- JSON list of URLs
    seen_at TEXT NOT NULL,
    alerted INTEGER NOT NULL DEFAULT 0,   -- states.LeadPost: 0 new, 1 emailed, 2 judged chatter and held back
    extraction TEXT               -- Opus's JSON read of the message batch it was in
    , reply_to TEXT               -- JSON {id, author, text} of the message this post replies to; NULL if none
);
"""


def ensure_schema(conn) -> None:
    """Create the table, and add the column that tables made before 2026-12-23 don't have."""
    conn.executescript(SCHEMA_SQL)
    if "reply_to" not in {r["name"] for r in conn.execute("PRAGMA table_info(lead_messages)")}:
        conn.execute("ALTER TABLE lead_messages ADD COLUMN reply_to TEXT")


# ------------------------------------------------------------------------------------------------- store
def _store(channel: str, msgs: list[dict]) -> list[dict]:
    """Save messages, fill in grouped authors, return the ones not seen before."""
    new = []
    with db.connect() as conn:
        ensure_schema(conn)
        prev_author = None
        if msgs:
            row = conn.execute("SELECT author FROM lead_messages WHERE channel=? AND CAST(id AS INTEGER) < ? "
                               "ORDER BY CAST(id AS INTEGER) DESC LIMIT 1", (channel, int(msgs[0]["id"]))).fetchone()
            prev_author = row["author"] if row else None
        for m in msgs:
            m["author"] = m["author"] or prev_author
            prev_author = m["author"]
            if conn.execute("SELECT 1 FROM lead_messages WHERE id=?", (m["id"],)).fetchone():
                continue
            r = m.get("reply_to")
            if r and r.get("id"):   # prefer the stored message: Discord may shorten the quote
                q = conn.execute("SELECT author, text FROM lead_messages WHERE id=?", (r["id"],)).fetchone()
                if q and q["text"]:
                    r = m["reply_to"] = dict(r, author=q["author"] or r.get("author"), text=q["text"])
            conn.execute("INSERT INTO lead_messages(id, channel, posted_at, author, text, images, seen_at, reply_to) "
                         "VALUES (?,?,?,?,?,?,?,?)", (m["id"], channel, m["time"], m["author"], m["text"],
                                                     json.dumps(m["imgs"]), db.now_iso(), json.dumps(r) if r else None))
            new.append({**m, "channel": channel})
    return new


def read_channels(settings: Settings) -> dict[str, list[dict]]:
    c = cfg(settings)
    return discord.read_channels(c["channels"], headless=c["headless"])


def login(settings: Settings) -> bool:
    return discord.login(next(iter(cfg(settings)["channels"].values())))


def _is_seeded(channel: str) -> bool:
    with db.connect() as conn:
        ensure_schema(conn)
        return conn.execute("SELECT 1 FROM lead_messages WHERE channel=? LIMIT 1", (channel,)).fetchone() is not None


# ----------------------------------------------------------------------------------------------- deltas
def deltas(settings: Settings, moves: list[dict], prices: dict[str, float]) -> list[dict]:
    """Per move and account: shares now, shares at the trader's new weight, and the difference (book.delta_rows)."""
    try:
        restricted = book.load()["restricted"]
    except FileNotFoundError:
        restricted = set()
    restricted |= {t.upper() for t in cfg(settings).get("restricted", [])}
    weights, instruments, extra = {}, {}, {}
    for mv in moves:
        t = mv["ticker"].upper()
        to = mv.get("weight_to_pct")
        # "sell" with no weight means all of it, unless the name came only from the message he replied to
        weights[t] = 0.0 if to is None and mv["action"] == "sell" and not mv.get("from_reply") else to
        instruments[t] = mv["instrument"]
        extra[t] = {"action": mv["action"], "from": mv.get("weight_from_pct")}
    return book.delta_rows(settings, weights, prices, restricted, instruments, extra)


# ------------------------------------------------------------------------------------------------- job
def run(settings: Settings, *, dry_run: bool = False, seed: bool = False, now: datetime | None = None) -> dict:
    summary = _run(settings, dry_run=dry_run, seed=seed)
    try:
        d = maybe_digest(settings, now=now, dry_run=dry_run)
        if d:
            summary["digest"] = d
    except Exception:  # noqa: BLE001  the digest must never break the watcher
        log.exception("leadwatch: digest failed")
    return summary


def _run(settings: Settings, *, dry_run: bool = False, seed: bool = False) -> dict:
    c = cfg(settings)
    authors = {a.lower() for a in c["authors"]}
    pages = read_channels(settings)
    summary = {"status": "ok", "new": 0, "from_lead": 0, "emailed": None}
    fresh = []
    for ch, msgs in pages.items():
        first_time = not _is_seeded(ch)
        new = _store(ch, msgs)
        summary["new"] += len(new)
        if seed or first_time:
            continue  # first run: record what's there without alerting
        fresh += [m for m in new if (m["author"] or "").lower() in authors]
    summary["from_lead"] = len(fresh)
    if not fresh:
        return summary
    fresh.sort(key=lambda m: m["time"] or "")

    if c.get("classifier") == "jev":
        j = None
        if looks_like_trade(fresh, c["list_channels"]):
            verdict = "trade"            # Python's rule: trades are always emailed, no model decides
            reason = "Trade wording or a portfolio-list post (Python rule), so always sent."
        else:
            j = readers.classify_jev(settings, fresh)
            verdict = readers.jev_verdict(j, c)
            reason = ("Jev: " + _odds(j)) if j else "Jev didn't answer, so this was sent anyway."
        summary["category"], summary["jev"] = verdict, j
        if verdict == "chatter":
            _suppress(fresh, {"classifier": "jev", "jev": j, "category": "chatter",
                              "category_reason": _odds(j), "summary": None}, dry_run)
            summary["emailed"] = "suppressed (chatter): " + _odds(j)
            return summary
        ex = None
        if verdict in ("trade", "unread"):   # read tickers and weights for the share table
            ex = readers.extract(settings, fresh) if c.get("extract_with") == "opus" else readers.extract_gemma(settings, fresh)
        ex = dict(ex or {"summary": None, "is_portfolio_change": verdict == "trade", "full_list": False, "moves": []},
                  category=verdict if verdict != "unread" else "trade", category_reason=reason,
                  view_changes=(ex or {}).get("view_changes", []))
    else:
        ex = readers.extract(settings, fresh)
        verdict = worth_email(ex, c)
        summary["category"] = verdict
        if verdict == "chatter":
            _suppress(fresh, ex, dry_run)
            summary["emailed"] = "suppressed (chatter): " + (ex.get("category_reason") or "")
            return summary
    moves = (ex or {}).get("moves", [])
    changed = [m for m in moves if m["action"] != "hold"] if (ex or {}).get("full_list") else moves
    prices = market.latest_prices(list({m["ticker"].upper() for m in moves} | set(settings.tickers)))
    rows = deltas(settings, changed, prices)
    full_rows = deltas(settings, moves, prices) if (ex or {}).get("full_list") else []

    tickers = ", ".join(dict.fromkeys(m["ticker"].upper() for m in changed)) if changed else ""
    name = c["display_name"]
    prefix = f"{name} view: " if verdict == "view_change" and not tickers else f"{name}: "
    if (ex or {}).get("unclear"):
        tickers = ""                     # the summary says what is and isn't clear (parse.unclear_summary)
    subject = prefix + (tickers or ((ex or {}).get("summary") or fresh[-1]["text"] or "new post")[:70])
    html = notify.render("leadwatch.html", name=name, msgs=fresh, ex=ex, rows=rows, full_rows=full_rows,
                         when=datetime.now(settings.tz).strftime("%a %b %-d, %-I:%M %p ET"),
                         to_et=lambda iso: _to_et(settings, iso))
    summary["emailed"] = notify.deliver(subject, html, kind="leadwatch", dry_run=dry_run)
    if not dry_run:
        _mark(fresh, LeadPost.EMAILED, ex)
    return summary


def _odds(j: dict | None) -> str:
    if not j:
        return ""
    p = j["probabilities"]
    return ", ".join(f"{k.replace('_', ' ')} {p.get(k, 0):.0%}" for k in ("trade", "view_change", "chatter")) + "."


def worth_email(ex: dict | None, c: dict) -> str:
    """'trade', 'view_change', 'chatter', or 'unread' (Opus didn't answer: email anyway, nothing is dropped)."""
    if not ex:
        return "unread"
    cat = ex.get("category") or "view_change"
    if ex.get("moves") or ex.get("is_portfolio_change"):
        cat = "trade"
    if cat == "chatter" and c.get("email_chatter"):
        return "chatter_emailed"
    return cat


def _suppress(msgs: list[dict], ex: dict, dry_run: bool) -> None:
    """Keep chatter out of the inbox but on record: lead_messages.alerted=2 plus a line in suppressed.jsonl."""
    rec = {"logged_at": db.now_iso(), "reason": ex.get("category_reason"), "summary": ex.get("summary"),
           "posts": [{"id": m["id"], "channel": m["channel"], "time": m["time"], "text": m["text"],
                      "images": m.get("imgs", [])} for m in msgs]}
    log.info("leadwatch: not emailing %d chatter post(s): %s", len(msgs), rec["reason"])
    if dry_run:
        return
    SUPPRESSED_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SUPPRESSED_LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    _mark(msgs, LeadPost.HELD_BACK, ex)


def _mark(msgs: list[dict], state: LeadPost, ex: dict | None) -> None:
    """Move stored posts from new to emailed or held_back (states.LeadPost), with the read that decided it."""
    with db.connect() as conn:
        for m in msgs:
            row = conn.execute("SELECT alerted FROM lead_messages WHERE id=?", (m["id"],)).fetchone()
            new = states.check(LeadPost, row["alerted"] if row else None, state)
            conn.execute("UPDATE lead_messages SET alerted=?, extraction=? WHERE id=?",
                         (int(new), json.dumps(ex), m["id"]))


# ----------------------------------------------------------------------------------------------- digest
DIGEST_HTML = """{% extends "base.html" %}
{% block kicker %}{{ name }}'s Discord · {{ day }}{% endblock %}
{% block title %}{{ n }} post{{ 's' if n != 1 }} held back today{% endblock %}
{% block body %}
<tr><td style="padding:12px 24px 4px 24px;font-size:13px;color:#6b6760;">These weren't emailed because Jev read them as
chatter (not a trade, no change in his view). Listed so nothing is lost; reply-worthy ones mean the filter needs a look.</td></tr>
{% for b in batches %}
<tr><td style="padding:10px 24px 2px 24px;font-size:12px;color:#6b6760;">{{ b.when }} · {{ b.reason }}</td></tr>
{% for p in b.posts %}
<tr><td style="padding:2px 24px 2px 36px;font-size:14px;line-height:1.45;white-space:pre-wrap;">{{ p.text or '(image only)' }}{% if p.images %} <a href="{{ p.images[0] }}">[image]</a>{% endif %}</td></tr>
{% endfor %}
{% endfor %}
{% endblock %}"""


def maybe_digest(settings: Settings, now: datetime | None = None, dry_run: bool = False) -> str | None:
    """Once a day at digest_at (ET): one email listing the posts held back as chatter since the last digest."""
    c = cfg(settings)
    if not c.get("digest") or not SUPPRESSED_LOG.exists():
        return None
    now = (now or datetime.now(timezone.utc)).astimezone(settings.tz)
    if now.strftime("%H:%M") < c.get("digest_at", "21:45"):
        return None
    day = now.strftime("%Y-%m-%d")
    with db.connect() as conn:
        if db.run_done(conn, "leadwatch_digest", day):
            return None
        last = conn.execute("SELECT MAX(created_at) FROM runs WHERE kind='leadwatch_digest' AND status='ok'").fetchone()[0]
    recs = [json.loads(l) for l in SUPPRESSED_LOG.read_text().splitlines() if l.strip()]
    recs = [r for r in recs if not last or r["logged_at"] > last]
    if recs:
        batches = [{"when": _to_et(settings, (r["posts"] or [{}])[0].get("time")), "reason": r.get("reason") or "",
                    "posts": r["posts"]} for r in recs]
        n = sum(len(b["posts"]) for b in batches)
        html = notify._jinja.from_string(DIGEST_HTML).render(name=c["display_name"], day=now.strftime("%a %b %-d"),
                                                             n=n, batches=batches)
        out = notify.deliver(f"{c['display_name']}: {n} post{'s' if n != 1 else ''} held back today", html,
                             kind="leadwatch_digest", dry_run=dry_run)
    else:
        out = "nothing held back"
    if not dry_run:
        with db.connect() as conn:
            db.record_run(conn, "leadwatch_digest", day, "ok", out[:200])
    return out


def _to_et(settings: Settings, iso: str | None) -> str:
    if not iso:
        return ""
    t = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(settings.tz)
    return t.strftime("%a %b %-d, %-I:%M %p ET")


def due_slot(settings: Settings, now: datetime) -> str | None:
    """The run slot for this tick, or None outside the configured hours."""
    c = cfg(settings)
    if not c["enabled"]:
        return None
    start, end = c["hours"]
    hhmm = now.strftime("%H:%M")
    if not (start <= hhmm <= end):
        return None
    step = max(5, int(c["every_minutes"]))
    minute = (now.hour * 60 + now.minute) // step * step
    return f"{now:%Y-%m-%d}T{minute // 60:02d}:{minute % 60:02d}"
