"""The lead trader's process and views, with recency built in: their latest trades (newest first, with ages)
above the dated call notes in data/lead/context.md. Given to the models that read their new posts."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone

from .. import db
from ..config import Settings
from . import LEAD_DIR, watch_yaml

TRADE_LOG = LEAD_DIR / "trade_log.csv"   # trades transcribed by hand from the channel
CONTEXT = LEAD_DIR / "context.md"         # call notes distilled; see data/lead/calls/
# A saved read of one channel's past posts (a JSON list of {id, time, author, text, imgs}). In watch.yaml:
# history_file (path under data/lead/), history_channel (the channel it came from) and history_authors (names
# that count as the trader in this file only, e.g. an old account; default: the authors key).
HISTORY = LEAD_DIR / (watch_yaml().get("history_file") or "history/posts_raw.json")


def _authors() -> set[str]:
    return {a.lower() for a in (watch_yaml().get("authors") or [])}


def _history_authors() -> set[str]:
    return {a.lower() for a in (watch_yaml().get("history_authors") or [])} | _authors()


def latest_actions(settings: Settings, now: datetime | None = None, days: int = 60) -> list[dict]:
    """The trader's trades in the last `days`, newest first: the transcribed log plus moves the watcher has read since."""
    from .watch import SCHEMA_SQL

    now = now or datetime.now(timezone.utc)
    out = []
    if TRADE_LOG.exists():
        for r in csv.DictReader(TRADE_LOG.open()):
            out.append({"date": r["date"], "what": f"{r['action']} {r['instrument']}: {r['detail']}"})
    with db.connect() as conn:
        conn.executescript(SCHEMA_SQL)
        rows = conn.execute("SELECT posted_at, extraction FROM lead_messages WHERE extraction IS NOT NULL").fetchall()
    now_iso = now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    for r in rows:
        if (r["posted_at"] or "")[:19] >= now_iso:
            continue   # read after `now` (a replay of the past)
        ex = json.loads(r["extraction"] or "null") or {}
        for mv in ex.get("moves", []):
            if mv["action"] == "hold":
                continue
            w = "" if mv.get("weight_to_pct") is None else f" to {mv['weight_to_pct']:g}%"
            day = (r["posted_at"] or "")[:10]
            # Already in the transcribed log for that day (e.g. the Dec 3 test replay): don't list it twice.
            if any(a["date"] == day and mv["ticker"].upper() in a["what"].upper() for a in out):
                continue
            out.append({"date": day, "what": f"{mv['action']} {mv['ticker']}{w}. {mv.get('note', '')}".strip()})
    cutoff = (now - timedelta(days=days)).strftime("%Y-%m-%d")
    today = now.strftime("%Y-%m-%d")   # nothing after `now` (matters when replaying the past)
    seen, uniq = set(), []
    for a in sorted(out, key=lambda a: a["date"], reverse=True):
        key = (a["date"], a["what"][:40])
        if cutoff <= a["date"] <= today and key not in seen:
            seen.add(key)
            uniq.append(a)
    return uniq


def recent_posts(before: datetime, days: int = 180, authors: set[str] | None = None) -> list[dict]:
    """The trader's own posts in the `days` before `before`, oldest first: the saved history file plus everything the
    watcher has stored since (both channels). Each is {id, time, channel, text, images}."""
    from .watch import SCHEMA_SQL

    authors = {a.lower() for a in authors} if authors else _authors()
    lo = (before - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S")
    hi = before.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    posts: dict[str, dict] = {}
    if HISTORY.exists():
        hist_channel = watch_yaml().get("history_channel") or "history"
        prev = None
        for m in json.loads(HISTORY.read_text()):
            prev = m.get("author") or prev
            if (prev or "").lower() in _history_authors() | authors:
                posts[m["id"]] = {"id": m["id"], "time": m["time"], "channel": hist_channel,
                                  "text": m.get("text") or "", "images": len(m.get("imgs") or [])}
    with db.connect() as conn:
        conn.executescript(SCHEMA_SQL)
        for r in conn.execute("SELECT id, channel, posted_at, author, text, images FROM lead_messages"):
            if (r["author"] or "").lower() in authors:
                posts[r["id"]] = {"id": r["id"], "time": r["posted_at"], "channel": r["channel"],
                                  "text": r["text"] or "", "images": len(json.loads(r["images"] or "[]"))}
    out = [p for p in posts.values() if p["time"] and lo <= p["time"][:19] < hi and (p["text"] or p["images"])]
    return sorted(out, key=lambda p: p["time"])


def history_blocks(before: datetime, days: int = 180, max_chars: int = 600) -> list[str]:
    """The trader's last `days` of posts as text, one block per calendar month (oldest first), so that every month but
    the current one stays identical from call to call and can be cached."""
    months: dict[str, list[str]] = {}
    for p in recent_posts(before, days):
        text = " ".join(p["text"].split())[:max_chars] or ""
        if p["images"]:
            text = (text + f" [{p['images']} image{'s' if p['images'] > 1 else ''}]").strip()
        months.setdefault(p["time"][:7], []).append(f"{p['time'][:16].replace('T', ' ')} #{p['channel']}: {text}")
    name = watch_yaml().get("display_name") or "The lead trader"
    return [f"{name}'s posts, {m} (UTC times):\n" + "\n".join(lines) for m, lines in months.items()]


def context_text(settings: Settings, now: datetime | None = None, notes: bool = True) -> str:
    """The trader's context with recency built in: their latest actions (newest first, with ages) above the dated call notes.
    notes=False leaves out the call notes (a replay of the past, where later notes would leak the future)."""
    now = now or datetime.now(timezone.utc)
    parts = [f"Today is {now:%Y-%m-%d}."]
    acts = latest_actions(settings, now)
    if acts:
        lines = []
        for a in acts:
            age = (now.date() - datetime.strptime(a["date"], "%Y-%m-%d").date()).days
            lines.append(f"- {a['date']} ({age} days ago): {a['what']}")
        parts.append("## Latest actions (newest first; these override older views)\n" + "\n".join(lines))
    if notes and CONTEXT.exists():
        parts.append(CONTEXT.read_text())
    return "\n\n".join(parts) if len(parts) > 1 else ""
