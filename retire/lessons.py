"""Gated lessons for the Neon agent: the store, the case tags, the matching, and the lesson-set version.

A lesson is a short rule Opus proposes in the monthly round (research/dspy_neon/lesson_round.py). It reaches the
agent only after it passed the gate there: better than the current brief and the momentum rule on cases Opus
never saw, by more than Neon's own run-to-run noise. Until then it is stored, not shown.

  candidate ──screen + confirm──▶ live ──fails the re-check twice──▶ retired
      │                            └── pushed out by a better one (8 live at most) ──▶ retired
      ├──fails the gate──▶ rejected      (kept, so Opus is told not to propose it again)
      └──too few cases──▶ waiting        (re-tried when more cases have matched)

Code, not the agent, picks which lessons an alert sees: the live lessons whose tags all match the alert's tags,
at most MAX_SHOWN, largest gate margin first. They go in the alert brief after the context lines, not in the
system prompt, so the provider's cache of the fixed prompt start keeps working. Shown only when config
`learning.lessons` is true.

The set of live lessons has a version (L0 = none, then L1, L2, ...), bumped on any change. Every agent decision
records the version and the lesson ids it was shown (decisions.lesson_set, decisions.lessons_shown), so live
results before and after a change are kept apart.

The old one-line notes (`lessons` table, learn.write_lessons) are a different thing: untested, never shown to the
agent any more. This module's table is `lesson_rules`.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3

import pandas as pd

from . import db, owners, states
from .momentum import momentum_call

MAX_LIVE = 8
MAX_SHOWN = 3
STATUSES = tuple(x.value for x in states.LessonStatus)

SCHEMA = """
CREATE TABLE IF NOT EXISTS lesson_rules (  -- gated lessons (lessons.py); the old one-line notes are `lessons`
    id          INTEGER PRIMARY KEY,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    round       TEXT NOT NULL,         -- the round that proposed it, YYYY-MM
    text        TEXT NOT NULL,
    tags        TEXT NOT NULL,         -- JSON {tag: [allowed values]}; every listed tag must match
    status      TEXT NOT NULL,         -- candidate | waiting | live | rejected | retired
    cites       TEXT NOT NULL,         -- JSON alert ids (dev) it rests on
    against     TEXT NOT NULL,         -- JSON alert ids (dev) that go against it
    gate        TEXT,                  -- JSON: screen, confirm and re-check results
    margin      REAL,                  -- test gain over the noise floor when it was promoted
    fails       INTEGER NOT NULL DEFAULT 0,   -- re-checks failed in a row
    profile     TEXT NOT NULL,         -- owner profile version it was written and tested under
    prompt      TEXT NOT NULL,         -- agent prompt version it was tested under
    note        TEXT                   -- why it was rejected, retired or is waiting
);
CREATE TABLE IF NOT EXISTS lesson_sets (   -- every change to the live set gets a new version
    version     TEXT PRIMARY KEY,      -- L1, L2, ...
    created_at  TEXT NOT NULL,
    lesson_ids  TEXT NOT NULL,         -- JSON ids live in this version
    why         TEXT
);
"""

# ------------------------------------------------------------------------------------------------ tags

TAG_KEYS = {
    "move": "the alert's move: up | down",
    "catalyst": "the news triage's catalyst type (e.g. earnings, guidance, analyst, macro_or_sector, no_clear_news)",
    "sector": "the holding's sector benchmark ETF (e.g. XLK, SMH, XLF)",
    "trend": "the price versus its 50-day average: above_50d | below_50d",
    "market": "the S&P 500 versus its 200-day average the day before: uptrend | downtrend",
    "momentum": "the momentum rule's call: SELL | HOLD",
}


def market_trend(closes: pd.DataFrame, date: str, symbol: str = "SPY") -> str:
    """uptrend if the benchmark's last close before `date` was above its 200-day average, else downtrend."""
    if symbol not in closes:
        return "unknown"
    px = closes[symbol].dropna()
    px = px[px.index < pd.Timestamp(date)]
    if len(px) < 200:
        return "unknown"
    return "uptrend" if px.iloc[-1] > px.tail(200).mean() else "downtrend"


def tags_for(ctx: dict, closes: pd.DataFrame) -> dict[str, str]:
    """Code-made tags for one alert, from decide.build_context and the closes known before it."""
    ma = ctx.get("ma50")
    trend = "unknown" if ma is None or (isinstance(ma, float) and math.isnan(ma)) else (
        "above_50d" if ctx["price"] >= ma else "below_50d")
    return {"move": "up" if ctx["raw_pct"] > 0 else "down",
            "catalyst": ctx.get("catalyst") or "unknown",
            "sector": ctx.get("sector_etf") or "unknown",
            "trend": trend,
            "market": market_trend(closes, ctx["date"]),
            "momentum": momentum_call(ctx)["decision"] if trend != "unknown" else "HOLD"}


def clean_tags(tags: dict) -> dict[str, list[str]]:
    """A lesson's tags with unknown keys dropped and every value a list of strings."""
    out = {}
    for k, v in (tags or {}).items():
        if k in TAG_KEYS:
            vals = [str(x) for x in (v if isinstance(v, (list, tuple)) else [v]) if str(x)]
            if vals:
                out[k] = sorted(set(vals))
    return out


def matches(lesson_tags: dict, case_tags: dict) -> bool:
    """True if the case's value for every tag the lesson names is one the lesson allows."""
    return all(case_tags.get(k) in set(v) for k, v in clean_tags(lesson_tags).items())


# ------------------------------------------------------------------------------------------------ versions

def profile_version(p: dict | None = None) -> str:
    """A short hash of the owner profile (config owners): lessons tested under another profile don't apply."""
    p = p if p is not None else owners.profile()
    return "p" + hashlib.sha1(json.dumps(p, sort_keys=True, default=str).encode()).hexdigest()[:8]


# ------------------------------------------------------------------------------------------------ store

def ensure(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    for k in ("tags", "cites", "against", "gate"):
        d[k] = json.loads(d[k]) if d.get(k) else ({} if k in ("tags", "gate") else [])
    return d


def add(conn, *, round_: str, text: str, tags: dict, cites: list[int], against: list[int], prompt: str,
        status: str = "candidate", profile: str | None = None) -> int:
    ensure(conn)
    now = db.now_iso()
    cur = conn.execute(
        "INSERT INTO lesson_rules(created_at, updated_at, round, text, tags, status, cites, against, profile, prompt)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)",
        (now, now, round_, text.strip(), json.dumps(clean_tags(tags)), status, json.dumps(sorted(set(cites))),
         json.dumps(sorted(set(against))), profile or profile_version(), prompt))
    return int(cur.lastrowid)


def get(conn, lesson_id: int) -> dict | None:
    ensure(conn)
    r = conn.execute("SELECT * FROM lesson_rules WHERE id = ?", (lesson_id,)).fetchone()
    return _row(r) if r else None


def all_lessons(conn, status: str | tuple[str, ...] | None = None) -> list[dict]:
    ensure(conn)
    if status is None:
        rows = conn.execute("SELECT * FROM lesson_rules ORDER BY id").fetchall()
    else:
        st = (status,) if isinstance(status, str) else tuple(status)
        rows = conn.execute(f"SELECT * FROM lesson_rules WHERE status IN ({','.join('?' * len(st))}) ORDER BY id",
                            st).fetchall()
    return [_row(r) for r in rows]


def update(conn, lesson_id: int, **fields) -> None:
    """Change a lesson's status, gate results, margin, fails, tags or note. Bumps the set version if the live set
    changes."""
    ensure(conn)
    before = live_ids(conn)
    if "status" in fields:
        old = conn.execute("SELECT status FROM lesson_rules WHERE id = ?", (lesson_id,)).fetchone()
        if old is None:
            raise KeyError(f"no lesson {lesson_id}")
        fields["status"] = states.check(states.LessonStatus, old[0], fields["status"]).value
    for k in ("tags", "gate"):
        if k in fields:
            fields[k] = json.dumps(clean_tags(fields[k]) if k == "tags" else fields[k], default=str)
    fields["updated_at"] = db.now_iso()
    conn.execute(f"UPDATE lesson_rules SET {', '.join(k + ' = ?' for k in fields)} WHERE id = ?",
                 [*fields.values(), lesson_id])
    after = live_ids(conn)
    if after != before:
        _new_version(conn, after, f"lesson {lesson_id} -> {fields.get('status', '?')}")


def live_ids(conn) -> list[int]:
    ensure(conn)
    return [r[0] for r in conn.execute("SELECT id FROM lesson_rules WHERE status = 'live' ORDER BY id")]


def _new_version(conn, ids: list[int], why: str) -> str:
    n = conn.execute("SELECT COUNT(*) FROM lesson_sets").fetchone()[0]
    v = f"L{n + 1}"
    conn.execute("INSERT INTO lesson_sets(version, created_at, lesson_ids, why) VALUES (?,?,?,?)",
                 (v, db.now_iso(), json.dumps(ids), why))
    return v


def current_version(conn) -> str:
    """L0 before any lesson ever went live, else the newest version (which may hold no lessons)."""
    ensure(conn)
    r = conn.execute("SELECT version FROM lesson_sets ORDER BY rowid DESC LIMIT 1").fetchone()
    return r[0] if r else "L0"


def blocked_texts(conn) -> list[str]:
    """Lessons already rejected or retired: Opus is told not to propose these ideas again."""
    return [x["text"] for x in all_lessons(conn, ("rejected", "retired"))]


# ------------------------------------------------------------------------------------------------ live use

def on(settings) -> bool:
    """config learning.lessons: show live lessons to the agent. Off until the gate has promoted any."""
    return bool((settings.raw.get("learning") or {}).get("lessons", False))


def pick(live: list[dict], case_tags: dict, profile: str | None = None, limit: int = MAX_SHOWN) -> list[dict]:
    """The live lessons for one alert: tags match, same owner profile, largest margin first, at most `limit`."""
    profile = profile or profile_version()
    ok = [x for x in live if x["profile"] == profile and matches(x["tags"], case_tags)]
    return sorted(ok, key=lambda x: (-(x.get("margin") or 0), x["id"]))[:limit]


def brief_block(shown: list[dict]) -> str | None:
    """The lines added to the alert brief, or None if no lesson applies."""
    if not shown:
        return None
    lines = ["Lessons that passed testing on past alerts like this one (each beat the brief without it and the "
             "momentum rule on alerts it was not written from; weigh them, they are not orders):"]
    lines += [f"- {x['text']}" for x in shown]
    return "\n".join(lines)


def for_alert(settings, ctx: dict, closes: pd.DataFrame) -> tuple[str | None, str, list[int]]:
    """(brief block or None, lesson-set version, ids shown) for a live or backfill alert. Never raises."""
    try:
        with db.connect() as conn:
            version = current_version(conn)
            if not on(settings):
                return None, "off", []
            shown = pick(all_lessons(conn, "live"), tags_for(ctx, closes))
        return brief_block(shown), version, [x["id"] for x in shown]
    except Exception:  # noqa: BLE001  (a lesson problem never stops a review)
        return None, "error", []
