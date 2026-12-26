"""SQLite store: price history, alert log, and run log."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from . import states
from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    symbol TEXT NOT NULL,
    date   TEXT NOT NULL,
    close  REAL NOT NULL,
    PRIMARY KEY (symbol, date)
);
CREATE TABLE IF NOT EXISTS alerts (
    id         INTEGER PRIMARY KEY,
    date       TEXT NOT NULL,
    ticker     TEXT NOT NULL,
    raw_pct    REAL NOT NULL,
    abnormal_pct REAL NOT NULL,
    z          REAL NOT NULL,
    sent       INTEGER NOT NULL,      -- 0 if held back by triage (a rise under 8% called sector news)
    triage     TEXT,                  -- JSON from the triage agent
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS alerts_date ON alerts(date);
CREATE TABLE IF NOT EXISTS runs (
    id         INTEGER PRIMARY KEY,
    kind       TEXT NOT NULL,         -- check | recap | failure_email
    slot       TEXT NOT NULL,         -- e.g. 2026-09-30T10:30 or 2026-09
    status     TEXT NOT NULL,         -- states.RunStatus: ok | market_closed | partial | error
    detail     TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_kind_slot ON runs(kind, slot);
CREATE TABLE IF NOT EXISTS outbox (       -- emails that could not be sent; retried on every tick
    id         INTEGER PRIMARY KEY,
    kind       TEXT NOT NULL,         -- e.g. alert-CRM, recap-2026-11
    subject    TEXT NOT NULL,
    html       TEXT NOT NULL,
    status     TEXT NOT NULL,         -- states.EmailStatus: pending | sent | gave_up
    attempts   INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TEXT NOT NULL,
    sent_at    TEXT
);
CREATE TABLE IF NOT EXISTS ohlc (         -- daily bars for backtesting (actual traded prices, not adjusted)
    symbol    TEXT NOT NULL,
    date      TEXT NOT NULL,
    open      REAL,
    high      REAL,
    low       REAL,
    close     REAL,
    adj_close REAL,
    volume    REAL,
    PRIMARY KEY (symbol, date)
);
CREATE TABLE IF NOT EXISTS decisions (    -- SELL/HOLD calls from outside models on each big-move alert
    id         INTEGER PRIMARY KEY,
    alert_id   INTEGER NOT NULL REFERENCES alerts(id),
    model      TEXT NOT NULL,         -- our label, e.g. opus | gemini_neon | jev
    model_id   TEXT,                  -- provider's model id actually used
    decision   TEXT,                  -- SELL | TRIM | HOLD (NULL if the call failed; TRIM: agent only)
    p_sell     REAL,                  -- model's probability that the stock is lower at the horizon, 0..1
    p_lag_market REAL,                -- probability it does worse than the S&P 500 (prompt v2+)
    reasoning  TEXT,
    mode       TEXT NOT NULL,         -- live (asked when the alert fired) | backfill (asked later)
    prompt     TEXT,
    raw        TEXT,                  -- provider response (JSON) for audit
    error      TEXT,
    seconds    REAL,
    created_at TEXT NOT NULL,
    UNIQUE (alert_id, model)
);
CREATE TABLE IF NOT EXISTS api_usage (    -- RETIRED 2026-12: costs live in data/llm_log (llmlog.py); kept for llmlog.backfill_api_usage
    id           INTEGER PRIMARY KEY,
    created_at   TEXT NOT NULL,
    model_id     TEXT NOT NULL,
    purpose      TEXT NOT NULL,       -- decision | agent | lesson
    ref          TEXT UNIQUE,         -- e.g. decision:12, agent:3:turn2 (stops double counting)
    alert_id     INTEGER,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,   -- includes thinking
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens  INTEGER NOT NULL DEFAULT 0,
    cost_usd     REAL NOT NULL,
    seconds      REAL
);
CREATE INDEX IF NOT EXISTS api_usage_created ON api_usage(created_at);
CREATE TABLE IF NOT EXISTS escalations (  -- tier 2 -> tier 3 decisions, escalated or not
    id         INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    kind       TEXT NOT NULL,         -- alert | weekly
    alert_id   INTEGER,
    reasons    TEXT NOT NULL,         -- JSON list of plain-English reasons (empty = not escalated)
    status     TEXT NOT NULL,         -- states.EscalationStatus: not_escalated | skipped | ran | failed
    detail     TEXT,
    plan_id    INTEGER
);
CREATE TABLE IF NOT EXISTS plans (        -- Opus's proposals. Nothing is ever traded; the owners approve or reject.
    id         INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    kind       TEXT NOT NULL,         -- alert | weekly
    alert_id   INTEGER,
    ticker     TEXT,
    decision   TEXT,                  -- SELL | TRIM | HOLD
    p_sell     REAL,
    plan       TEXT NOT NULL,         -- JSON from the agent
    tool_log   TEXT,                  -- JSON list of the lookups it made
    status     TEXT NOT NULL DEFAULT 'pending',   -- states.PlanStatus: pending | approved | rejected
    decided_at TEXT,
    note       TEXT
);
CREATE TABLE IF NOT EXISTS call_scores (  -- learning loop: each call checked at 5 and 20 trading days
    decision_id INTEGER NOT NULL REFERENCES decisions(id),
    horizon     INTEGER NOT NULL,
    scored_at   TEXT NOT NULL,
    stock_pct   REAL NOT NULL,        -- from the alert price to the close `horizon` trading days later
    spy_pct     REAL,
    correct     INTEGER NOT NULL,     -- SELL and stock lower, or HOLD and not lower
    PRIMARY KEY (decision_id, horizon)
);
CREATE TABLE IF NOT EXISTS trades (       -- real trades you made (by hand) and paper trades for every plan (automatic)
    id         INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    date       TEXT NOT NULL,         -- trade date, YYYY-MM-DD
    account    TEXT NOT NULL,         -- account id from portfolio.yaml
    ticker     TEXT NOT NULL,
    action     TEXT NOT NULL,         -- sell | buy
    shares     REAL NOT NULL,
    price      REAL NOT NULL,         -- fill price per share
    plan_id    INTEGER REFERENCES plans(id),
    note       TEXT,
    kind       TEXT NOT NULL DEFAULT 'real'   -- real (your fill) | paper (a plan as if followed when proposed)
);
CREATE TABLE IF NOT EXISTS trade_marks (  -- each trade's close 5, 20 and 60 trading days later, frozen once passed
    trade_id INTEGER NOT NULL REFERENCES trades(id),
    horizon  INTEGER NOT NULL,
    date     TEXT NOT NULL,
    close    REAL NOT NULL,
    PRIMARY KEY (trade_id, horizon)
);
CREATE TABLE IF NOT EXISTS snapshots (    -- each account at each close (snapshots.py)
    date        TEXT NOT NULL,        -- trading day, YYYY-MM-DD
    account     TEXT NOT NULL,
    taken_at    TEXT NOT NULL,        -- when portfolio.yaml was read for it (or for its last correction)
    cash        REAL NOT NULL,
    stock_value REAL NOT NULL,
    total_value REAL NOT NULL,
    spy_close   REAL NOT NULL,
    PRIMARY KEY (date, account)
);
CREATE TABLE IF NOT EXISTS snapshot_positions (
    date    TEXT NOT NULL,
    account TEXT NOT NULL,
    ticker  TEXT NOT NULL,
    qty     REAL NOT NULL,
    close   REAL NOT NULL,            -- actual close, not adjusted for dividends
    value   REAL NOT NULL,
    PRIMARY KEY (date, account, ticker)
);
CREATE TABLE IF NOT EXISTS cash_flows (   -- money that moved without a trade, so new money doesn't look like profit
    id         INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    date       TEXT NOT NULL,
    account    TEXT NOT NULL,
    kind       TEXT NOT NULL,         -- deposit | withdrawal | income (dividends and interest)
    amount     REAL NOT NULL,         -- dollars, negative for a withdrawal
    note       TEXT
);
CREATE TABLE IF NOT EXISTS lessons (      -- short notes Opus writes about its own past calls, read next time
    id          INTEGER PRIMARY KEY,
    created_at  TEXT NOT NULL,
    decision_id INTEGER UNIQUE,
    ticker      TEXT,
    text        TEXT NOT NULL
);
"""


def _migrate(conn) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(decisions)")}
    if "p_lag_market" not in cols:
        conn.execute("ALTER TABLE decisions ADD COLUMN p_lag_market REAL")
    if "sell_fraction" not in cols:   # share of the position a SELL/TRIM plan sells (agent), for the backtest
        conn.execute("ALTER TABLE decisions ADD COLUMN sell_fraction REAL")
    if "lesson_set" not in cols:      # gated lessons (lessons.py), 2026-12-20: the set version and the ids shown
        conn.execute("ALTER TABLE decisions ADD COLUMN lesson_set TEXT")
        conn.execute("ALTER TABLE decisions ADD COLUMN lessons_shown TEXT")
    if "kind" not in {r[1] for r in conn.execute("PRAGMA table_info(trades)")}:   # paper trades, 2026-12-18
        conn.execute("ALTER TABLE trades ADD COLUMN kind TEXT NOT NULL DEFAULT 'real'")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    _migrate(conn)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def save_prices(conn, rows: list[tuple[str, str, float]]) -> None:
    conn.executemany("INSERT OR REPLACE INTO prices(symbol, date, close) VALUES (?, ?, ?)", rows)


def record_run(conn, kind: str, slot: str, status: str, detail: str = "") -> None:
    status = states.RunStatus(status).value
    conn.execute(
        "INSERT INTO runs(kind, slot, status, detail, created_at) VALUES (?, ?, ?, ?, ?)",
        (kind, slot, status, detail, now_iso()),
    )


def run_done(conn, kind: str, slot: str) -> bool:
    """True once any attempt at this slot finished (states.RUN_DONE: ok or market_closed)."""
    done = [s.value for s in states.RUN_DONE]
    row = conn.execute(
        f"SELECT 1 FROM runs WHERE kind = ? AND slot = ? AND status IN ({', '.join('?' * len(done))})",
        (kind, slot, *done)).fetchone()
    return row is not None


def alerts_on(conn, date: str, ticker: str) -> list[sqlite3.Row]:
    """The day's alerts on one stock, oldest first, held-back ones too."""
    return conn.execute("SELECT * FROM alerts WHERE date = ? AND ticker = ? ORDER BY id", (date, ticker)).fetchall()


def save_alert(conn, date: str, ticker: str, raw_pct: float, abnormal_pct: float, z: float,
               sent: bool, triage: dict | None) -> int:
    cur = conn.execute(
        "INSERT INTO alerts(date, ticker, raw_pct, abnormal_pct, z, sent, triage, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (date, ticker, raw_pct, abnormal_pct, z, int(sent), json.dumps(triage) if triage else None, now_iso()),
    )
    return cur.lastrowid


def alerts_between(conn, start: str, end: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM alerts WHERE date >= ? AND date <= ? ORDER BY date, ticker", (start, end)
    ).fetchall()


def queue_email(conn, kind: str, subject: str, html: str, error: str) -> int:
    cur = conn.execute(
        "INSERT INTO outbox(kind, subject, html, status, attempts, last_error, created_at)"
        " VALUES (?, ?, ?, 'pending', 1, ?, ?)",
        (kind, subject, html, error, now_iso()),
    )
    return cur.lastrowid


def pending_emails(conn) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM outbox WHERE status = 'pending' ORDER BY id").fetchall()


def update_email(conn, email_id: int, status: str, error: str | None = None) -> None:
    old = conn.execute("SELECT status FROM outbox WHERE id = ?", (email_id,)).fetchone()
    status = states.check(states.EmailStatus, old["status"] if old else None, status).value
    conn.execute(
        "UPDATE outbox SET status = ?, attempts = attempts + 1, last_error = COALESCE(?, last_error),"
        " sent_at = CASE WHEN ? = 'sent' THEN ? ELSE sent_at END WHERE id = ?",
        (status, error, status, now_iso(), email_id),
    )


def save_ohlc(conn, rows: list[tuple]) -> None:
    conn.executemany(
        "INSERT OR REPLACE INTO ohlc(symbol, date, open, high, low, close, adj_close, volume)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)


def ohlc_rows(conn, symbols: list[str] | None = None, start: str | None = None) -> list[sqlite3.Row]:
    sql, args = "SELECT * FROM ohlc WHERE 1=1", []
    if symbols:
        sql += f" AND symbol IN ({','.join('?' * len(symbols))})"
        args += symbols
    if start:
        sql += " AND date >= ?"
        args.append(start)
    return conn.execute(sql + " ORDER BY symbol, date", args).fetchall()


def get_alert(conn, alert_id: int):
    return conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()


def all_alerts(conn) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM alerts ORDER BY date, id").fetchall()


def save_decision(conn, d: dict) -> bool:
    """Save the decision for (alert_id, model). Returns False if it was kept out to protect an existing one.

    - A failed call (decision None) never replaces a real answer.
    - A backfill never replaces a live answer: the live call is the honest record of what the model said
      at the time, so a redo can't quietly swap it for one made with hindsight.
    - Otherwise the row is updated in place (same id), and its old scores and lesson are dropped because
      they were about the previous answer.
    """
    cols = ["alert_id", "model", "model_id", "decision", "p_sell", "p_lag_market", "reasoning", "mode", "prompt", "raw",
            "error", "seconds", "created_at", "sell_fraction", "lesson_set", "lessons_shown"]
    d = d | {"created_at": now_iso()}
    old = conn.execute("SELECT id, mode, decision FROM decisions WHERE alert_id = ? AND model = ?",
                       (d["alert_id"], d["model"])).fetchone()
    if old is not None and old["decision"] is not None and (
            d.get("decision") is None or (old["mode"] == "live" and d.get("mode") != "live")):
        return False
    if old is None:
        conn.execute(f"INSERT INTO decisions({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                     [d.get(c) for c in cols])
        return True
    sets = [c for c in cols if c not in ("alert_id", "model")]
    conn.execute(f"UPDATE decisions SET {', '.join(c + ' = ?' for c in sets)} WHERE id = ?",
                 [d.get(c) for c in sets] + [old["id"]])
    conn.execute("DELETE FROM call_scores WHERE decision_id = ?", (old["id"],))
    conn.execute("DELETE FROM lessons WHERE decision_id = ?", (old["id"],))
    return True


def decisions_for(conn, alert_id: int) -> dict[str, sqlite3.Row]:
    return {r["model"]: r for r in conn.execute("SELECT * FROM decisions WHERE alert_id = ?", (alert_id,))}


def all_decisions(conn) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT d.*, a.date AS alert_date, a.ticker, a.raw_pct, a.created_at AS alert_created_at"
        " FROM decisions d JOIN alerts a ON a.id = d.alert_id ORDER BY a.date, a.id, d.model").fetchall()


# ---- tiers 2 and 3: escalations, plans, learning loop ----

def save_escalation(conn, kind: str, alert_id, reasons: list[str], status: str, detail: str = "",
                    plan_id=None) -> int:
    status = states.EscalationStatus(status).value
    cur = conn.execute(
        "INSERT INTO escalations(created_at, kind, alert_id, reasons, status, detail, plan_id) VALUES (?,?,?,?,?,?,?)",
        (now_iso(), kind, alert_id, json.dumps(reasons), status, detail, plan_id))
    return cur.lastrowid


def save_plan(conn, kind: str, alert_id, ticker, decision, p_sell, plan: dict, tool_log: list) -> int:
    cur = conn.execute(
        "INSERT INTO plans(created_at, kind, alert_id, ticker, decision, p_sell, plan, tool_log) VALUES (?,?,?,?,?,?,?,?)",
        (now_iso(), kind, alert_id, ticker, decision, p_sell, json.dumps(plan), json.dumps(tool_log)))
    return cur.lastrowid


def get_plan(conn, plan_id: int):
    return conn.execute("SELECT * FROM plans WHERE id = ?", (plan_id,)).fetchone()


def list_plans(conn, status: str | None = None) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM plans WHERE ? IS NULL OR status = ? ORDER BY id", (status, status)).fetchall()


def set_plan_status(conn, plan_id: int, status: str, note: str = "") -> None:
    old = conn.execute("SELECT status FROM plans WHERE id = ?", (plan_id,)).fetchone()
    if old is None:
        raise ValueError(f"no plan {plan_id}")
    status = states.check(states.PlanStatus, old["status"], status).value
    conn.execute("UPDATE plans SET status = ?, decided_at = ?, note = ? WHERE id = ?",
                 (status, now_iso(), note, plan_id))


def save_score(conn, decision_id: int, horizon: int, stock_pct: float, spy_pct, correct: bool) -> None:
    conn.execute("INSERT OR REPLACE INTO call_scores(decision_id, horizon, scored_at, stock_pct, spy_pct, correct)"
                 " VALUES (?,?,?,?,?,?)", (decision_id, horizon, now_iso(), stock_pct, spy_pct, int(correct)))


def scores_for(conn, decision_id: int) -> dict[int, sqlite3.Row]:
    return {r["horizon"]: r for r in conn.execute("SELECT * FROM call_scores WHERE decision_id = ?", (decision_id,))}


def save_lesson(conn, decision_id: int, ticker: str, text: str) -> None:
    conn.execute("INSERT OR REPLACE INTO lessons(created_at, decision_id, ticker, text) VALUES (?,?,?,?)",
                 (now_iso(), decision_id, ticker, text))


def recent_lessons(conn, ticker: str | None = None, limit: int = 8) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM lessons WHERE ? IS NULL OR ticker = ? ORDER BY id DESC LIMIT ?",
                        (ticker, ticker, limit)).fetchall()
