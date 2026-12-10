"""SQLite store: price history, alert log, and run log."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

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
    sent       INTEGER NOT NULL,      -- 0 if suppressed by triage
    triage     TEXT,                  -- JSON from the triage agent
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS alerts_date ON alerts(date);
CREATE TABLE IF NOT EXISTS runs (
    id         INTEGER PRIMARY KEY,
    kind       TEXT NOT NULL,         -- check | recap | failure_email
    slot       TEXT NOT NULL,         -- e.g. 2026-09-30T10:30 or 2026-09
    status     TEXT NOT NULL,         -- ok | market_closed | error
    detail     TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_kind_slot ON runs(kind, slot);
CREATE TABLE IF NOT EXISTS outbox (       -- emails that could not be sent; retried on every tick
    id         INTEGER PRIMARY KEY,
    kind       TEXT NOT NULL,         -- e.g. alert-CRM, recap-2026-11
    subject    TEXT NOT NULL,
    html       TEXT NOT NULL,
    status     TEXT NOT NULL,         -- pending | sent | gave_up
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
    decision   TEXT,                  -- SELL | HOLD (NULL if the call failed)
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
"""


def _migrate(conn) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(decisions)")}
    if "p_lag_market" not in cols:
        conn.execute("ALTER TABLE decisions ADD COLUMN p_lag_market REAL")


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
    conn.execute(
        "INSERT INTO runs(kind, slot, status, detail, created_at) VALUES (?, ?, ?, ?, ?)",
        (kind, slot, status, detail, now_iso()),
    )


def run_done(conn, kind: str, slot: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM runs WHERE kind = ? AND slot = ? AND status IN ('ok', 'market_closed')", (kind, slot)
    ).fetchone()
    return row is not None


def any_run(conn, kind: str, slot: str) -> bool:
    return conn.execute("SELECT 1 FROM runs WHERE kind = ? AND slot = ?", (kind, slot)).fetchone() is not None


def last_alert(conn, date: str, ticker: str):
    return conn.execute(
        "SELECT * FROM alerts WHERE date = ? AND ticker = ? ORDER BY id DESC LIMIT 1", (date, ticker)
    ).fetchone()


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


def save_decision(conn, d: dict) -> None:
    """Insert or replace the decision for (alert_id, model)."""
    cols = ["alert_id", "model", "model_id", "decision", "p_sell", "p_lag_market", "reasoning", "mode", "prompt", "raw",
            "error", "seconds", "created_at"]
    d = d | {"created_at": now_iso()}
    conn.execute(f"INSERT OR REPLACE INTO decisions({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                 [d.get(c) for c in cols])


def decisions_for(conn, alert_id: int) -> dict[str, sqlite3.Row]:
    return {r["model"]: r for r in conn.execute("SELECT * FROM decisions WHERE alert_id = ?", (alert_id,))}


def all_decisions(conn) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT d.*, a.date AS alert_date, a.ticker, a.raw_pct, a.created_at AS alert_created_at"
        " FROM decisions d JOIN alerts a ON a.id = d.alert_id ORDER BY a.date, a.id, d.model").fetchall()
