"""A nightly record of what each account held: shares, cash, closing prices and total value.

portfolio.yaml only knows the current position, so without this the past is rebuilt from today's shares. The job
runs after the close and catches up on trading days it missed (the Mac sleeps). Everything stays in data/retire.db.

A snapshot for day D is portfolio.yaml with every real trade and cash flow dated after D undone. So a run on
Wednesday for Tuesday still gets Tuesday's shares, as long as Wednesday's fill is in the trades table.

A fill dated D but recorded after D's snapshot was taken is added to it on the next run (`_fix_late`).

`check` compares each snapshot with the one before plus the trades and cash flows between them. Anything left over
is an edit to portfolio.yaml that nobody recorded: an unlogged fill, a deposit or a dividend. It is computed when
asked, so recording the missing entry clears it.

Closes are the actual closing prices, not adjusted for dividends.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta

import pandas as pd

from . import db, market
from .config import Settings

log = logging.getLogger(__name__)

BENCHMARK = "SPY"
CATCH_UP_DAYS = 30            # calendar days a missed snapshot can still be taken
FLOW_KINDS = ("deposit", "withdrawal", "income")   # income: dividends and interest, which count as profit
QTY_TOL, CASH_TOL = 0.001, 1.0                     # cash: broker fees and rounding stay under a dollar

Book = dict[str, dict]        # {account: {"cash": dollars, "qty": {ticker: shares}}}


def cfg(settings: Settings) -> dict:
    return {"enabled": False, "time": "16:45", "start": None} | (settings.raw.get("snapshots") or {})


def due(settings: Settings, now: datetime) -> list[str]:
    """Trading days whose close has passed, from `start` or CATCH_UP_DAYS ago. The run log removes finished ones."""
    c = cfg(settings)
    if not c["enabled"]:
        return []
    last = now.date() if now.time() >= time.fromisoformat(c["time"]) else now.date() - timedelta(days=1)
    first = now.date() - timedelta(days=CATCH_UP_DAYS)
    if c["start"]:
        first = max(first, date.fromisoformat(str(c["start"])))
    days = (first + timedelta(days=i) for i in range((last - first).days + 1))
    return [d.isoformat() for d in days if market.nyse_open(d)]


def add_flow(conn, *, date: str, account: str, kind: str, amount: float, note: str = "") -> int:
    """Record money that moved without a trade. `amount` is positive; a withdrawal is stored as negative."""
    if kind not in FLOW_KINDS:
        raise ValueError(f"kind must be one of {', '.join(FLOW_KINDS)}")
    if amount <= 0:
        raise ValueError("amount must be positive")
    pd.Timestamp(date)        # raises ValueError on a bad date
    cur = conn.execute("INSERT INTO cash_flows(created_at, date, account, kind, amount, note) VALUES (?,?,?,?,?,?)",
                       (db.now_iso(), date, account, kind, -amount if kind == "withdrawal" else amount, note))
    return cur.lastrowid


# ------------------------------------------------------------------------------------------------ the book

def current_book(settings: Settings) -> Book:
    book = {a: {"cash": c, "qty": {}} for a, c in settings.cash.items()}
    for p in settings.positions:
        book[p.account]["qty"][p.ticker] = p.qty
    return book


def _stored_book(conn, day: str) -> Book:
    book = {r["account"]: {"cash": r["cash"], "qty": {}}
            for r in conn.execute("SELECT * FROM snapshots WHERE date = ?", (day,))}
    for r in conn.execute("SELECT * FROM snapshot_positions WHERE date = ?", (day,)):
        book[r["account"]]["qty"][r["ticker"]] = r["qty"]
    return book


def _events(conn, after: str = "", until: str = "9999") -> tuple[list, list]:
    """Real trades and cash flows dated after `after`, up to and including `until`."""
    trades = conn.execute("SELECT * FROM trades WHERE kind = 'real' AND date > ? AND date <= ?", (after, until))
    flows = conn.execute("SELECT * FROM cash_flows WHERE date > ? AND date <= ?", (after, until))
    return trades.fetchall(), flows.fetchall()


def _apply(book: Book, trades, flows, sign: int = 1) -> Book:
    """Apply trades and flows to the book in place (sign -1 undoes them). Unknown accounts are ignored."""
    for t in trades:
        if t["account"] in book:
            a, d = book[t["account"]], sign * (t["shares"] if t["action"] == "buy" else -t["shares"])
            a["qty"][t["ticker"]] = a["qty"].get(t["ticker"], 0.0) + d
            a["cash"] -= d * t["price"]
    for f in flows:
        if f["account"] in book:
            book[f["account"]]["cash"] += sign * f["amount"]
    return book


def book_on(conn, settings: Settings, day: str) -> Book:
    """What was held at the close of `day`: today's holdings with everything dated later undone."""
    return _apply(current_book(settings), *_events(conn, after=day), sign=-1)


# ------------------------------------------------------------------------------------------------ prices

def _closes(symbols: set[str], first: str) -> pd.DataFrame:
    start = (pd.Timestamp(first) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    return pd.DataFrame({s: df["close"] for s, df in market.fetch_ohlc(sorted(symbols), start).items()}).sort_index()


def _prices_on(closes: pd.DataFrame, symbols: set[str], day: str, today: str) -> dict[str, float] | None:
    """Each symbol's close on `day`. None if the market turned out to be closed. A past day with no bar for one stock
    (a trading halt) uses its last close; the same gap today is an error, so the run is retried."""
    at = pd.Timestamp(day)
    spy = closes[BENCHMARK].dropna() if BENCHMARK in closes else pd.Series(dtype=float)
    if at not in spy.index:
        if (spy.index > at).any():
            return None
        raise RuntimeError(f"no {BENCHMARK} close for {day} yet")
    out, missing = {}, []
    for s in symbols:
        px = closes[s].dropna().loc[:at] if s in closes else pd.Series(dtype=float)
        if px.empty or (px.index[-1] != at and day >= today):
            missing.append(s)
            continue
        if px.index[-1] != at:
            log.warning("snapshot %s: no %s close that day; using %s", day, s, px.index[-1].date())
        out[s] = float(px.iloc[-1])
    if missing:
        raise RuntimeError(f"no close for {', '.join(sorted(missing))} on {day}")
    return out


# ------------------------------------------------------------------------------------------------ writing

def _save(conn, day: str, book: Book, px: dict[str, float], taken_at: str) -> None:
    conn.execute("DELETE FROM snapshots WHERE date = ?", (day,))
    conn.execute("DELETE FROM snapshot_positions WHERE date = ?", (day,))
    for acct, a in book.items():
        held = {t: q for t, q in a["qty"].items() if abs(q) > QTY_TOL}
        stocks = sum(q * px[t] for t, q in held.items())
        conn.execute("INSERT INTO snapshots(date, account, taken_at, cash, stock_value, total_value, spy_close)"
                     " VALUES (?,?,?,?,?,?,?)",
                     (day, acct, taken_at, a["cash"], stocks, stocks + a["cash"], px[BENCHMARK]))
        conn.executemany("INSERT INTO snapshot_positions(date, account, ticker, qty, close, value) VALUES (?,?,?,?,?,?)",
                         [(day, acct, t, q, px[t], q * px[t]) for t, q in held.items()])


def _fix_late(conn, settings: Settings, today: str, taken_at: str) -> list[str]:
    """Add fills and cash flows recorded after a snapshot was taken but dated on or before its day.

    portfolio.yaml may already have had the change when the snapshot was taken (it is edited just before the trade is
    logged). `book_on` tells: if it agrees with the stored number, there is nothing to add. Returns the days changed."""
    fixed = []
    for r in conn.execute("SELECT date, MIN(taken_at) AS taken FROM snapshots GROUP BY date ORDER BY date").fetchall():
        day = r["date"]
        trades, flows = ([e for e in evs if e["created_at"] >= r["taken"]] for evs in _events(conn, until=day))
        if not trades and not flows:
            continue
        old, want = _stored_book(conn, day), book_on(conn, settings, day)

        def qty(book, t):
            return book.get(t["account"], {"qty": {}})["qty"].get(t["ticker"], 0.0)

        trades = [t for t in trades if t["account"] in old and abs(qty(want, t) - qty(old, t)) > QTY_TOL]
        new = _apply(_stored_book(conn, day), trades, [])
        flows = [f for f in flows if f["account"] in old and f["account"] in want
                 and abs(want[f["account"]]["cash"] - new[f["account"]]["cash"]) > CASH_TOL]
        if not trades and not flows:
            continue
        _apply(new, [], flows)
        px = {p["ticker"]: p["close"] for p in
              conn.execute("SELECT ticker, close FROM snapshot_positions WHERE date = ?", (day,))}
        px[BENCHMARK] = conn.execute("SELECT spy_close FROM snapshots WHERE date = ?", (day,)).fetchone()[0]
        need = {t for a in new.values() for t in a["qty"]} - set(px)
        if need:              # bought that day and reported later: its close isn't stored yet
            px |= _prices_on(_closes(need | {BENCHMARK}, day), need, day, today) or {}
        _save(conn, day, new, px, taken_at)
        fixed.append(day)
    return fixed


def run(settings: Settings, now: datetime, taken_at: str | None = None) -> dict:
    """Take every snapshot that is due and missing, and correct earlier ones for fills reported late.
    `taken_at` is when portfolio.yaml was read: a fill recorded after that is picked up by the next run."""
    taken_at = taken_at or db.now_iso()
    today = now.date().isoformat()
    out = {"status": "ok", "taken": [], "closed": [], "corrected": [], "errors": []}
    with db.connect() as conn:
        have = {r[0] for r in conn.execute("SELECT DISTINCT date FROM snapshots")}
        books = {d: book_on(conn, settings, d) for d in due(settings, now) if d not in have}
    held = {d: {t for a in b.values() for t, q in a["qty"].items() if abs(q) > QTY_TOL} for d, b in books.items()}
    if books:
        closes = _closes(set().union({BENCHMARK}, *held.values()), min(books))
        for day, book in books.items():
            try:
                px = _prices_on(closes, held[day] | {BENCHMARK}, day, today)
            except RuntimeError as exc:
                out["errors"].append(f"holdings snapshot: {exc}")
                continue
            if px is None:
                out["closed"].append(day)
                continue
            with db.connect() as conn:
                _save(conn, day, book, px, taken_at)
            out["taken"].append(day)
    with db.connect() as conn:
        out["corrected"] = _fix_late(conn, settings, today, taken_at)
        out["unexplained"] = check(conn)
    if out["errors"]:
        out["status"] = "partial"
    return out


# ------------------------------------------------------------------------------------------------ reading

def check(conn) -> list[str]:
    """Changes between consecutive snapshots that no recorded trade or cash flow explains."""
    days = [r[0] for r in conn.execute("SELECT DISTINCT date FROM snapshots ORDER BY date")]
    out = []
    for prev, day in zip(days, days[1:]):
        want, got = _apply(_stored_book(conn, prev), *_events(conn, after=prev, until=day)), _stored_book(conn, day)
        for acct in want.keys() & got.keys():
            w, g = want[acct], got[acct]
            for t in sorted(w["qty"].keys() | g["qty"].keys()):
                d = g["qty"].get(t, 0.0) - w["qty"].get(t, 0.0)
                if abs(d) > QTY_TOL:
                    out.append(f"{day} {acct}: {t} {d:+g} shares")
            if abs(d := g["cash"] - w["cash"]) > CASH_TOL:
                out.append(f"{day} {acct}: cash {'+' if d > 0 else '-'}${abs(d):,.2f}")
    return out


def report(conn) -> list[dict]:
    """One row per day: {date, taken_at, spy_close, total, accounts: {account: {cash, stock_value, total_value}}}."""
    rows: dict[str, dict] = {}
    for r in conn.execute("SELECT * FROM snapshots ORDER BY date, account"):
        d = rows.setdefault(r["date"], {"date": r["date"], "taken_at": r["taken_at"], "spy_close": r["spy_close"],
                                        "total": 0.0, "accounts": {}})
        d["accounts"][r["account"]] = {k: r[k] for k in ("cash", "stock_value", "total_value")}
        d["total"] += r["total_value"]
    return list(rows.values())
