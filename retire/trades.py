"""Trades you actually made, usually on an agent plan, and what each one did for you since.

Nothing here trades. You record a trade after placing it at the broker (`retire trades add`), with an
optional note. From then on code tracks the road not taken:

- a sale: what the shares sold would be worth had you kept them, against the cash the sale raised;
- a buy: what the shares bought are worth now, against what they cost.

`effect` is what the trade did for you, in dollars: proceeds minus kept value for a sale, value minus cost for
a buy. Positive means the trade helped; negative means doing nothing would have been better (the opportunity
cost). The value is marked at 5, 20 and 60 trading days after the trade and frozen there (the daily learning
job does this), and also shown at the latest close. Dividends are ignored, and the cash from a sale is
assumed to sit as cash.
"""
from __future__ import annotations

import pandas as pd

from . import db
from .config import Settings

HORIZONS = (5, 20, 60)


def add(conn, *, date: str, account: str, ticker: str, action: str, shares: float, price: float,
        plan_id: int | None = None, note: str = "") -> int:
    action = action.lower()
    if action not in ("sell", "buy"):
        raise ValueError("action must be sell or buy")
    if shares <= 0 or price <= 0:
        raise ValueError("shares and price must be positive")
    cur = conn.execute(
        "INSERT INTO trades(created_at, date, account, ticker, action, shares, price, plan_id, note)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        (db.now_iso(), date, account, ticker.upper(), action, float(shares), float(price), plan_id, note or ""))
    return cur.lastrowid


SELL_ACTIONS = ("sell", "trim", "reduce")
BUY_ACTIONS = ("buy", "add")


def from_plan(conn, plan_row, prices: dict[str, float], date: str, note: str = "") -> list[int]:
    """Record every sell/buy step of a plan as done at the given fill prices (ticker -> price). Returns trade ids."""
    import json

    p = json.loads(plan_row["plan"])
    letters = p.get("accounts") or {}
    ids = []
    for s in p["plan"]["steps"]:
        act = (s.get("action") or "").lower()
        action = "sell" if act in SELL_ACTIONS else "buy" if act in BUY_ACTIONS else None
        if action is None or not s.get("shares"):
            continue
        if not s.get("account") or s["account"] not in letters:
            raise ValueError(f"plan #{plan_row['id']} step for {s['ticker']} names no single account; "
                             "record it with `retire trades add`")
        if s["ticker"] not in prices:
            raise ValueError(f"no fill price for {s['ticker']}")
        ids.append(add(conn, date=date, account=letters[s["account"]], ticker=s["ticker"], action=action,
                       shares=float(s["shares"]), price=prices[s["ticker"]], plan_id=plan_row["id"], note=note))
    if not ids:
        raise ValueError(f"plan #{plan_row['id']} has no sell or buy steps with share counts")
    return ids


def set_note(conn, trade_id: int, note: str) -> None:
    if conn.execute("UPDATE trades SET note = ? WHERE id = ?", (note, trade_id)).rowcount == 0:
        raise ValueError(f"no trade #{trade_id}")


def _series(closes: pd.DataFrame, ticker: str) -> pd.Series | None:
    if ticker not in closes:
        return None
    s = closes[ticker].dropna()
    return s if not s.empty else None


def _start_index(px: pd.Series, date: str) -> int | None:
    """Index of the trade day's close (or the last close before it) in px."""
    i = px.index.searchsorted(pd.Timestamp(date), side="right") - 1
    return int(i) if i >= 0 else None


def mark(closes: pd.DataFrame) -> int:
    """Freeze each trade's close 5, 20 and 60 trading days later, once that day has passed. Returns new marks."""
    n = 0
    with db.connect() as conn:
        for t in conn.execute("SELECT * FROM trades").fetchall():
            px = _series(closes, t["ticker"])
            i = None if px is None else _start_index(px, t["date"])
            if i is None:
                continue
            done = {r["horizon"] for r in conn.execute("SELECT horizon FROM trade_marks WHERE trade_id = ?", (t["id"],))}
            for h in HORIZONS:
                # A mark needs a completed close: the last row may be today's live price during market hours.
                if h in done or i + h >= len(px) - 1:
                    continue
                conn.execute("INSERT INTO trade_marks(trade_id, horizon, date, close) VALUES (?,?,?,?)",
                             (t["id"], h, px.index[i + h].strftime("%Y-%m-%d"), float(px.iloc[i + h])))
                n += 1
    return n


def _effect(t, close: float) -> dict:
    value = t["shares"] * close            # the shares sold (if kept) or bought, at this close
    base = t["shares"] * t["price"]        # cash raised by the sale, or paid for the buy
    effect = (base - value) if t["action"] == "sell" else (value - base)
    return {"close": close, "value": value, "effect": effect, "stock_pct": (close / t["price"] - 1) * 100}


def report(settings: Settings | None, closes: pd.DataFrame, as_of: str | None = None) -> list[dict]:
    """Every recorded trade up to `as_of` (default: all), with its frozen marks and its effect at the latest close."""
    owners = {p.account: p.owner for p in settings.positions} if settings else {}
    end = pd.Timestamp(as_of) if as_of else None
    out = []
    with db.connect() as conn:
        trades = conn.execute("SELECT * FROM trades ORDER BY date, id").fetchall()
        for t in trades:
            if end is not None and pd.Timestamp(t["date"]) > end:
                continue
            plan = db.get_plan(conn, t["plan_id"]) if t["plan_id"] else None
            marks = {r["horizon"]: _effect(t, r["close"]) | {"date": r["date"]}
                     for r in conn.execute("SELECT * FROM trade_marks WHERE trade_id = ?", (t["id"],))
                     if end is None or pd.Timestamp(r["date"]) <= end}
            px = _series(closes, t["ticker"])
            latest = None
            if px is not None:
                sub = px.loc[:end] if end is not None else px
                if not sub.empty:
                    latest = _effect(t, float(sub.iloc[-1])) | {"date": sub.index[-1].strftime("%Y-%m-%d")}
            out.append({
                "id": t["id"], "date": t["date"], "account": t["account"],
                "owner": owners.get(t["account"], t["account"]), "ticker": t["ticker"], "action": t["action"],
                "shares": t["shares"], "price": t["price"], "amount": t["shares"] * t["price"],
                "plan_id": t["plan_id"], "plan_decision": plan["decision"] if plan else None,
                "note": t["note"] or "", "marks": marks, "latest": latest,
            })
    return out


def total_effect(rows: list[dict]) -> float:
    return sum(r["latest"]["effect"] for r in rows if r["latest"])


def by_plan(rows: list[dict]) -> list[dict]:
    """Trades grouped by plan (one row per plan, or per trade when it has none), effects summed."""
    groups: dict = {}
    for r in rows:
        key = ("plan", r["plan_id"]) if r["plan_id"] else ("trade", r["id"])
        g = groups.setdefault(key, {"plan_id": r["plan_id"], "plan_decision": r["plan_decision"],
                                    "date": r["date"], "ticker": r["ticker"], "action": r["action"],
                                    "price": r["price"], "shares": 0.0, "amount": 0.0, "notes": [],
                                    "marks": {}, "latest": None, "accounts": []})
        g["shares"] += r["shares"]
        g["amount"] += r["amount"]
        g["accounts"].append(f"{r['shares']:g} {r['owner']}")
        if r["note"] and r["note"] not in g["notes"]:
            g["notes"].append(r["note"])
        for h, m in r["marks"].items():
            acc = g["marks"].setdefault(h, {"date": m["date"], "value": 0.0, "effect": 0.0, "stock_pct": m["stock_pct"]})
            acc["value"] += m["value"]
            acc["effect"] += m["effect"]
        if r["latest"]:
            acc = g["latest"] or {"date": r["latest"]["date"], "value": 0.0, "effect": 0.0,
                                  "stock_pct": r["latest"]["stock_pct"], "close": r["latest"]["close"]}
            acc["value"] += r["latest"]["value"]
            acc["effect"] += r["latest"]["effect"]
            g["latest"] = acc
    return list(groups.values())
