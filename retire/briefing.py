"""Extra facts for the agent's alert brief, each computed in code and kept to a line or two.

risk flags (which escalation rules fired), the market regime, cash and the sector's weight, other alerts the same
day, this stock's last 60 days with us (alerts, plans, trades, an open buy-back), the lead trader's weight and
recent moves (only where data/lead exists), the next earnings date (Finnhub), and the closest peers' moves, earnings
and news (peers.py).

Every part is optional: one that fails or has no data is left out, and none ever stops a run. On a past alert
(`live=False`) only what was known before the alert date is used, and the parts that only exist as "now" (earnings
calendar, the lead trader's current book, peer news) are left out.
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta, timezone

import httpx
import pandas as pd

from . import db, escalate, peers, running_view
from .config import Settings, env
from .portfolio import combined_holdings

log = logging.getLogger(__name__)

EVERY_ALERT = "every move alert gets a review"
REGIME_LABEL = {1.0: "risk on, 100% of normal stock exposure", 0.75: "mixed, 75% of normal stock exposure",
                0.5: "risk off, 50% of normal stock exposure"}


def risk_flags(reasons: list[str]) -> str:
    flags = [r for r in reasons if r != EVERY_ALERT]
    return "Risk flags: " + ("; ".join(flags) if flags else "none (an ordinary move alert)")


def _regime(conn, d: str, live: bool) -> str | None:
    import json
    q = "SELECT detail FROM runs WHERE kind = 'regime' AND status = 'ok'" + ("" if live else " AND created_at < ?")
    row = conn.execute(q + " ORDER BY id DESC LIMIT 1", () if live else (d,)).fetchone()
    if not row:
        return None
    r = (json.loads(row["detail"]) or {}).get("regime") or {}
    if "exposure" not in r:
        return None
    return (f"Market regime ({r.get('month')}, S&P 500 trend and 12-month return vs T-bills): "
            f"{REGIME_LABEL.get(r['exposure'], f'{r['exposure']:.0%} of normal stock exposure')}.")


def _book(settings: Settings, c: dict, closes: pd.DataFrame) -> str:
    """Cash and the sector's weight at the alert price (other holdings at the previous close)."""
    prev = closes.sort_index().loc[:pd.Timestamp(c["date"]) - pd.Timedelta(days=1)].ffill().iloc[-1]
    h = combined_holdings(settings)
    val = {t: x["qty"] * (c["price"] if t == c["ticker"] else float(prev[t])) for t, x in h.items() if t in prev}
    cash = sum(settings.cash.values())
    total = sum(val.values()) + cash
    bench = settings.benchmark(c["ticker"])
    sector = sum(v for t, v in val.items() if settings.benchmark(t) == bench)
    name = escalate.SECTOR_NAMES.get(bench, bench)
    lim = escalate.cfg(settings)["max_sector_weight_pct"]
    return (f"Cash: ${cash:,.0f} ({cash / total * 100:.1f}% of the portfolio). {name.capitalize()} ({bench}) holdings: "
            f"{sector / total * 100:.1f}% of the portfolio (limit {lim:.0f}%).")


def _same_day(conn, c: dict) -> str:
    rows = conn.execute("SELECT ticker, raw_pct, z FROM alerts WHERE date = ? AND ticker != ? ORDER BY id",
                        (c["date"], c["ticker"])).fetchall()
    if not rows:
        return "Other alerts today: none."
    return "Other alerts today: " + ", ".join(f"{r['ticker']} {r['raw_pct']:+.1f}% (z {r['z']:+.1f})" for r in rows) + "."


def _history(conn, c: dict, days: int = 60) -> str:
    t, d = c["ticker"], c["date"]
    start = (date.fromisoformat(d) - timedelta(days=days)).isoformat()
    lines = []
    for a in conn.execute("SELECT id, date, raw_pct FROM alerts WHERE ticker = ? AND date >= ? AND date < ?"
                          " ORDER BY date", (t, start, d)).fetchall():
        lines.append(f"{a['date']} alert {a['raw_pct']:+.1f}%")
    for p in conn.execute("SELECT id, created_at, decision, status FROM plans WHERE ticker = ? AND created_at >= ?"
                          " AND created_at < ? ORDER BY id", (t, start, d)).fetchall():
        lines.append(f"{p['created_at'][:10]} plan #{p['id']} {p['decision']}, {p['status']}")
    for x in conn.execute("SELECT date, action, SUM(shares) n, AVG(price) px FROM trades WHERE ticker = ?"
                          " AND date >= ? AND date < ? GROUP BY date, action ORDER BY date", (t, start, d)).fetchall():
        lines.append(f"{x['date']} you {'sold' if x['action'] == 'sell' else 'bought'} {x['n']:g} at ${x['px']:.2f}")
    out = (f"This stock, last {days} days: " + "; ".join(sorted(lines)) + ".") if lines else \
        f"This stock, last {days} days: no earlier alerts, plans or trades."
    sell = conn.execute(
        "SELECT a.id, a.date FROM decisions dd JOIN alerts a ON a.id = dd.alert_id WHERE dd.model = 'momentum'"
        " AND dd.decision = 'SELL' AND a.ticker = ? AND a.date < ? AND a.date >= ? ORDER BY a.date DESC LIMIT 1",
        (t, d, (date.fromisoformat(d) - timedelta(days=180)).isoformat())).fetchone()
    if sell and not conn.execute("SELECT 1 FROM runs WHERE kind = 'buyback' AND slot = ?",
                                 (f"buyback-{t}-{sell['id']}",)).fetchone():
        out += (f" Open buy-back: the momentum rule said SELL on {sell['date']} and is waiting for a close back "
                "above the 50-day average.")
    return out


def _lead(settings: Settings, ticker: str, when: datetime) -> str | None:
    """The lead trader's weight in this name and their moves in it (last 60 days). None without data/lead."""
    try:
        from .lead import book, context
        b = book.load()
    except (FileNotFoundError, ImportError):
        return None
    w = b["weights"].get(ticker)
    held = (f"holds {ticker} at about {w:.1f}% of their book (as of {b['as_of']})" if w
            else f"does not hold {ticker} (book as of {b['as_of']})")
    word = re.compile(rf"\b{re.escape(ticker)}\b", re.I)
    moves = [a for a in context.latest_actions(settings, now=when, days=60) if word.search(a["what"])]
    recent = ("; last 60 days: " + "; ".join(f"{m['date']} {m['what']}"[:160] for m in moves[:3])) if moves \
        else "; no moves in it in the last 60 days"
    return f"Lead trader (the book one account mirrors): {held}{recent}."


def _earnings(ticker: str, d: str, timeout: float = 5) -> str | None:
    key = env("FINNHUB_API_KEY")
    if not key:
        return None
    end = (date.fromisoformat(d) + timedelta(days=120)).isoformat()
    r = httpx.get("https://finnhub.io/api/v1/calendar/earnings",
                  params={"from": d, "to": end, "symbol": ticker}, headers={"X-Finnhub-Token": key}, timeout=timeout)
    r.raise_for_status()
    rows = sorted((x for x in r.json().get("earningsCalendar") or [] if x.get("date")), key=lambda x: x["date"])
    if not rows:
        return "Next earnings: none scheduled in the next 120 days (Finnhub)."
    x = rows[0]
    days = (date.fromisoformat(x["date"]) - date.fromisoformat(d)).days
    when = {"bmo": " before the open", "amc": " after the close"}.get(x.get("hour") or "", "")
    return f"Next earnings: {x['date']}{when}, in {days} days (Finnhub)."


def context_lines(settings: Settings, c: dict, closes: pd.DataFrame, reasons: list[str], *, live: bool = True) -> str:
    """The extra lines for the alert brief. Never raises."""
    lines = [risk_flags(reasons)]

    def add(name, fn):
        try:
            x = fn()
            if x:
                lines.append(x)
        except Exception as exc:  # noqa: BLE001  (a missing piece never stops the review)
            log.warning("brief: %s left out: %s", name, exc)

    with db.connect() as conn:
        add("regime", lambda: _regime(conn, c["date"], live))
        add("book", lambda: _book(settings, c, closes))
        add("same day", lambda: _same_day(conn, c))
        add("history", lambda: _history(conn, c))
        if settings.raw.get("agent", {}).get("running_view"):
            add("running view", lambda: running_view.text(running_view.view(
                running_view.saved_causes(conn, c["ticker"], c["date"], c["alert_id"]) + (c.get("causes") or []), c["date"])))
    if live:
        add("lead", lambda: _lead(settings, c["ticker"], datetime.now(timezone.utc)))
        add("earnings", lambda: _earnings(c["ticker"], c["date"]))
        add("peers", lambda: peers.brief_lines(settings, c))
    return "\n".join(lines)

