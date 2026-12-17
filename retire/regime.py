"""Two trend signals chosen from the momentum research (2026-12-12). Advice only: nothing is ever traded.

1. Monthly market regime, half step (Antonacci 2014 absolute momentum + Faber 2007 10-month average, blended as in
   Hurst, Ooi & Pedersen 2017). Once a month, after the month's last close, two votes on the S&P 500 (SPY):
     - its 12-month total return beats 13-week T-bills (^IRX)
     - its price is above its 10-month average of month-end closes
   Stock exposure = 50% + 50% x (share of votes on): 100% (both on), 75% (one), 50% (none). It never goes below half,
   because the live 50-day alert rule already handles company-specific news, and the backtest (2000-2026, today's
   holdings) found this pairing had the best Sharpe (0.89) and cut the worst drop from -63% to -36%.
   The email says what changed since last month and, when exposure moves, how many shares that means per account
   (every holding scaled by new/old exposure, rounded down).

2. Buy-back signal for the live 50-day alert rule. The rule says SELL a drop below the 50-day average but never says
   when to come back; the backtest assumed a buy-back at the first close back above the 50-day average (Kaminski &
   Lo 2014: a stop only pays with a re-entry rule). After each momentum SELL call, this watches the stock and emails
   once, at the first close above its 50-day average.

Run by `retire tick` once a trading day after `regime.time` (default 16:30 ET), or by hand: `retire regime`.
"""
from __future__ import annotations

import json
import logging
import math
from datetime import date, datetime

import pandas as pd

from . import db, market, notify
from .config import Settings

log = logging.getLogger(__name__)

TD_YEAR = 252
DEFAULTS = {"enabled": True, "time": "16:30", "market": "SPY", "floor": 0.5, "sma_months": 10,
            "rf_fallback": 0.04, "buyback_days": 180}


def cfg(settings: Settings) -> dict:
    return DEFAULTS | (settings.raw.get("regime") or {})


# --------------------------------------------------------------------------------------------
# Signals (pure functions)
# --------------------------------------------------------------------------------------------

def month_end_closes(px: pd.Series) -> pd.Series:
    px = px.dropna()
    return px.groupby([px.index.year, px.index.month]).tail(1)


def regime_votes(spy: pd.Series, as_of: pd.Timestamp, tbill_12m: float, sma_months: int = 10) -> dict:
    """The two votes at `as_of` (a month-end close). tbill_12m = cash return over the same 12 months (0.04 = 4%)."""
    px = spy.loc[:as_of].dropna()
    out = {"as_of": str(px.index[-1].date()), "price": float(px.iloc[-1])}
    if len(px) > TD_YEAR:
        r12 = float(px.iloc[-1] / px.iloc[-1 - TD_YEAR] - 1)
        out |= {"return_12m": r12, "tbill_12m": tbill_12m, "abs_momentum": int(r12 > tbill_12m)}
    else:
        out |= {"return_12m": None, "tbill_12m": tbill_12m, "abs_momentum": None}
    me = month_end_closes(px)
    if len(me) >= sma_months:
        sma = float(me.iloc[-sma_months:].mean())
        out |= {"sma": sma, "above_sma": int(px.iloc[-1] > sma)}
    else:
        out |= {"sma": None, "above_sma": None}
    return out


def exposure(votes: dict, floor: float = 0.5) -> float:
    on = [v for v in (votes.get("abs_momentum"), votes.get("above_sma")) if v is not None]
    return 1.0 if not on else floor + (1 - floor) * sum(on) / len(on)


def tbill_return_12m(irx: pd.Series | None, as_of: pd.Timestamp, fallback: float) -> float:
    """Compounded return of rolling 13-week T-bills over the 12 months to as_of, from the ^IRX yield (in %)."""
    if irx is None or irx.dropna().empty:
        return fallback
    y = irx.loc[:as_of].dropna().iloc[-TD_YEAR:] / 100
    if len(y) < TD_YEAR // 2:
        return fallback
    return float((1 + y / TD_YEAR).prod() ** (TD_YEAR / len(y)) - 1)


def last_completed_month_end(px: pd.Series, today: date) -> pd.Timestamp | None:
    """The last month-end close strictly before the current month (the month is only complete once it ends)."""
    me = month_end_closes(px)
    me = me[me.index < pd.Timestamp(today.year, today.month, 1)]
    return me.index[-1] if len(me) else None


def scale_shares(settings: Settings, prices: dict[str, float], ratio: float) -> list[dict]:
    """Shares to trade per account and ticker to scale every holding by `ratio` (0.5 = halve, 2 = double).
    Sells round down (never sell more than held); buys round down too."""
    rows = []
    for p in settings.positions:
        price = prices.get(p.ticker)
        if not price or math.isnan(price) or p.qty <= 0:
            continue
        delta = p.qty * (ratio - 1)
        n = math.floor(abs(delta)) * (1 if delta > 0 else -1)
        if n:
            rows.append({"account": p.account, "owner": p.owner, "ticker": p.ticker, "qty": p.qty, "delta": n,
                         "price": price, "value": n * price})
    return sorted(rows, key=lambda r: (r["account"], r["value"]))


BUYBACK_GRACE_BARS = 5   # a crossing up to this many closes old still gets its (one) email


def buyback_signals(sells: list[dict], closes: pd.DataFrame, today: date, max_days: int = 180,
                    grace_bars: int = BUYBACK_GRACE_BARS) -> list[dict]:
    """For each ticker's latest momentum SELL (within max_days), the first close after it above the 50-day average,
    if that close is one of the last `grace_bars` closes. The caller sends each one once (runs kind "buyback"), so
    a day the Mac was asleep or the job failed delays the email instead of losing it."""
    latest: dict[str, dict] = {}
    for s in sorted(sells, key=lambda s: s["date"]):
        latest[s["ticker"]] = s
    out = []
    for tk, s in latest.items():
        if tk not in closes or (today - date.fromisoformat(s["date"])).days > max_days:
            continue
        px = closes[tk].dropna()
        ma = px.rolling(50, min_periods=50).mean()
        after = px.index > pd.Timestamp(s["date"])
        above = (px > ma) & after
        if not above.any():
            continue
        first = above[above].index[0]
        if first not in px.index[-grace_bars:]:
            continue          # crossed long ago: too late to be news
        out.append({"ticker": tk, "sell_date": s["date"], "alert_id": s["alert_id"],
                    "date": str(first.date()), "price": float(px.loc[first]), "ma50": float(ma.loc[first])})
    return out


# --------------------------------------------------------------------------------------------
# The job
# --------------------------------------------------------------------------------------------

def _momentum_sells(conn) -> list[dict]:
    rows = conn.execute(
        "SELECT a.id AS alert_id, a.date, a.ticker FROM decisions d JOIN alerts a ON a.id = d.alert_id "
        "WHERE d.model = 'momentum' AND d.decision = 'SELL'").fetchall()
    return [dict(r) for r in rows]


def _last_regime(conn) -> dict | None:
    row = conn.execute("SELECT detail FROM runs WHERE kind = 'regime' AND status = 'ok' ORDER BY id DESC LIMIT 1"
                       ).fetchone()
    if not row:
        return None
    try:
        return (json.loads(row["detail"]) or {}).get("regime")
    except (ValueError, TypeError):
        return None


def run(settings: Settings, *, dry_run: bool = False, today: date | None = None, closes: pd.DataFrame | None = None,
        force_month: bool = False) -> dict:
    """Daily: buy-back signals. Monthly (first run after a month ends, or force_month): the regime email."""
    c = cfg(settings)
    today = today or datetime.now(settings.tz).date()
    holdings = sorted({p.ticker for p in settings.positions})
    if closes is None:
        closes = market.fetch_closes(sorted(set(holdings) | {c["market"]}), period="2y")
        try:
            irx = market.fetch_closes(["^IRX"], period="2y")["^IRX"]
        except Exception as exc:  # noqa: BLE001
            log.warning("no T-bill yield (^IRX), using %.1f%%: %s", c["rf_fallback"] * 100, exc)
            irx = None
    else:
        irx = closes["^IRX"] if "^IRX" in closes else None
    summary: dict = {"status": "ok", "buybacks": [], "errors": []}
    when = datetime.now(settings.tz).strftime("%Y-%m-%d %H:%M")
    prices = {t: float(closes[t].dropna().iloc[-1]) for t in holdings if t in closes and closes[t].notna().any()}

    # 1. buy-back signals
    with db.connect() as conn:
        sells = _momentum_sells(conn)
    for sig in buyback_signals(sells, closes, today, c["buyback_days"]):
        slot = f"buyback-{sig['ticker']}-{sig['alert_id']}"
        with db.connect() as conn:
            if db.run_done(conn, "buyback", slot):
                continue
        held = [p for p in settings.positions if p.ticker == sig["ticker"]]
        html = notify.render("regime.html", kind="buyback", s=sig, held=held, when=when, settings=settings)
        res = notify.deliver(f"{sig['ticker']} is back above its 50-day average (buy-back signal)", html,
                             kind=f"buyback-{sig['ticker']}", dry_run=dry_run)
        summary["buybacks"].append({"ticker": sig["ticker"], "result": res})
        if not dry_run:
            with db.connect() as conn:
                db.record_run(conn, "buyback", slot, "ok", json.dumps(sig))

    # 2. monthly regime
    spy = closes[c["market"]]
    me = last_completed_month_end(spy, today)
    month = f"{me:%Y-%m}" if me is not None else None
    with db.connect() as conn:
        done = month is not None and db.run_done(conn, "regime", month)
        prev = _last_regime(conn)
    if me is not None and (force_month or not done):
        votes = regime_votes(spy, me, tbill_return_12m(irx, me, c["rf_fallback"]), c["sma_months"])
        expo = exposure(votes, c["floor"])
        prev_expo = (prev or {}).get("exposure", 1.0)
        changed = abs(expo - prev_expo) > 1e-9 and prev is not None
        trades = scale_shares(settings, prices, expo / prev_expo) if changed else []
        regime = {"month": month, "exposure": expo, "previous": prev_expo if prev else None, **votes}
        html = notify.render("regime.html", kind="regime", r=regime, changed=changed, trades=trades, when=when,
                             first=prev is None, settings=settings)
        label = {1.0: "risk on, 100%", 0.75: "mixed, 75%", 0.5: "risk off, 50%"}.get(expo, f"{expo:.0%}")
        subject = (f"Market regime {'CHANGED' if changed else 'unchanged'}: {label} of normal stock exposure "
                   f"({me:%b %Y})")
        summary["regime"] = regime
        summary["result"] = notify.deliver(subject, html, kind=f"regime-{month}", dry_run=dry_run)
        summary["slot"] = month
        if not dry_run:
            with db.connect() as conn:
                db.record_run(conn, "regime", month, "ok", json.dumps({"regime": regime}, default=str))
    return summary
