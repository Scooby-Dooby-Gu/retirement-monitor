"""Deterministic portfolio math. Every number in an email comes from here, never from the LLM."""
from __future__ import annotations

from collections import defaultdict
from datetime import date

import pandas as pd

from .config import Settings


def pct(a: float, b: float) -> float:
    return (a / b - 1) * 100 if b else 0.0


def combined_holdings(settings: Settings) -> dict[str, dict]:
    out: dict[str, dict] = defaultdict(lambda: {"qty": 0.0, "cost_basis": 0.0, "by_account": {}})
    for p in settings.positions:
        h = out[p.ticker]
        h["qty"] += p.qty
        h["cost_basis"] += p.cost_basis
        h["by_account"][p.account] = p.qty
    return dict(out)


def _close_on_or_before(closes: pd.DataFrame, when: pd.Timestamp) -> pd.Series:
    sub = closes.loc[:when]
    if sub.empty:
        raise ValueError(f"No prices on or before {when.date()}")
    return sub.ffill().iloc[-1]


def snapshot(settings: Settings, closes: pd.DataFrame) -> dict:
    """Current value and day change per holding and per account."""
    last = closes.ffill().iloc[-1]
    prev = closes.ffill().iloc[-2]
    rows, accounts = [], defaultdict(lambda: {"value": 0.0, "day_change": 0.0, "cost_basis": 0.0})
    for p in settings.positions:
        a = accounts[p.account]
        a["owner"] = p.owner
        a["value"] += p.qty * last[p.ticker]
        a["day_change"] += p.qty * (last[p.ticker] - prev[p.ticker])
        a["cost_basis"] += p.cost_basis
    for acct, cash in settings.cash.items():
        accounts[acct]["value"] += cash
        accounts[acct]["cash"] = cash

    total_value = sum(a["value"] for a in accounts.values())
    for t, h in combined_holdings(settings).items():
        value = h["qty"] * last[t]
        rows.append({
            "ticker": t, "name": settings.name(t), "qty": h["qty"], "price": float(last[t]),
            "day_pct": pct(last[t], prev[t]), "day_change": h["qty"] * (last[t] - prev[t]), "value": value, "weight": value / total_value * 100 if total_value else 0,
            "cost_basis": h["cost_basis"], "unrealized": value - h["cost_basis"], "unrealized_pct": pct(value, h["cost_basis"]),
        })
    rows.sort(key=lambda r: -r["value"])
    return {
        "as_of": closes.index[-1].strftime("%Y-%m-%d"),
        "holdings": rows,
        "accounts": dict(accounts),
        "total_value": total_value,
        "day_change": sum(a["day_change"] for a in accounts.values()),
        "cost_basis": sum(a["cost_basis"] for a in accounts.values()),
    }


def month_bounds(year: int, month: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    first = pd.Timestamp(date(year, month, 1))
    next_first = first + pd.offsets.MonthBegin(1)
    return first - pd.Timedelta(days=1), next_first - pd.Timedelta(days=1)


def recap_stats(settings: Settings, closes: pd.DataFrame, year: int, month: int) -> dict:
    """Holdings-based returns for the month and year to date (assumes current positions were held all period)."""
    before_month, month_end = month_bounds(year, month)
    before_year = pd.Timestamp(date(year, 1, 1)) - pd.Timedelta(days=1)
    p0 = _close_on_or_before(closes, before_month)
    p1 = _close_on_or_before(closes, month_end)
    py = _close_on_or_before(closes, before_year)
    end_date = closes.loc[:month_end].index[-1].strftime("%Y-%m-%d")

    holdings = []
    v0 = v1 = vy = cost = 0.0
    for t, h in combined_holdings(settings).items():
        q = h["qty"]
        # A holding without a price at the start of the year (e.g. a recent IPO) counts from its first price.
        start_y = py[t] if pd.notna(py[t]) else closes[t].dropna().iloc[0]
        row = {
            "ticker": t, "name": settings.name(t), "qty": q,
            "price_start": float(p0[t]), "price_end": float(p1[t]),
            "value_start": q * p0[t], "value_end": q * p1[t],
            "month_pct": pct(p1[t], p0[t]), "ytd_pct": pct(p1[t], start_y),
            "month_change": q * (p1[t] - p0[t]),
            "cost_basis": h["cost_basis"], "unrealized": q * p1[t] - h["cost_basis"],
            "unrealized_pct": pct(q * p1[t], h["cost_basis"]),
        }
        holdings.append(row)
        v0 += row["value_start"]
        v1 += row["value_end"]
        vy += q * start_y
        cost += h["cost_basis"]

    cash = sum(settings.cash.values())
    for r in holdings:
        r["weight"] = r["value_end"] / (v1 + cash) * 100
    holdings.sort(key=lambda r: -r["month_pct"])

    accounts = {}
    for p in settings.positions:
        a = accounts.setdefault(p.account, {"owner": p.owner, "value_start": settings.cash[p.account],
                                            "value_end": settings.cash[p.account], "cost_basis": 0.0})
        a["value_start"] += p.qty * p0[p.ticker]
        a["value_end"] += p.qty * p1[p.ticker]
        a["cost_basis"] += p.cost_basis
    for acct, a in accounts.items():
        a["month_pct"] = pct(a["value_end"], a["value_start"])
        a["unrealized"] = a["value_end"] - settings.cash[acct] - a["cost_basis"]

    benchmarks = {
        b: {"month_pct": pct(p1[b], p0[b]), "ytd_pct": pct(p1[b], py[b])}
        for b in settings.market_benchmarks if b in closes.columns
    }
    top2 = sorted(holdings, key=lambda r: -r["weight"])[:2]

    return {
        "year": year, "month": month, "month_name": pd.Timestamp(date(year, month, 1)).strftime("%B"),
        "end_date": end_date,
        "holdings": holdings,
        "accounts": accounts,
        "total_start": v0 + cash, "total_end": v1 + cash, "cash": cash,
        "month_change": v1 - v0, "month_pct": pct(v1, v0), "ytd_pct": pct(v1, vy),
        "cost_basis": cost, "unrealized": v1 - cost, "unrealized_pct": pct(v1, cost),
        "benchmarks": benchmarks,
        "top2_weight": sum(r["weight"] for r in top2), "top2": [r["ticker"] for r in top2],
    }
