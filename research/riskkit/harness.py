"""One backtest loop for every strategy.

Rules, the same for all strategies so results compare fairly:
  - Base weights are equal across the symbols that have a price, re-set every `rebalance` period (or pass
    your own fixed `base_weights`). A symbol joins on its first price.
  - At each rebalance date's close the strategy sees prices up to that close and its own NAV up to that day,
    and returns exposure. Target weight = base weight x exposure; the rest sits in cash earning `rf_annual`.
  - Trades fill at that same close and pay `cost_bps` per side on the traded value. Returns from the next
    day on use the new weights, and weights drift with prices between rebalances.
  - Before `strategy.warmup()` days of history the book holds exposure 1.0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import Strategy
from .metrics import TD_YEAR, deflated_sharpe, summarize


@dataclass
class Result:
    name: str
    nav: pd.Series
    exposure: pd.Series          # portfolio-level average exposure on each day
    stats: dict


def _rebalance_days(index: pd.DatetimeIndex, freq: str) -> set:
    if freq == "daily":
        return set(index)
    if freq == "weekly":
        key = index.to_period("W")
    elif freq == "monthly":
        key = index.to_period("M")
    else:
        raise ValueError(f"rebalance must be daily, weekly or monthly, not {freq!r}")
    s = pd.Series(index, index=index)
    return set(s.groupby(key).max())


def run(strategy: Strategy | None, prices: pd.DataFrame, start: str | None = None, end: str | None = None,
        rebalance: str = "monthly", cost_bps: float = 5.0, rf_annual: float = 0.0,
        base_weights: dict[str, float] | None = None) -> Result:
    """strategy=None is buy-and-hold of the same base weights (the baseline every report shows)."""
    prices = prices.sort_index()
    days = prices.loc[start:end].index
    if len(days) < 2:
        raise ValueError("need at least two trading days in the window")
    rets = prices.pct_change()
    reb = _rebalance_days(days, rebalance)
    rf_day = (1 + rf_annual) ** (1 / TD_YEAR) - 1
    first_loc = prices.index.get_loc(days[0])

    w = pd.Series(0.0, index=prices.columns)       # current weights in each symbol (fractions of NAV)
    nav_vals, exp_vals, turnover = [1.0], [], 0.0
    for i, t in enumerate(days):
        if i > 0:                                   # earn today's return on yesterday's weights
            r = rets.loc[t].fillna(0.0)
            cash = 1.0 - w.sum()
            growth = (w * (1 + r)).sum() + cash * (1 + rf_day)
            nav_vals.append(nav_vals[-1] * growth)
            w = w * (1 + r) / growth
        if t in reb or i == 0:
            avail = prices.loc[t].notna()
            if base_weights:
                base = pd.Series(base_weights).reindex(prices.columns).fillna(0.0).where(avail, 0.0)
            else:
                base = avail.astype(float) / max(avail.sum(), 1)
            hist = prices.iloc[: first_loc + i + 1]
            if strategy is None or len(hist) < strategy.warmup():
                ex = 1.0
            else:
                nav_hist = pd.Series(nav_vals, index=days[: len(nav_vals)])
                ex = strategy.exposure(hist, nav_hist)
                if strategy.scope == "asset":
                    ex = strategy.clip(pd.Series(ex).reindex(prices.columns))
                else:
                    ex = strategy.clip(ex)
            target = base * ex
            traded = float((target - w).abs().sum())
            turnover += traded
            nav_vals[-1] *= 1 - traded * cost_bps / 1e4
            w = target
        invested = float(w.sum())
        exp_vals.append(invested)

    nav = pd.Series(nav_vals, index=days)
    exposure = pd.Series(exp_vals, index=days)
    name = strategy.name if strategy is not None else "buy_and_hold"
    return Result(name, nav, exposure, summarize(nav, rf_annual, exposure, turnover))


def compare(strategies: list[Strategy], prices: pd.DataFrame, **kw) -> pd.DataFrame:
    """Buy-and-hold plus each strategy, one row each. `dsr` is the deflated Sharpe ratio, counting every
    strategy in this run as a trial: the chance the Sharpe is really above zero, not luck from trying many."""
    rows = [run(None, prices, **kw)] + [run(s, prices, **kw) for s in strategies]
    daily = [r.nav.pct_change().dropna() for r in rows]
    trials = [float(d.mean() / d.std()) for d in daily if d.std() > 0]
    for r, d in zip(rows, daily):
        r.stats["dsr"] = deflated_sharpe(d, trials)["dsr"] if d.std() > 0 else float("nan")
    return pd.DataFrame({r.name: r.stats for r in rows}).T.round(3)
