"""The live momentum rule shown next to Opus in every alert email (config decisions.models.momentum,
provider "rule"). SELL a drop when the price is below its 50-day average; otherwise HOLD. Pure arithmetic.

decide.build_context supplies `ma50` (average of the 50 closes before the alert day) and `price` (the alert
price). Alternatives from the trend research live in research/trend.py and research/trend_backtest.py.
"""
from __future__ import annotations

import math


def _f(x: float, nd: int = 1, suffix: str = "") -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.{nd}f}{suffix}"


def momentum_call(c: dict) -> dict:
    """The momentum rule: SELL a drop when the stock was already below its 50-day average. Pure arithmetic."""
    drop = c["raw_pct"] < 0
    below = not math.isnan(c["ma50"]) and c["price"] < c["ma50"]
    gap = (c["price"] / c["ma50"] - 1) * 100 if not math.isnan(c["ma50"]) else float("nan")
    sell = drop and below
    why = (f"Today's move is {'a drop' if drop else 'a rise'} of {abs(c['raw_pct']):.1f}%, and the price "
           f"(${c['price']:.2f}) is {_f(gap)}% versus its 50-day average (${c['ma50']:.2f}). "
           + ("Both point down, so the rule says SELL." if sell else
              "The rule only sells a drop in a stock that is already below its 50-day average, so HOLD."))
    # p_sell is not a forecast here; 0.51/0.49 only keeps the call consistent for scoring.
    return {"decision": "SELL" if sell else "HOLD", "p_sell": 0.51 if sell else 0.49, "reasoning": why}
