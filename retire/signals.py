"""Trend readings from the papers, computed in code for the agent's trend_signals tool. Readings, not decisions.

  strength     Lemperiere et al. (2014, "Two centuries of trend following"): at a month-end,
               s = (close - EMA of past monthly closes) / EMA of absolute monthly changes, 5-month decay (alpha 1/5).
               saturated = tanh(s / 0.89): the paper's best fit of next-month moves flattens past |s| ~ 0.89.
  turning      Wood, Roberts & Zohren (2021, "Slow momentum with fast reversion"): trend rules make bad bets just
               after a trend turns. Proxy: the 1-month return disagrees in sign with the 12-month return.
               (The paper's own changepoint model is a Gaussian-process detector, not used here.)

The checks on our own holdings are in research/signal_backtest.py.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

N_MONTHS = 5
S_STAR = 0.89


def strength(monthly: pd.Series, n: int = N_MONTHS) -> pd.Series:
    """Lemperiere's s_n at each month-end, from that close and earlier ones only."""
    ref = monthly.shift(1).ewm(alpha=1 / n, adjust=False).mean()
    sig = monthly.diff().abs().shift(1).ewm(alpha=1 / n, adjust=False).mean()
    return (monthly - ref) / sig


def _r(x, nd=2):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def trend_signals(closes: pd.Series) -> dict:
    """Both readings for one symbol from its daily closes. The last close counts as the current month-end."""
    px = closes.dropna()
    monthly = px.resample("ME").last().dropna()
    if len(monthly) < 14:
        raise ValueError("needs at least 14 months of prices")
    s = float(strength(monthly).iloc[-1])

    def ret(n):
        return (px.iloc[-1] / px.iloc[-1 - n] - 1) * 100 if len(px) > n else float("nan")

    r1, r3, r12 = ret(21), ret(63), ret(252)
    turning = bool(np.isfinite(r1) and np.isfinite(r12) and np.sign(r1) != np.sign(r12) and r1 != 0)
    return {
        "as_of": px.index[-1].strftime("%Y-%m-%d"),
        "trend_strength": {
            "s": _r(s), "saturated": _r(math.tanh(s / S_STAR)),
            "reading": ("strong uptrend" if s > 2 else "uptrend" if s > 0.5 else "strong downtrend" if s < -2
                        else "downtrend" if s < -0.5 else "no clear trend"),
            "how": "price minus its 5-month exponential average, in units of its typical monthly move "
                   "[lemperiere_2014]; saturated = tanh(s/0.89), the paper's finding that very strong trends "
                   "predict no more than moderate ones"},
        "turning_point": {
            "flag": turning, "ret_1m_pct": _r(r1), "ret_3m_pct": _r(r3), "ret_12m_pct": _r(r12),
            "how": "flag = the last month's move runs against the 12-month trend, when 12-month trend rules make "
                   "their bad bets [wood_2021]"},
    }
