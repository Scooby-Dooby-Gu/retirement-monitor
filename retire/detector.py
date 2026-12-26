"""Swing detection: separate company-specific moves from sector/market moves.

abnormal return = stock return - beta * benchmark return
z = abnormal return / std(recent abnormal returns)

A holding is flagged when |z| is large AND the raw move is large, so a day
where all of software falls 5% together doesn't fire, but one stock falling 12% does.
It is also flagged, whatever its z, when the raw move reaches big_move_pct (if set), so a
very volatile stock falling 10% with its sector still gets a look (big_move=True).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class Move:
    ticker: str
    benchmark: str
    date: str
    price: float
    raw_pct: float
    benchmark_pct: float
    beta: float
    abnormal_pct: float
    z: float
    flagged: bool
    big_move: bool = False   # flagged by the raw-move rule alone, not by z

    def to_dict(self) -> dict:
        return asdict(self)


def is_big(raw_pct: float, big_move_pct: float | None) -> bool:
    """A raw move of big_move_pct or more, up or down (0 or None turns the rule off)."""
    return bool(big_move_pct) and abs(raw_pct) >= big_move_pct


def analyze(closes: pd.DataFrame, ticker: str, benchmark: str, *, z_threshold: float, min_abs_move_pct: float,
            beta_lookback_days: int = 250, vol_lookback_days: int = 60,
            big_move_pct: float | None = None) -> Move | None:
    pair = closes[[ticker, benchmark]].dropna()
    if len(pair) < vol_lookback_days + 2:
        return None
    rets = pair.pct_change().dropna()
    today = rets.iloc[-1]
    hist = rets.iloc[:-1]

    beta_win = hist.tail(beta_lookback_days)
    var_b = beta_win[benchmark].var()
    beta = float(beta_win[ticker].cov(beta_win[benchmark]) / var_b) if var_b > 0 else 1.0

    resid = (hist[ticker] - beta * hist[benchmark]).tail(vol_lookback_days)
    sigma = float(resid.std())
    abnormal = float(today[ticker] - beta * today[benchmark])
    z = abnormal / sigma if sigma > 0 else 0.0
    raw_pct = float(today[ticker]) * 100
    z_hit = bool(np.isfinite(z)) and abs(z) >= z_threshold and abs(raw_pct) >= min_abs_move_pct
    big_hit = is_big(raw_pct, big_move_pct)

    return Move(
        ticker=ticker,
        benchmark=benchmark,
        date=pair.index[-1].strftime("%Y-%m-%d"),
        price=float(pair[ticker].iloc[-1]),
        raw_pct=round(raw_pct, 2),
        benchmark_pct=round(float(today[benchmark]) * 100, 2),
        beta=round(beta, 2),
        abnormal_pct=round(abnormal * 100, 2),
        z=round(z, 2) if np.isfinite(z) else 0.0,
        flagged=z_hit or big_hit,
        big_move=big_hit and not z_hit,
    )
