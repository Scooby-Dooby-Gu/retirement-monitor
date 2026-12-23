"""Trend ensemble: hold each stock in proportion to how many of its 1, 3 and 12-month trends are up.

Hurst, Ooi & Pedersen (2017) find trend-following profitable across a century of data using an equal blend of
1, 3 and 12-month time-series momentum signals, with its best returns in the worst equity drawdowns. The
paper's version goes long or short and scales each position to a volatility target; this long-only version
keeps the blend but maps it to an exposure: the share of the three lookbacks with a positive return
(0, 1/3, 2/3 or 1).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ..base import PaperRef, Strategy
from ..registry import register


@register
@dataclass
class TrendEnsemble(Strategy):
    name = "trend_ensemble"
    scope = "asset"
    paper = PaperRef(
        key="hurst2017",
        title="A Century of Evidence on Trend-Following Investing",
        authors="Brian Hurst, Yao Hua Ooi, Lasse Heje Pedersen",
        year=2017,
        venue="Journal of Portfolio Management 44(1)",
        url="https://doi.org/10.3905/jpm.2017.44.1.015",
        finding="An equal blend of 1, 3 and 12-month trend signals made money in every decade since 1880 and "
                "did best in the largest equity drawdowns.",
    )
    lookbacks: tuple[int, ...] = field(default=(21, 63, 252))   # trading days for 1, 3 and 12 months

    def warmup(self) -> int:
        return max(self.lookbacks) + 1

    def exposure(self, prices: pd.DataFrame, nav: pd.Series) -> pd.Series:
        last = prices.iloc[-1]
        votes = []
        for n in self.lookbacks:
            past = prices.iloc[-n - 1] if len(prices) > n else pd.Series(float("nan"), index=prices.columns)
            votes.append((last / past - 1 > 0).astype(float).where(past.notna() & last.notna()))
        share_up = pd.concat(votes, axis=1).mean(axis=1, skipna=False)
        return share_up.fillna(1.0)    # a stock without 12 months of history is held in full
