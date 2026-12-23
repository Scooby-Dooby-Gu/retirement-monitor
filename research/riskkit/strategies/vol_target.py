"""Volatility targeting: hold less when recent volatility is high.

Moreira & Muir (2017) scale exposure by 1 / last month's realized variance and find higher Sharpe ratios
for the market and most factors, because volatility is predictable but returns don't rise to match it.
Here exposure = target_vol / realized_vol (the common volatility version, not variance), capped at
`max_exposure`. The cap defaults to 1.0 because the accounts are long-only IRAs; the paper levers up in
calm months, which this version can't.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from ..base import PaperRef, Strategy
from ..registry import register

TD_YEAR = 252


@register
@dataclass
class VolTarget(Strategy):
    name = "vol_target"
    paper = PaperRef(
        key="moreira_muir_2017",
        title="Volatility-Managed Portfolios",
        authors="Alan Moreira, Tyler Muir",
        year=2017,
        venue="Journal of Finance 72(4)",
        url="https://doi.org/10.1111/jofi.12513",
        finding="Scaling exposure by inverse past variance raises Sharpe ratios for the market and most "
                "factors; alphas are large and survive costs at moderate leverage.",
    )
    lookback: int = 21              # one month of daily returns, as in the paper
    target_vol: float | None = None  # annualized; None = the basket's own long-run volatility so far

    def warmup(self) -> int:
        return self.lookback + 1

    def exposure(self, prices: pd.DataFrame, nav: pd.Series) -> float:
        basket = prices.pct_change().mean(axis=1, skipna=True).dropna()   # equal-weight basket
        recent = basket.iloc[-self.lookback:].std() * math.sqrt(TD_YEAR)
        target = self.target_vol if self.target_vol is not None else basket.std() * math.sqrt(TD_YEAR)
        if not recent or math.isnan(recent) or math.isnan(target):
            return 1.0
        return self.clip(target / recent)
