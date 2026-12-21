"""Drawdown control: never let the portfolio fall more than a set share from its peak.

Grossman & Zhou (1993) show the optimal policy under a "never lose more than (1 - alpha) of the peak"
constraint invests in the risky asset in proportion to the cushion above the floor alpha * peak.
Here exposure = multiplier * (nav - floor) / nav, capped. The multiplier in the paper comes from the
investor's risk aversion and the asset's Sharpe ratio; the default of 4 is our choice so that the book is
fully invested at a new peak when max_drawdown is 25%, not a value from the paper.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..base import PaperRef, Strategy
from ..registry import register


@register
@dataclass
class DrawdownControl(Strategy):
    name = "drawdown_control"
    paper = PaperRef(
        key="grossman_zhou_1993",
        title="Optimal Investment Strategies for Controlling Drawdowns",
        authors="Sanford J. Grossman, Zhongquan Zhou",
        year=1993,
        venue="Mathematical Finance 3(3)",
        url="https://doi.org/10.1111/j.1467-9965.1993.tb00044.x",
        finding="With a floor at a fixed share of the running peak, the optimal risky share is proportional "
                "to the cushion above the floor, so exposure falls to zero as the floor is approached.",
    )
    max_drawdown: float = 0.25
    multiplier: float = 4.0

    def exposure(self, prices: pd.DataFrame, nav: pd.Series) -> float:
        if nav is None or nav.empty:
            return self.clip(1.0)
        w, peak = float(nav.iloc[-1]), float(nav.max())
        floor = (1 - self.max_drawdown) * peak
        return self.clip(self.multiplier * (w - floor) / w)
