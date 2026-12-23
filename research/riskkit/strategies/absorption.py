"""Absorption ratio: cut exposure when a few common factors start to drive all the holdings.

Kritzman, Li, Page & Rigobon (2011) define the absorption ratio as the share of total variance explained by
the top fifth of principal components. When it jumps (its 15-day average is more than one standard deviation
above its 1-year average) markets are fragile, and most large drawdowns followed such spikes. The paper moves
to a defensive mix after a spike; this long-only version holds `risk_off_exposure` until the shift falls back.
The paper estimates on 500 days with a 250-day half-life; those are the defaults here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..base import PaperRef, Strategy
from ..registry import register


def absorption_ratio(returns: np.ndarray, half_life: int, share: float = 0.2) -> float:
    n = returns.shape[1]
    w = 0.5 ** (np.arange(len(returns))[::-1] / half_life)
    w /= w.sum()
    x = returns - (w[:, None] * returns).sum(axis=0)
    cov = (w[:, None] * x).T @ x
    eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
    k = max(1, round(n * share))
    return float(eig[:k].sum() / eig.sum()) if eig.sum() > 0 else float("nan")


@register
@dataclass
class Absorption(Strategy):
    name = "absorption"
    paper = PaperRef(
        key="kritzman_absorption2011",
        title="Principal Components as a Measure of Systemic Risk",
        authors="Mark Kritzman, Yuanzhen Li, Sebastien Page, Roberto Rigobon",
        year=2011,
        venue="Journal of Portfolio Management 37(4)",
        url="https://doi.org/10.3905/jpm.2011.37.4.112",
        finding="Spikes in the absorption ratio preceded most large US stock drawdowns, and de-risking after a "
                "one-standard-deviation spike improved returns and cut drawdowns.",
    )
    window: int = 500
    half_life: int = 250
    short: int = 15
    long: int = 252
    spike: float = 1.0
    risk_off_exposure: float = 0.5
    _ar: dict = field(default_factory=dict, repr=False, compare=False)

    def warmup(self) -> int:
        return self.window + self.long + 1

    def exposure(self, prices: pd.DataFrame, nav: pd.Series) -> float:
        rets = prices.pct_change().iloc[1:]
        rets = rets.loc[:, rets.iloc[-(self.window + self.long):].notna().all()]
        if rets.shape[1] < 2 or len(rets) < self.window + self.long:
            return 1.0
        vals, idx = rets.to_numpy(), rets.index
        cols = tuple(rets.columns)
        ar = []
        for i in range(len(rets) - self.long, len(rets)):
            key = (idx[i], cols)                      # AR on day i uses only days up to i
            if key not in self._ar:
                self._ar[key] = absorption_ratio(vals[i - self.window + 1:i + 1], self.half_life)
            ar.append(self._ar[key])
        ar = pd.Series(ar)
        shift = (ar.iloc[-self.short:].mean() - ar.mean()) / ar.std() if ar.std() > 0 else 0.0
        return self.risk_off_exposure if shift > self.spike else 1.0
