"""Financial turbulence: cut exposure when the holdings move together in an unusual way.

Kritzman & Li (2010) measure turbulence as the Mahalanobis distance of today's returns from their historical
mean, given the historical covariance. It catches both extreme moves and unusual combinations of moves
(normally unrelated stocks falling together). Turbulent periods persist, and risk-adjusted returns are much
worse during them. Here exposure drops to `risk_off_exposure` when the average turbulence over the last
`smooth` days is above the `threshold` quantile of its last `history` days. The paper uses a 75th-percentile cut;
the 21-day smoothing, 3-year history and 0.5 exposure are our choices. With a 1-year covariance window the flag
fires at the start of a stress period and fades as the window absorbs the new behaviour; a longer `window`
keeps it on longer but needs more history.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..base import PaperRef, Strategy
from ..registry import register


def turbulence_on(hist: np.ndarray, today: np.ndarray) -> float:
    """Turbulence of one day's returns against the window of days before it, divided by the number of
    holdings so values compare across book sizes."""
    mu = hist.mean(axis=0)
    cov = np.cov(hist, rowvar=False)
    d = today - mu
    return float(d @ np.linalg.pinv(cov) @ d) / hist.shape[1]


@register
@dataclass
class Turbulence(Strategy):
    name = "turbulence"
    paper = PaperRef(
        key="kritzman_li2010",
        title="Skulls, Financial Turbulence, and Risk Management",
        authors="Mark Kritzman, Yuanzhen Li",
        year=2010,
        venue="Financial Analysts Journal 66(5)",
        url="https://doi.org/10.2469/faj.v66.n5.3",
        finding="Turbulence (Mahalanobis distance of returns) persists, and returns are worse and risk higher "
                "during turbulent periods, so scaling down when it is high improves risk-adjusted results.",
    )
    window: int = 252              # covariance estimation window
    smooth: int = 21
    threshold: float = 0.75
    risk_off_exposure: float = 0.5
    history: int = 756             # days of turbulence the threshold is taken from (3 years)
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def warmup(self) -> int:
        return self.window + self.history + 1

    def exposure(self, prices: pd.DataFrame, nav: pd.Series) -> float:
        rets = prices.pct_change().iloc[1:]
        need = self.window + self.history
        rets = rets.loc[:, rets.iloc[-need:].notna().all()]
        if rets.shape[1] < 2 or len(rets) < need:
            return 1.0
        vals, idx, cols = rets.to_numpy(), rets.index, tuple(rets.columns)
        turb = []
        for i in range(len(rets) - self.history, len(rets)):
            key = (idx[i], cols)                     # day i is measured only against the days before it
            if key not in self._cache:
                self._cache[key] = turbulence_on(vals[i - self.window:i], vals[i])
            turb.append(self._cache[key])
        avg = pd.Series(turb).rolling(self.smooth).mean().dropna()
        cut = avg.iloc[:-1].quantile(self.threshold)
        return self.risk_off_exposure if avg.iloc[-1] > cut else 1.0
