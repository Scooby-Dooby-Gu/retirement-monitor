"""The one interface every strategy implements.

A strategy answers a single question: given prices up to and including day t, what fraction of each
holding's base weight should we keep (an *exposure* between 0 and `max_exposure`)? 1.0 = hold it all,
0.5 = hold half, 0 = all cash. The harness turns exposures into trades, costs and returns, so a strategy
never touches money, dates of execution or cash rates.

The harness only ever passes history up to t, and tests/test_contract.py checks every registered strategy
for lookahead by changing future prices and confirming today's answer doesn't move.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

import pandas as pd


@dataclass(frozen=True)
class PaperRef:
    """Where a strategy comes from. `key` matches an entry in papers/index.yaml."""
    key: str
    title: str
    authors: str
    year: int
    url: str                      # DOI or SSRN link (the PDF itself is not committed)
    finding: str                  # one line: what the paper found, in its own terms
    venue: str = ""               # journal or "working paper"


@dataclass
class Strategy(ABC):
    """Subclass, set `name` and `paper`, implement `exposure`. Parameters are dataclass fields with the
    paper's defaults, so `Cls()` reproduces the paper and `Cls(lookback=...)` is a variant."""
    name: ClassVar[str]
    paper: ClassVar[PaperRef]
    # "portfolio": one exposure for the whole book (returns a float).
    # "asset": one exposure per column (returns a Series indexed like prices.columns).
    scope: ClassVar[str] = "portfolio"
    max_exposure: float = field(default=1.0)

    @abstractmethod
    def exposure(self, prices: pd.DataFrame, nav: pd.Series) -> float | pd.Series:
        """prices: date x symbol closes up to and including today. nav: the strategy's own portfolio
        value up to today's close, before today's trade (for drawdown-aware rules)."""

    def warmup(self) -> int:
        """Trading days of history needed before the first answer. Before that the harness holds 1.0."""
        return 0

    def clip(self, x):
        if isinstance(x, pd.Series):
            return x.clip(lower=0.0, upper=self.max_exposure).fillna(1.0)
        return float(min(max(x, 0.0), self.max_exposure))
