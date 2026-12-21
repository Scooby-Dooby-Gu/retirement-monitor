"""Performance numbers, all from a daily NAV series."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TD_YEAR = 252


def summarize(nav: pd.Series, rf_annual: float = 0.0, exposure: pd.Series | None = None,
              turnover: float = 0.0) -> dict:
    r = nav.pct_change().dropna()
    years = len(r) / TD_YEAR
    total = float(nav.iloc[-1] / nav.iloc[0] - 1)
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else float("nan")
    vol = float(r.std() * math.sqrt(TD_YEAR))
    dd = nav / nav.cummax() - 1
    worst = float(dd.min())
    q = r.quantile(0.05)
    return {
        "cagr_pct": cagr * 100,
        "vol_pct": vol * 100,
        "sharpe": (cagr - rf_annual) / vol if vol else float("nan"),
        "max_drawdown_pct": worst * 100,
        "calmar": cagr / abs(worst) if worst else float("nan"),
        "cvar95_daily_pct": float(r[r <= q].mean() * 100),     # average of the worst 5% of days
        "avg_exposure_pct": float(exposure.mean() * 100) if exposure is not None else 100.0,
        "turnover_per_year_pct": turnover / years * 100 if years else float("nan"),
    }


def block_bootstrap_diff(a: pd.Series, b: pd.Series, stat, block: int = 21, n: int = 1000, seed: int = 0) -> dict:
    """Is strategy a's edge over b real? Resamples aligned daily returns in blocks (keeps volatility
    clusters) and reports how often the difference in `stat` (a function of a return series) is above 0."""
    df = pd.concat([a, b], axis=1).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    T = len(df)
    diffs = []
    for _ in range(n):
        starts = rng.integers(0, T - block, size=T // block + 1)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:T]
        s = df[idx]
        diffs.append(stat(s[:, 0]) - stat(s[:, 1]))
    diffs = np.array(diffs)
    return {"mean_diff": float(diffs.mean()), "p_above_zero": float((diffs > 0).mean()),
            "ci95": (float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)))}


def sharpe_of(returns: np.ndarray) -> float:
    sd = returns.std()
    return float(returns.mean() / sd * math.sqrt(TD_YEAR)) if sd else 0.0


def max_dd_of(returns: np.ndarray) -> float:
    nav = np.cumprod(1 + returns)
    return float((nav / np.maximum.accumulate(nav) - 1).min())
