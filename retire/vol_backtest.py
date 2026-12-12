"""Which volatility estimate should inverse-volatility sizing use? Research only: nothing here changes live sizing.

Three estimators, each from a paper in the library (retire/papers.yaml):

  std252      the current one: equal-weight standard deviation of the last 252 daily returns
  ewma20      exponentially weighted, 20-day half-life, zero mean (Harvey et al. 2018, "The impact of volatility
              targeting"; their default for equities)
  down252     downside semi-deviation of the last 252 daily returns: only negative days count, zero mean,
              scaled by sqrt(2) so it is on the same scale as total vol (Wang & Yan 2021, "Downside risk and the
              performance of volatility-managed portfolios"; they use one month of days)
  down21      the same over the last 21 days, falling back to 42 days when fewer than 3 days were negative
              (the paper's own rule)

Two uses, each long-only with no leverage, rebalanced at each month's last close and traded the next day:

  cross-sectional  weights proportional to 1 / vol across the holdings (what sizing.inverse_volatility does)
  time-series      equal weights, the whole sleeve scaled by min(1, target / portfolio vol); the rest in T-bills
                   (the volatility-managed portfolio of Moreira & Muir 2017, capped at 1 as in their table 3)
  relative         the same, but the target is the sleeve's own trailing 252-day vol, so it only sells when
                   short-term vol is above its own past year (no fixed target to choose)

Out of sample by construction: every weight uses only returns up to that month-end. The target vol is fixed
in advance (the long-run vol of the equal-weight sleeve is NOT used; that would look ahead).
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

from . import db  # noqa: F401
from .trend_alt import ETF_UNIVERSE, TD_YEAR, cash_returns, load_closes, stats

ESTIMATORS = ["std252", "ewma20", "down252", "down21"]
COST_BPS = 5.0          # one-way trading cost per unit of turnover
TARGET_VOL = 0.15       # time-series version: annual vol target, set before looking at results
MIN_DAYS = 252


def estimate(rets: pd.DataFrame, how: str) -> pd.Series:
    """Annualised vol of each column from the daily returns given (most recent last)."""
    if how == "std252":
        return rets.tail(252).std() * math.sqrt(TD_YEAR)
    if how == "ewma20":
        return np.sqrt((rets ** 2).ewm(halflife=20).mean().iloc[-1] * TD_YEAR)
    if how == "down252":
        r = rets.tail(252)
        return np.sqrt((np.minimum(r, 0) ** 2).mean() * 2 * TD_YEAR)
    if how == "down21":
        out = {}
        for c in rets.columns:
            r = rets[c].dropna()
            win = r.tail(21) if (r.tail(21) < 0).sum() >= 3 else r.tail(42)
            out[c] = math.sqrt((np.minimum(win, 0) ** 2).mean() * 2 * TD_YEAR)
        return pd.Series(out)
    raise ValueError(how)


def simulate(closes: pd.DataFrame, tickers: list[str], use: str, how: str | None, start: str,
             end: str | None = None, rf_annual: float = 0.03) -> dict:
    px = closes[tickers].ffill()
    rets = px.pct_change()
    cash = cash_returns(closes, rf_annual)
    days = px.loc[start:end].index
    month_end = set(pd.Series(days, index=days).groupby(days.to_period("M")).max())
    w = pd.Series(0.0, index=tickers)
    nav, navs, invested, turnover = 1.0, [], [], 0.0
    for i, t in enumerate(days):
        if i:
            r = rets.loc[t].reindex(tickers).fillna(0)
            nav *= 1 + float((w * r).sum()) + (1 - w.sum()) * float(cash.loc[t])
            w = w * (1 + r) / (1 + float((w * r).sum()) + (1 - w.sum()) * float(cash.loc[t]))
        navs.append(nav)
        invested.append(float(w.sum()))
        if t not in month_end:
            continue
        hist = rets.loc[:t].tail(MIN_DAYS)
        live = [c for c in tickers if hist[c].notna().sum() >= MIN_DAYS * 0.95]
        if not live:
            continue
        new = pd.Series(0.0, index=tickers)
        if use == "equal" or how is None:
            new[live] = 1 / len(live)
        elif use == "cross":
            v = estimate(hist[live].fillna(0), how)
            inv = 1 / v[v > 0]
            new[inv.index] = inv / inv.sum()
        else:   # time series
            ew = hist[live].fillna(0).mean(axis=1).to_frame("p")
            v = float(estimate(ew, how).iloc[0])
            target = TARGET_VOL if use == "ts" else float(estimate(ew, "std252").iloc[0])
            new[live] = min(1.0, target / v) / len(live) if v > 0 else 1 / len(live)
        trade = float((new - w).abs().sum())
        turnover += trade
        nav *= 1 - trade * COST_BPS / 1e4
        navs[-1] = nav
        w = new
    s = pd.Series(navs, index=days)
    return stats(s, invested, turnover, 0, cash.loc[days]) | {"nav": s}


RUNS = [("equal", "equal", None)] + [(f"cross_{h}", "cross", h) for h in ESTIMATORS] + \
       [(f"ts_{h}", "ts", h) for h in ESTIMATORS] + [(f"rel_{h}", "rel", h) for h in ["ewma20", "down21"]]


def run(closes, tickers, start, end) -> pd.DataFrame:
    rows, navs = [], {}
    for name, use, how in RUNS:
        res = simulate(closes, tickers, use, how, start, end)
        navs[name] = res.pop("nav")
        rows.append({"method": name} | res)
    out = pd.DataFrame(rows).set_index("method").drop(columns=["trades_yr"])
    out.attrs["navs"] = pd.DataFrame(navs)
    return out


PERIODS = [("2007-10-10", "2009-12-31", "GFC"), ("2020-01-02", "2020-12-31", "COVID"),
           ("2021-01-04", "2022-12-30", "2022 bear"), ("2023-01-03", None, "2023-26")]


def main(argv=None):
    from .config import OUT_DIR, load_settings
    from .portfolio import combined_holdings
    p = argparse.ArgumentParser(prog="python -m retire.vol_backtest", description=__doc__.split("\n")[0])
    p.add_argument("--db", help="price database, e.g. data/trend_2000.db for history from 2000")
    p.add_argument("--start", default="2001-01-02")
    p.add_argument("--end")
    p.add_argument("--universe", choices=["holdings", "etfs"], default="holdings")
    p.add_argument("--periods", action="store_true")
    a = p.parse_args(argv)
    if a.db:
        from pathlib import Path
        from . import db
        db.DB_PATH = Path(a.db).resolve()
    closes = load_closes()
    tickers = [t for t in (ETF_UNIVERSE if a.universe == "etfs" else combined_holdings(load_settings())) if t in closes]
    pd.set_option("display.width", 220)
    outdir = OUT_DIR / "trend"
    outdir.mkdir(parents=True, exist_ok=True)
    for s, e, label in [(a.start, a.end, "full")] + (PERIODS if a.periods else []):
        df = run(closes, tickers, s, e)
        print(f"\n== {label}: {s} to {e or closes.index[-1].date()}, {a.universe}, {len(tickers)} names ==")
        print(df.round(2).to_string())
        if label == "full":
            df.round(3).to_csv(outdir / f"vol_estimators_{a.universe}.csv")


if __name__ == "__main__":
    main()
