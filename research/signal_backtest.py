"""Do two trend readings from the papers hold on our own stocks? Research only: it checks the evidence behind the
trend_strength tool (retire/signals.py) before the agent is told to lean on it.

1. Trend strength (Lemperiere et al. 2014, "Two centuries of trend following"): at each month-end,
   s = (close - EMA of past closes) / EMA of absolute monthly changes, with a 5-month decay. The paper finds next
   month's move rises with s but flattens ("saturates") for large |s|. Checked: average next-month return by
   bucket of s, and the payoff of trading the sign of s.
2. Turning points (Wood, Roberts & Zohren 2021, "Slow momentum with fast reversion"): a 12-month trend rule makes
   its bad bets right after the trend turns. Proxy: the 1-month and 12-month returns disagree in sign. Checked:
   the 12-month rule's next-month payoff when they agree vs when they disagree.

Monthly closes, pooled over names. Months overlap across names, so the t-stats are optimistic.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

from retire.signals import strength
from research.trend_alt import ETF_UNIVERSE, load_closes


def frame(closes: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        m = closes[t].dropna().resample("ME").last().dropna()
        if len(m) < 24:
            continue
        d = pd.DataFrame({"s": strength(m), "r1": m.pct_change(), "r12": m.pct_change(12),
                          "next": m.pct_change().shift(-1)})
        d["ticker"] = t
        rows.append(d.iloc[13:-1].dropna())
    return pd.concat(rows)


def tstat(x: pd.Series) -> float:
    return float(x.mean() / (x.std() / math.sqrt(len(x)))) if len(x) > 2 else float("nan")


def report(d: pd.DataFrame) -> dict:
    d = d.copy()
    d["bucket"] = pd.cut(d["s"], [-np.inf, -2, -1, 0, 1, 2, np.inf])
    by = d.groupby("bucket", observed=True)["next"].agg(["count", "mean"])
    by["mean"] *= 100
    pay_s = np.sign(d["s"]) * d["next"]
    pay12 = np.sign(d["r12"]) * d["next"]
    agree = np.sign(d["r1"]) == np.sign(d["r12"])
    return {"buckets": by.round(2),
            "sign_s_payoff_pct": round(pay_s.mean() * 100, 2), "sign_s_t": round(tstat(pay_s), 2),
            "tsmom12_agree_pct": round(pay12[agree].mean() * 100, 2), "agree_t": round(tstat(pay12[agree]), 2),
            "tsmom12_disagree_pct": round(pay12[~agree].mean() * 100, 2), "disagree_t": round(tstat(pay12[~agree]), 2),
            "share_disagree_pct": round((~agree).mean() * 100, 1), "obs": len(d)}


def main(argv=None):
    from retire.config import load_settings
    from retire.portfolio import combined_holdings
    p = argparse.ArgumentParser(prog="python -m research.signal_backtest", description=__doc__.split("\n")[0])
    p.add_argument("--db", help="price database, e.g. data/trend_2000.db")
    p.add_argument("--universe", choices=["holdings", "etfs"], default="holdings")
    a = p.parse_args(argv)
    if a.db:
        from pathlib import Path
        from retire import db
        db.DB_PATH = Path(a.db).resolve()
    closes = load_closes()
    tickers = [t for t in (ETF_UNIVERSE if a.universe == "etfs" else combined_holdings(load_settings())) if t in closes]
    r = report(frame(closes, tickers))
    print(f"== {a.universe}: {r.pop('obs')} name-months ==")
    print("next-month return by trend strength s:")
    print(r.pop("buckets").to_string())
    for k, v in r.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
