"""Performance of one of the lead trader's baskets (default "phase3"): equal weight, bought at the entry-day close and held.
Adjusted closes from Yahoo. Writes data/lead/<basket>_index.csv."""
from __future__ import annotations

import pandas as pd

from . import LEAD_DIR, book

BENCH = ["IGV", "QQQ", "SPY"]


def basket_perf(name: str = "phase3") -> dict:
    import yfinance as yf

    b = book.load()["baskets"][name]
    names, entry = list(b["names"]), str(b["entry"])
    px = yf.download(names + BENCH, start=(pd.Timestamp(entry) - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                     auto_adjust=True, progress=False)["Close"].dropna(how="all").loc[entry:]
    rel = px / px.iloc[0]
    idx = pd.concat([rel[names].mean(axis=1).rename(name), rel[BENCH]], axis=1)
    dd = idx[name] / idx[name].cummax() - 1
    idx.to_csv(LEAD_DIR / f"{name}_index.csv")
    return {
        "as_of": px.index[-1].strftime("%Y-%m-%d"), "entry": entry,
        "total_return_pct": ((idx.iloc[-1] - 1) * 100).round(1).to_dict(),
        "peak": {"date": idx[name].idxmax().strftime("%Y-%m-%d"), "pct": round((idx[name].max() - 1) * 100, 1)},
        "max_drawdown": {"date": dd.idxmin().strftime("%Y-%m-%d"), "pct": round(dd.min() * 100, 1)},
        "vol_ann_pct": (idx.pct_change().std() * 252 ** 0.5 * 100).round(1).to_dict(),
        "by_name_pct": ((rel[names].iloc[-1] - 1) * 100).round(1).sort_values().to_dict(),
    }
