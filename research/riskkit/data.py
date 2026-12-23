"""Price loaders. The main source is the retirement monitor's own SQLite database (retire.db), so every
strategy is tested on the same prices the live alerts use. Nothing here downloads data."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


def load_retire_db(path: str | Path, symbols: list[str] | None = None) -> pd.DataFrame:
    """Daily closes as a date x symbol frame from the monitor's database.
    Uses the `ohlc` table (adj_close, falling back to close: dividend-adjusted where Yahoo gave it), and
    fills symbols that have no OHLC bars from the older `prices` table."""
    con = sqlite3.connect(f"file:{Path(path)}?mode=ro", uri=True)   # read-only: never touch the live DB
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        frames = []
        if "ohlc" in tables:
            frames.append(pd.read_sql("SELECT symbol, date, COALESCE(adj_close, close) AS px FROM ohlc", con))
        if "prices" in tables:
            frames.append(pd.read_sql("SELECT symbol, date, close AS px FROM prices", con))
    finally:
        con.close()
    if not frames:
        raise ValueError(f"{path} has neither an ohlc nor a prices table")
    long = pd.concat(frames).drop_duplicates(["symbol", "date"], keep="first")   # ohlc wins
    wide = long.pivot(index="date", columns="symbol", values="px")
    wide.index = pd.to_datetime(wide.index)
    wide = wide.sort_index()
    return wide[symbols] if symbols else wide


def load_csv(path: str | Path) -> pd.DataFrame:
    """A wide CSV: first column dates, one column of closes per symbol."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.sort_index()


def synthetic(n_days: int = 1500, symbols: int = 4, seed: int = 0, crash_at: int | None = None) -> pd.DataFrame:
    """Random-walk prices with volatility clustering, for tests. `crash_at` adds a 30% fall over 20 days."""
    rng = np.random.default_rng(seed)
    vol = np.empty(n_days)
    v = 0.01
    for i in range(n_days):
        v = 0.0002 + 0.9 * v + 0.08 * abs(rng.normal(0, 0.01))
        vol[i] = v
    common = rng.normal(0.0004, 1, n_days) * vol
    rets = common[:, None] + rng.normal(0, 0.008, (n_days, symbols))
    if crash_at is not None:
        rets[crash_at:crash_at + 20] -= 0.017
    idx = pd.bdate_range("2010-01-01", periods=n_days)
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=[f"S{i}" for i in range(symbols)])
