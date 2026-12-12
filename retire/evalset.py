"""A larger test set for comparing prompt versions: every big move in the price history, not just live alerts.

`retire evalset` writes a separate database (default data/eval.db) so test cases never reach the real
alert log or the monthly recap. Run decide/backtest against it with `retire --db data/eval.db ...`.

Limits, by design:
- No news: historical headlines aren't stored, so these cases test base rates and market backdrop only.
- Hindsight: the models may remember how these stocks moved. Use the set to compare prompt versions
  side by side, not as proof that a model can predict.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from . import analytics, db
from .config import DB_PATH, Settings


def build(settings: Settings, out: Path, start: str = "2025-03-01", horizon: int = 20,
          limit: int | None = None) -> dict:
    src = sqlite3.connect(DB_PATH)
    rows = src.execute("SELECT symbol, date, close FROM prices").fetchall()
    src.close()
    closes = pd.DataFrame(rows, columns=["symbol", "date", "close"]).pivot(index="date", columns="symbol", values="close")
    closes.index = pd.to_datetime(closes.index)
    closes = closes.sort_index()

    out = Path(out).resolve()
    live = {Path(DB_PATH).resolve(), Path(db.DB_PATH).resolve()}
    if out in live:
        raise ValueError(f"refusing to overwrite the live database {out}; pick another --out")
    # Build into a temporary file and swap it in at the end, so a failed build leaves the old one intact.
    tmp = out.with_name(out.name + ".building")
    if tmp.exists():
        tmp.unlink()
    prev_db = db.DB_PATH
    db.DB_PATH = tmp
    try:
        info = _fill(settings, closes, rows, start, horizon, limit)
    finally:
        db.DB_PATH = prev_db
    tmp.replace(out)
    return {"path": str(out)} | info


def _fill(settings: Settings, closes: pd.DataFrame, rows: list, start: str, horizon: int,
          limit: int | None) -> dict:
    d = settings.detector
    events = []
    for t in settings.tickers:
        b = settings.benchmark(t)
        flagged = analytics.big_move_days(closes, t, b, z_threshold=d["z_threshold"],
                                          min_abs_move_pct=d["min_abs_move_pct"],
                                          vol_lookback_days=d["vol_lookback_days"],
                                          beta_lookback_days=d["beta_lookback_days"])
        px = closes[t].dropna()
        for day, r in flagged.loc[pd.Timestamp(start):].iterrows():
            if px.index.get_loc(day) + horizon >= len(px):   # need a full horizon to score it
                continue
            events.append((day, t, r))
    events.sort(key=lambda e: e[0])
    if limit and len(events) > limit:
        step = len(events) / limit                            # spread evenly over time
        events = [events[int(i * step)] for i in range(limit)]

    with db.connect() as conn:
        db.save_prices(conn, [(s, dt, c) for s, dt, c in rows])
        # Closes only: every test case "fires" at 3:45 PM ET (close-to-close move), so the backtest sells at
        # that day's close. Marked historical: no news, and no cost-basis figure in the prompt.
        db.save_ohlc(conn, [(s, dt, c, c, c, c, c, None) for s, dt, c in rows])
        for day, t, r in events:
            aid = db.save_alert(conn, day.strftime("%Y-%m-%d"), t, round(r["raw_pct"], 2),
                                round(r["abnormal_pct"], 2), round(r["z"], 2), True, {"historical": True})
            at = pd.Timestamp(f"{day:%Y-%m-%d} 15:45", tz=settings.tz).tz_convert("UTC")
            conn.execute("UPDATE alerts SET created_at = ? WHERE id = ?", (at.isoformat(), aid))
    up = sum(1 for e in events if e[2]["raw_pct"] > 0)
    return {"cases": len(events), "up": up, "down": len(events) - up,
            "first": events[0][0].strftime("%Y-%m-%d") if events else None,
            "last": events[-1][0].strftime("%Y-%m-%d") if events else None}
