"""A larger test set for comparing prompt versions: every big move in the price history, not just live alerts.

`retire evalset` writes a separate database (default data/eval.db) so test cases never reach the real
alert log or the monthly recap. Run decide/backtest against it with `retire --db data/eval.db ...`.

`retire --db data/evalset.db evalset-news` then adds the news that was out at each alert (3:45 PM ET): Finnhub
company headlines (the free plan keeps about a year, so older cases have none) and SEC 8-K/6-K filings accepted
before then, triaged by the same model as live alerts. A case live alerts would hold back (triage.should_suppress) is kept but
marked sent = 0, as a live alert would be. `retire --db data/evalset.db evalset-key` writes the answer key
(data/evalset/cases.csv): each case's later returns, and a dev/test split by date.

Limits, by design:
- News: none before about a year ago (Finnhub's limit), and no Google News (it keeps no history).
- Hindsight: the models may remember how these stocks moved. Use the set to compare prompt versions
  side by side, not as proof that a model can predict.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import pandas as pd

from . import db, detector, triage
from .config import DB_PATH, Settings

log = logging.getLogger(__name__)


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
        px = closes[t].dropna()
        for day, r in flagged_days(closes, t, b, d, start).iterrows():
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


def flagged_days(closes: pd.DataFrame, ticker: str, benchmark: str, d: dict, start: str) -> pd.DataFrame:
    """Every day from `start` the live detector would have flagged: detector.analyze on the closes up to that day,
    so the math is the live check's exactly (no look-ahead)."""
    pair = closes[[ticker, benchmark]].dropna()
    rows = {}
    for i in range(int(pair.index.searchsorted(pd.Timestamp(start))), len(pair)):
        m = detector.analyze(pair.iloc[: i + 1], ticker, benchmark, z_threshold=d["z_threshold"],
                             min_abs_move_pct=d["min_abs_move_pct"], vol_lookback_days=d["vol_lookback_days"],
                             beta_lookback_days=d["beta_lookback_days"])
        if m and m.flagged:
            rows[pair.index[i]] = m.to_dict()
    return pd.DataFrame.from_dict(rows, orient="index")


def _closes() -> pd.DataFrame:
    with db.connect() as conn:
        rows = conn.execute("SELECT symbol, date, close FROM prices").fetchall()
    closes = pd.DataFrame([tuple(r) for r in rows], columns=["symbol", "date", "close"]) \
        .pivot(index="date", columns="symbol", values="close")
    closes.index = pd.to_datetime(closes.index)
    return closes.sort_index()


def add_news(settings: Settings, redo: bool = False, limit: int | None = None) -> dict:
    """News known at each alert's time (3:45 PM ET), triaged by the local model; run on a test database (--db).
    Returns counts. Cases already done are skipped unless `redo`."""
    import time
    from datetime import datetime

    closes = _closes()
    d = settings.detector
    out = {"cases": 0, "with_news": 0, "suppressed": 0, "triage_failed": 0}
    with db.connect() as conn:
        alerts = conn.execute("SELECT * FROM alerts ORDER BY date").fetchall()
    for a in alerts:
        tri = json.loads(a["triage"]) if a["triage"] else {}
        if tri.get("news_as_of") and not redo:
            continue
        if limit is not None and out["cases"] >= limit:
            break
        b = settings.benchmark(a["ticker"])
        upto = closes.loc[:pd.Timestamp(a["date"]), [a["ticker"], b]]
        move = detector.analyze(upto, a["ticker"], b, z_threshold=d["z_threshold"],
                                min_abs_move_pct=d["min_abs_move_pct"], vol_lookback_days=d["vol_lookback_days"],
                                beta_lookback_days=d["beta_lookback_days"])
        as_of = datetime.fromisoformat(a["created_at"])          # 3:45 PM ET on the alert day, in UTC
        res = triage.triage(move, settings.name(a["ticker"]), settings.llm, settings.triage, as_of=as_of, closes=upto)
        res.pop("steps", None)                                    # for traces only; it repeats the article text
        res |= {"historical": True, "news_as_of": as_of.isoformat()}
        sent = not triage.should_suppress(res, settings, move)
        with db.connect() as conn:
            conn.execute("UPDATE alerts SET triage = ?, sent = ? WHERE id = ?", (json.dumps(res), int(sent), a["id"]))
        out["cases"] += 1
        out["with_news"] += bool(res["items"])
        out["suppressed"] += not sent
        out["triage_failed"] += bool(res.get("error"))
        log.info("#%s %s %s: %s items, %s%s", a["id"], a["date"], a["ticker"], len(res["items"]),
                 ((res.get("llm") or {}).get("catalyst_type") or res.get("error")), "" if sent else " (suppressed)")
        time.sleep(1.1)                                           # Finnhub free plan: 60 calls a minute
    return out


TEST_SHARE = 1 / 3   # the newest third of cases is held out as the test split


def answer_key(settings: Settings, path: Path, horizons=(1, 5, 20)) -> dict:
    """One row per case: the move, the news the triage saw, and what the stock (and the stock vs the S&P 500) did
    over each horizon from the alert-day close. Split by date: dev (older) and test (the newest third)."""
    import csv

    closes = _closes()
    with db.connect() as conn:
        alerts = conn.execute("SELECT * FROM alerts ORDER BY date, id").fetchall()
    cut = alerts[int(len(alerts) * (1 - TEST_SHARE))]["date"] if alerts else None
    rows = []
    for a in alerts:
        tri = json.loads(a["triage"]) if a["triage"] else {}
        t = tri.get("llm") or {}
        px, spy = closes[a["ticker"]].dropna(), closes["SPY"].dropna()
        i, j = px.index.get_loc(pd.Timestamp(a["date"])), spy.index.get_loc(pd.Timestamp(a["date"]))
        r = {"alert_id": a["id"], "date": a["date"], "ticker": a["ticker"], "move_pct": round(a["raw_pct"], 2),
             "z": round(a["z"], 2), "split": "test" if a["date"] >= cut else "dev",
             "news_items": len(tri.get("items") or []) if tri.get("news_as_of") else None,
             "catalyst": t.get("catalyst_type"), "company_specific": t.get("company_specific"),
             "confidence": t.get("confidence"), "live_would_review": bool(a["sent"])}
        for h in horizons:
            if i + h < len(px) and j + h < len(spy):
                s_ret = px.iloc[i + h] / px.iloc[i] - 1
                m_ret = spy.iloc[j + h] / spy.iloc[j] - 1
                r |= {f"stock_{h}d_pct": round(s_ret * 100, 2), f"vs_spy_{h}d_pct": round((s_ret - m_ret) * 100, 2),
                      f"lower_{h}d": int(s_ret < 0), f"lagged_spy_{h}d": int(s_ret < m_ret)}
        rows.append(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    dev = [r for r in rows if r["split"] == "dev"]
    return {"path": str(path), "cases": len(rows), "dev": len(dev), "test": len(rows) - len(dev), "test_from": cut,
            "with_news": sum(1 for r in rows if r["news_items"]),
            "live_would_review": sum(r["live_would_review"] for r in rows),
            "lower_20d_share": round(sum(r.get("lower_20d", 0) for r in rows) / max(1, len(rows)), 2)}
