"""Score the logged SELL/HOLD decisions against what the stock actually did afterwards.

Execution: an alert that fired before 16:00 ET is assumed sold at that day's close; a later alert at the
next trading day's open. Prices are actual traded prices from the `ohlc` table.

For each decision and horizon h (trading days after the alert day), with forward return
r = close(h) / execution price - 1:
  - correct      SELL and r < 0, or HOLD and r >= 0
  - value added  versus simply holding: SELL avoids -r x position value; HOLD adds 0. A SELL on a stock the
                 same model already sold within the last PRIMARY trading days adds 0 (nothing left to sell).
  - Brier score  (p_sell - [r < 0])^2, lower is better; rewards calibrated probabilities
The same is scored against the S&P 500 (relative): SELL is right if the stock then lags SPY, and value added
assumes the sale proceeds went into SPY. The relative Brier score uses p_lag_market where the model gave one.
Models are ranked on value added at the primary horizon, using only alerts every model answered and
whose horizon has fully elapsed. "always HOLD" and "always SELL" are shown as baselines.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import pandas as pd

from . import analytics, db
from .config import DATA_DIR, Settings
from .portfolio import combined_holdings

HORIZONS = [1, 5, 20]
BASELINES = ("always HOLD", "always SELL", "sell drops")
PRIMARY = 20



def _fraction(x) -> float:
    """Share of the position a stored decision sells (TRIM rows carry it; older rows don't)."""
    if x["decision"] == "SELL":
        return 1.0
    if x["decision"] == "TRIM":
        f = x["sell_fraction"] if "sell_fraction" in x.keys() else None
        return float(f) if f is not None else 0.5
    return 0.0

def _execution(bars: pd.DataFrame, alert_date: str, created_at: str, tz) -> tuple[pd.Timestamp, float, str] | None:
    d = pd.Timestamp(alert_date)
    created = pd.Timestamp(created_at).tz_convert(tz)
    if created.date() == d.date() and created.hour < 16 and d in bars.index:
        return d, float(bars.loc[d, "close"]), "close"
    later = bars.loc[bars.index > d]
    if later.empty:
        return None
    return later.index[0], float(later.iloc[0]["open"]), "next open"


def evaluate(settings: Settings, horizons: list[int] = HORIZONS) -> list[dict]:
    """One row per (decision, horizon), plus baseline rows. Rows for horizons not yet elapsed are marked."""
    with db.connect() as conn:
        decisions = [dict(r) for r in db.all_decisions(conn)]
        alerts = [dict(r) for r in db.all_alerts(conn)]
    bars = analytics.load_ohlc()
    spy = bars.get("SPY")
    holdings = combined_holdings(settings)
    rows = []
    sold_until: dict[tuple[str, str], pd.Timestamp] = {}   # (model, ticker) -> end of the last sale's window
    for a in alerts:
        b = bars.get(a["ticker"])
        if b is None:
            continue
        ex = _execution(b, a["date"], a["created_at"], settings.tz)
        if ex is None:
            continue
        ex_date, ex_price, ex_how = ex
        d = pd.Timestamp(a["date"])
        after = b.loc[b.index > d]
        position = holdings.get(a["ticker"], {}).get("qty", 0) * ex_price
        calls = [(x["model"], x["decision"], x["p_sell"], x.get("p_lag_market"), x["mode"]) for x in decisions
                 if x["alert_id"] == a["id"] and x["decision"]]
        # How much of the position each call sells: SELL all, HOLD none, TRIM the share its plan sold.
        frac = {x["model"]: _fraction(x) for x in decisions if x["alert_id"] == a["id"] and x["decision"]}
        calls += [("always HOLD", "HOLD", 0.0, 0.0, "baseline"), ("always SELL", "SELL", 1.0, 1.0, "baseline"),
                  # The simple rule both models matched on the first 7 alerts: sell drops, hold jumps.
                  ("sell drops", "SELL" if a["raw_pct"] < 0 else "HOLD", float(a["raw_pct"] < 0),
                   float(a["raw_pct"] < 0), "baseline")]
        spy_ex = None
        if spy is not None and ex_date in spy.index:
            spy_ex = float(spy.loc[ex_date, "close" if ex_how == "close" else "open"])
        d_ts = pd.Timestamp(a["date"])
        repeat = {}
        for model, dec, *_ in calls:
            key = (model, a["ticker"])
            repeat[model] = dec == "SELL" and key in sold_until and d_ts <= sold_until[key]
            if dec == "SELL" and not repeat[model]:
                sold_until[key] = after.index[PRIMARY - 1] if len(after) >= PRIMARY else pd.Timestamp.max
        for h in horizons + ["latest"]:
            if h == "latest":
                if after.empty:
                    continue
                end_date, end_price, done = after.index[-1], float(after.iloc[-1]["close"]), True
            elif len(after) >= h:
                end_date, end_price, done = after.index[h - 1], float(after.iloc[h - 1]["close"]), True
            else:
                end_date, end_price, done = None, None, False
            r = end_price / ex_price - 1 if done else None
            r_spy = None
            if done and spy_ex and end_date in spy.index:
                r_spy = float(spy.loc[end_date, "close"]) / spy_ex - 1
            for model, dec, p, p_lag, mode in calls:
                row = {"alert_id": a["id"], "date": a["date"], "ticker": a["ticker"], "move_pct": a["raw_pct"],
                       "model": model, "mode": mode, "decision": dec, "p_sell": p, "horizon": h,
                       "exec": ex_how, "exec_date": ex_date.strftime("%Y-%m-%d"), "exec_price": round(ex_price, 2),
                       "complete": done, "end_date": end_date.strftime("%Y-%m-%d") if done else None,
                       "fwd_return_pct": round(r * 100, 2) if done else None, "repeat_sell": repeat[model]}
                pos = 0.0 if repeat[model] else position
                f = frac.get(model, 1.0 if dec == "SELL" else 0.0)
                bearish = dec == "SELL" or (dec == "TRIM" and p is not None and p >= 0.5)
                row["sell_fraction"] = f
                if done:
                    fell = r < 0
                    row |= {"correct": bearish == fell,
                            "value_added_usd": round(-r * pos * f, 2),
                            "brier": round((p - float(fell)) ** 2, 4)}
                if done and r_spy is not None:
                    lagged = r - r_spy < 0
                    row |= {"spy_return_pct": round(r_spy * 100, 2), "rel_return_pct": round((r - r_spy) * 100, 2),
                            "correct_rel": bearish == lagged,
                            # Selling into the S&P 500 instead: gain = market return minus stock return.
                            "value_added_rel_usd": round(-(r - r_spy) * pos * f, 2),
                            "brier_rel": round(((p_lag if p_lag is not None else p) - float(lagged)) ** 2, 4)}
                rows.append(row)
    return rows


def summarize(rows: list[dict], horizon, common_only: bool = True, relative: bool = False) -> list[dict]:
    rows = [r for r in rows if r["horizon"] == horizon and r["complete"]]
    if relative:
        rows = [r | {"correct": r["correct_rel"], "value_added_usd": r["value_added_rel_usd"], "brier": r["brier_rel"]}
                for r in rows if "correct_rel" in r]
    models = {r["model"] for r in rows if r["mode"] != "baseline"}
    if common_only and models:
        by_alert = defaultdict(set)
        for r in rows:
            by_alert[r["alert_id"]].add(r["model"])
        keep = {a for a, ms in by_alert.items() if models <= ms}
        rows = [r for r in rows if r["alert_id"] in keep]
    out = []
    for m in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == m]
        out.append({
            "model": m, "n": len(rs),
            "sells": sum(r["decision"] == "SELL" and not r.get("repeat_sell") for r in rs),
            "hit_rate_pct": 100 * sum(r["correct"] for r in rs) / len(rs),
            "value_added_usd": sum(r["value_added_usd"] for r in rs),
            "brier": sum(r["brier"] for r in rs) / len(rs),
        })
    out.sort(key=lambda s: (-s["value_added_usd"], -s["hit_rate_pct"], s["brier"]))
    return out


def write_csv(rows: list[dict], path: Path = DATA_DIR / "backtest.csv") -> Path:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path
