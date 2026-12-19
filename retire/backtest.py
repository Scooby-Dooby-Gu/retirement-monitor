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

HORIZONS = [1, 5, 20, 60, 120]   # trading days; 60 and 120 are about 3 and 6 months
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


def horizons_for(settings: Settings | None) -> list[int]:
    """Scoring horizons in trading days: config backtest.horizons, else HORIZONS."""
    h = ((settings.raw if settings else {}) or {}).get("backtest", {}).get("horizons")
    return sorted({int(x) for x in h}) if h else list(HORIZONS)


def evaluate(settings: Settings, horizons: list[int] | None = None) -> list[dict]:
    """One row per (decision, horizon), plus baseline rows. Rows for horizons not yet elapsed are marked."""
    horizons = list(horizons or horizons_for(settings))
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
        book = _book(settings, bars, holdings, a["ticker"], ex_date, ex_price)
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
                if done and h != "latest":
                    row |= _risk(after["close"].iloc[:h], ex_price, 0.0 if repeat[model] else f, position, book,
                                 settings, a["ticker"])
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


def max_drawdown(path) -> float:
    """Largest peak-to-trough fall of a value path, as a fraction (0.2 = 20%). The first value is the start."""
    peak, worst = None, 0.0
    for v in path:
        peak = v if peak is None or v > peak else peak
        worst = max(worst, 1 - v / peak if peak else 0.0)
    return worst


def _book(settings: Settings, bars: dict, holdings: dict, ticker: str, when, price: float) -> dict:
    """Portfolio weights at the trade: each holding at its last close on or before `when` (the alerted one at the
    execution price), cash included. Sector = the holding's benchmark ETF."""
    vals = {}
    for t, h in holdings.items():
        if t == ticker:
            vals[t] = h["qty"] * price
            continue
        b = bars.get(t)
        px = b.loc[:when]["close"].dropna() if b is not None else None
        vals[t] = h["qty"] * float(px.iloc[-1]) if px is not None and len(px) else 0.0
    total = sum(vals.values()) + sum((settings.cash or {}).values())
    return {"vals": vals, "total": total, "sector": {t: settings.benchmark(t) for t in vals}}


def _weights(book: dict, ticker: str, sold_usd: float) -> tuple[float, float, float]:
    """(this holding %, largest holding %, this holding's sector %) after selling sold_usd into cash."""
    vals = dict(book["vals"])
    vals[ticker] = vals.get(ticker, 0.0) - sold_usd
    tot = book["total"] or 1.0
    sec = book["sector"].get(ticker)
    return (100 * vals.get(ticker, 0.0) / tot, 100 * max(vals.values(), default=0.0) / tot,
            100 * sum(v for t, v in vals.items() if book["sector"].get(t) == sec) / tot)


def _risk(path: pd.Series, ex_price: float, f: float, pos: float, book: dict, settings: Settings,
          ticker: str) -> dict:
    """Risk fields for one call over one window: the holding's own max drawdown held vs with the call (the sold
    part sits in cash), and the portfolio weights before and after the sale."""
    prices = [ex_price] + [float(x) for x in path]
    dd_hold = max_drawdown(prices)
    dd_with = max_drawdown([(1 - f) * x + f * ex_price for x in prices])
    rv = (settings.raw or {}).get("review") or {}
    cap_h, cap_s = float(rv.get("max_holding_weight_pct", 35)), float(rv.get("max_sector_weight_pct", 45))
    if ticker not in book["vals"] or not book["total"]:
        return {"position_usd": round(pos, 2), "dd_hold_pct": round(100 * dd_hold, 2),
                "dd_with_pct": round(100 * dd_with, 2)}
    w0, top0, sec0 = _weights(book, ticker, 0.0)
    w1, top1, sec1 = _weights(book, ticker, f * pos)
    breached = w0 > cap_h or sec0 > cap_s
    return {"position_usd": round(pos, 2), "dd_hold_pct": round(100 * dd_hold, 2), "dd_with_pct": round(100 * dd_with, 2),
            "weight_pct": round(w0, 2), "weight_after_pct": round(w1, 2), "top_weight_pct": round(top0, 2),
            "top_weight_after_pct": round(top1, 2), "sector_pct": round(sec0, 2), "sector_after_pct": round(sec1, 2),
            "cap_breached": breached, "cap_fixed": breached and w1 <= cap_h and sec1 <= cap_s}


BIG_DROP_PCT = 15.0


def risk_scorecard(rows: list[dict], horizon: int, models: list[str] | None = None, big_drop_pct: float = BIG_DROP_PCT,
                   tail: int = 10) -> list[dict]:
    """Risk-management scores per model at one horizon, on the alerts in `rows` (complete ones only):
    protection on big drops, cost on false alarms, drawdown held vs with the calls, the worst-`tail` alerts,
    concentration, turnover. Baselines are scored the same way."""
    done = [r for r in rows if r["horizon"] == horizon and r["complete"] and "dd_hold_pct" in r]
    out = []
    for m in models or sorted({r["model"] for r in done}):
        rs = [r for r in done if r["model"] == m]
        if not rs:
            continue
        # A repeat sale (already sold within the window) removes nothing new: it counts as no action.
        f = lambda r: r["sell_fraction"] if r["position_usd"] and not r.get("repeat_sell") else 0.0
        acted = [r for r in rs if f(r) > 0]
        big = [r for r in rs if r["dd_hold_pct"] >= big_drop_pct]
        big_usd = sum(r["position_usd"] * r["dd_hold_pct"] for r in big)
        saved = sum(r["position_usd"] * (r["dd_hold_pct"] - r["dd_with_pct"]) for r in big)
        false = [r for r in acted if r["fwd_return_pct"] > 0]
        worst = sorted(rs, key=lambda r: r["fwd_return_pct"])[:tail]
        breached = [r for r in rs if r.get("cap_breached")]
        conc = [r for r in acted if "weight_pct" in r]
        out.append({
            "model": m, "n": len(rs), "actions_per_alert": len(acted) / len(rs),
            "big_drops": len(big), "big_drops_acted": sum(f(r) > 0 for r in big),
            "big_drop_avoided_pct": 100 * saved / big_usd if big_usd else None,
            "big_drop_avoided_usd": saved / 100,
            "false_alarms": len(false),
            "false_alarm_upside_pct": (sum(f(r) * r["fwd_return_pct"] for r in false) / len(false)) if false else None,
            "false_alarm_usd": sum(f(r) * r["fwd_return_pct"] / 100 * r["position_usd"] for r in false),
            "dd_hold_pct": sum(r["dd_hold_pct"] for r in rs) / len(rs),
            "dd_with_pct": sum(r["dd_with_pct"] for r in rs) / len(rs),
            "tail_hold_usd": sum(r["fwd_return_pct"] / 100 * r["position_usd"] for r in worst),
            "tail_with_usd": sum(r["fwd_return_pct"] / 100 * r["position_usd"] * (1 - f(r)) for r in worst),
            "top_weight_change_pp": (sum(r["top_weight_after_pct"] - r["top_weight_pct"] for r in conc) / len(conc))
            if conc else None,
            "sector_change_pp": (sum(r["sector_after_pct"] - r["sector_pct"] for r in conc) / len(conc)) if conc else None,
            "caps_breached": len(breached), "caps_fixed": sum(bool(r.get("cap_fixed")) and f(r) > 0 for r in breached),
        })
    return out


def clean_scorecards(rows: list[dict], horizon: int, cutoffs: dict, grey_months: int = 1,
                     rules: tuple = ("momentum",), **kw) -> list[tuple[str, list[dict]]]:
    """For each model with a known cutoff: its risk scorecard on its clean (after-cutoff) alerts, next to the
    baselines and rule models on the same alerts."""
    out = []
    models = sorted({r["model"] for r in rows if cutoff_for(r["model"], cutoffs) and r["model"] not in BASELINES
                     and r["model"] not in rules})
    for m in models:
        cut = cutoff_for(m, cutoffs)
        ids = {r["alert_id"] for r in rows if r["model"] == m and period(r["date"], cut, grey_months) == "after"}
        sub = [r for r in rows if r["alert_id"] in ids]
        cards = risk_scorecard(sub, horizon, [m, *rules, *BASELINES], **kw)
        if cards and cards[0]["model"] == m:
            out.append((m, cards))
    return out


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


# ---------------------------------------------------------------------------------------- look-ahead (training cutoff)
# A model asked about a past alert may remember what the stock did next if that is inside its training data. The
# tools hide the future (cutoff), but not the model's memory, so a backtest is only clean after the model's
# knowledge cutoff. Grey zone: the month after the cutoff month (thinly covered, not absent); clean from the next.

def cutoff_for(model: str, cutoffs: dict) -> str | None:
    """The knowledge cutoff for a model name, by the longest matching prefix in `cutoffs` (config
    backtest.knowledge_cutoffs). None for rules, baselines and models with no published cutoff."""
    keys = [k for k in cutoffs if model.lower().startswith(str(k).lower())]
    return str(cutoffs[max(keys, key=len)]) if keys else None


def clean_from(cutoff: str, grey_months: int = 1) -> tuple[str, str]:
    """(grey zone start, clean start) as YYYY-MM-DD: the first of the month after the cutoff month, and
    `grey_months` later."""
    c = pd.Timestamp(cutoff)
    grey = (c + pd.offsets.MonthBegin(1)).normalize()
    return grey.strftime("%Y-%m-%d"), (grey + pd.DateOffset(months=grey_months)).strftime("%Y-%m-%d")


def period(date: str, cutoff: str, grey_months: int = 1) -> str:
    grey, clean = clean_from(cutoff, grey_months)
    return "before" if date < grey else ("grey" if date < clean else "after")


def cutoff_split(rows: list[dict], horizon, cutoffs: dict, relative: bool = False, grey_months: int = 1,
                 rules: tuple = ("momentum",)) -> list[dict]:
    """For each model with a known cutoff: its results before / in the grey zone / after its cutoff, next to the
    baselines (and rule models such as momentum) on exactly the same alerts. An edge that shrinks after the cutoff (relative to the baselines)
    suggests the model was remembering, not judging."""
    done = [r for r in rows if r["horizon"] == horizon and r["complete"]]
    by_model = defaultdict(list)
    for r in done:
        by_model[r["model"]].append(r)
    out = []
    for m in sorted(by_model):
        cut = cutoff_for(m, cutoffs)
        if m in BASELINES or m in rules or cut is None:
            continue
        for per in ("before", "grey", "after"):
            ids = {r["alert_id"] for r in by_model[m] if period(r["date"], cut, grey_months) == per}
            if not ids:
                out.append({"model": m, "cutoff": cut, "period": per, "n": 0})
                continue
            refs = (*BASELINES, *rules)
            sub = [r for r in done if r["alert_id"] in ids and (r["model"] == m or r["model"] in refs)]
            summ = {x["model"]: x for x in summarize([r for r in sub if r["model"] in (m, *BASELINES)], horizon,
                                                     common_only=True, relative=relative)}
            for rule in rules:    # a rule may not cover every alert: scored on the ones it has
                rs = summarize([r for r in sub if r["model"] == rule], horizon, common_only=False, relative=relative)
                if rs:
                    summ[rule] = rs[0]
            me = summ.get(m)
            out.append({"model": m, "cutoff": cut, "period": per, "n": me["n"] if me else 0,
                        "hit_rate_pct": me and me["hit_rate_pct"], "value_added_usd": me and me["value_added_usd"],
                        "baselines": {b: {"hit_rate_pct": summ[b]["hit_rate_pct"],
                                          "value_added_usd": summ[b]["value_added_usd"]}
                                      for b in refs if b in summ}})
    return out
