"""Backtests and a today's-signals report for the trend methods in retire/trend.py. Research only: nothing here
changes live alerts or emails.

    python -m research.trend_backtest today                      # each holding's trend state right now
    python -m research.trend_backtest portfolio                  # monthly portfolio simulation, every method
    python -m research.trend_backtest alerts --db data/eval_<name>.db   # the same alerts the model backtest used
    python -m research.trend_backtest portfolio --fetch-start 2015-01-01   # download longer history first (Mac)

Portfolio simulation (`portfolio`):
  - Universe: today's holdings that have prices. Base weights are EQUAL (not today's dollar weights, which
    would bake in hindsight), re-set at each month end; a stock joins once it has a price.
  - Each method turns base weights into target weights at each month's last close (retire.trend.targets);
    trades fill at that close and cost `cost_bps` per side. Uninvested money earns `rf_annual`.
  - The live rule ("current_rule") is simulated daily: a down alert on a stock below its 50-day average sells
    all of it; it is bought back at the first close above the 50-day average (the live rule has no re-entry,
    so this is the fairest symmetric version). Alerts come from the database's `alerts` table.
  Reports total return, CAGR, volatility, Sharpe (over cash), worst drawdown, average invested share and turnover.

Alert scoring (`alerts`): for every alert, how much each rule would have sold, valued exactly like
`retire backtest` (execution at the alert-day close, or the next open after hours; 20 trading days later;
position = today's share count x the execution price; a second sale of the same stock within 20 days adds 0).
Partial trims count in proportion.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from retire import analytics, backtest, db
from research import trend
from retire.config import OUT_DIR, load_settings
from retire.portfolio import combined_holdings

HORIZON = 20


def load_closes(symbols: list[str] | None = None) -> pd.DataFrame:
    """Dividend-adjusted daily closes (adj_close, falling back to close) as a date x symbol frame."""
    bars = analytics.load_ohlc(symbols)
    cols = {s: (b["adj_close"].where(b["adj_close"].notna(), b["close"])) for s, b in bars.items()}
    return pd.DataFrame(cols).sort_index()


def _sma(px: pd.Series, n: int = 50) -> pd.Series:
    return px.rolling(n, min_periods=n).mean()


# --------------------------------------------------------------------------------------------
# Portfolio simulation
# --------------------------------------------------------------------------------------------

def simulate(closes: pd.DataFrame, tickers: list[str], method: str, start: str, end: str | None = None,
             cfg: dict = trend.DEFAULTS, alerts: pd.DataFrame | None = None) -> dict:
    px = closes[tickers]
    rets = px.pct_change()
    days = px.loc[start:end].index
    month_ends = set(trend.month_end_dates(px.index))
    rf_d = cfg["rf_annual"] / trend.TD_YEAR
    cost = cfg["cost_bps"] / 1e4
    sma50 = px.apply(_sma)
    down_alerts = set()
    if alerts is not None:
        down_alerts = {(pd.Timestamp(d), t) for d, t, m in alerts[["date", "ticker", "raw_pct"]].itertuples(index=False)
                       if m < 0}
    out_of = set()                    # current_rule: stocks sold and not yet bought back
    w = pd.Series(0.0, index=tickers)
    nav, navs, invested, turnover, vol_hist = 1.0, [], [], 0.0, []
    first = True
    for t in days:
        if not first:                                      # returns earned today on yesterday's weights
            r = rets.loc[t, tickers].fillna(0.0)
            cash = 1.0 - w.sum()
            pr = float((w * r).sum() + cash * rf_d)
            nav *= 1 + pr
            w = w * (1 + r) / (1 + pr)
        first = False
        avail = [k for k in tickers if not math.isnan(px.at[t, k])]
        base = pd.Series(1.0 / len(avail), index=avail) if avail else pd.Series(dtype=float)
        new = None
        if method == "current_rule":
            changed = False
            for k in avail:
                if (t, k) in down_alerts and px.at[t, k] < sma50.at[t, k] and k not in out_of:
                    out_of.add(k)
                    changed = True
                elif k in out_of and px.at[t, k] > sma50.at[t, k]:
                    out_of.discard(k)
                    changed = True
            if t in month_ends or w.sum() == 0:            # monthly: back to equal weights, sold stocks stay out
                new = pd.Series(0.0, index=tickers)
                for k in avail:
                    new[k] = 0.0 if k in out_of else base[k]
            elif changed:                                   # mid-month: sell to cash / buy back from cash
                new = w.copy()
                for k in avail:
                    if k in out_of:
                        new[k] = 0.0
                    elif new[k] == 0.0:
                        new[k] = max(0.0, min(base[k], 1.0 - new.sum()))
        elif t in month_ends or w.sum() == 0:
            tw, _ = trend.targets(method, px, t, base, cfg, sleeve_vol_hist=vol_hist) \
                if method != "vol_managed" else trend.targets(method, closes, t, base, cfg, sleeve_vol_hist=vol_hist)
            new = pd.Series(0.0, index=tickers)
            new[tw.index] = tw.values
        if new is not None:
            traded = float((new - w).abs().sum())
            turnover += traded
            nav *= 1 - cost * traded
            w = new
        navs.append(nav)
        invested.append(float(w.sum()))
    s = pd.Series(navs, index=days)
    return _stats(s, invested, turnover, cfg["rf_annual"]) | {"nav": s}


def _stats(nav: pd.Series, invested: list[float], turnover: float, rf: float) -> dict:
    years = len(nav) / trend.TD_YEAR
    dr = nav.pct_change().dropna()
    vol = float(dr.std() * math.sqrt(trend.TD_YEAR))
    total = float(nav.iloc[-1] / nav.iloc[0] - 1)
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else float("nan")
    return {"total_return_pct": total * 100, "cagr_pct": cagr * 100, "vol_pct": vol * 100,
            "sharpe": (cagr - rf) / vol if vol else float("nan"),
            "max_drawdown_pct": float((nav / nav.cummax() - 1).min() * 100),
            "avg_invested_pct": float(np.mean(invested) * 100), "turnover_per_year_pct": turnover / years * 100}


def run_portfolio(settings, closes: pd.DataFrame, start: str, end: str | None, cfg: dict) -> pd.DataFrame:
    tickers = [t for t in combined_holdings(settings) if t in closes.columns]
    with db.connect() as conn:
        alerts = pd.DataFrame([dict(r) for r in conn.execute("SELECT date, ticker, raw_pct FROM alerts")])
    rows, navs = [], {}
    for m in trend.METHODS + ["current_rule"]:
        res = simulate(closes, tickers, m, start, end, cfg, alerts if not alerts.empty else None)
        navs[m] = res.pop("nav")
        rows.append({"method": m} | res)
    if "SPY" in closes:
        spy = closes["SPY"].loc[navs["buy_hold"].index]
        navs["SPY"] = spy / spy.iloc[0]
        rows.append({"method": "SPY (reference)"} | _stats(navs["SPY"], [1.0], 0.0, cfg["rf_annual"]))
    df = pd.DataFrame(rows).set_index("method")
    pd.DataFrame(navs).to_csv(_out("portfolio_nav.csv"))
    return df


# --------------------------------------------------------------------------------------------
# Alert-level scoring (same scoring as retire/backtest.py)
# --------------------------------------------------------------------------------------------

def alert_fractions(closes: pd.DataFrame, t: pd.Timestamp, ticker: str, move: float, cfg: dict,
                    rs_cache: dict) -> dict[str, float]:
    """Share of the position each rule sells on this alert (0..1). Only down alerts sell."""
    if move >= 0:
        return {"trend_blend": 0.0, "trend_blend_crash_guard": 0.0, "relative_strength": 0.0, "confirm_200d_third": 0.0}
    px = closes[ticker]
    e, votes = trend.trend_exposure(px, t, cfg)
    e = 1.0 if e is None else e
    panic = trend.panic_state(closes["SPY"], t, cfg["crash_lookback_months"], cfg["vol_window"]) if "SPY" in closes else None
    if t not in rs_cache:
        rs_cache[t] = trend.relative_strength(closes, t, list(rs_cache["_tickers"]))
    rs = rs_cache[t]
    laggard = ticker in rs.index and rs.at[ticker, "tercile"] == "bottom"
    below_200 = votes.get(f"sma{cfg['sma_months']}m") == 0
    weak_12m = votes.get("r12m") == 0
    return {"trend_blend": 1 - e,
            "trend_blend_crash_guard": 1 - (max(e, cfg["crash_floor"]) if panic else e),
            "relative_strength": (1 - cfg["laggard_weight"]) if laggard else 0.0,
            # Smallest change to the live rule: still alert-triggered, but needs the slow trend to agree, and
            # sells a third (scale_out_33) instead of everything.
            "confirm_200d_third": (1 / 3) if (below_200 and (weak_12m or votes.get("r12m") is None)) else 0.0}


def run_alerts(settings, closes: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    with db.connect() as conn:
        alerts = [dict(r) for r in conn.execute("SELECT * FROM alerts ORDER BY date, id")]
        mom = {r["alert_id"]: r["decision"] for r in conn.execute(
            "SELECT alert_id, decision FROM decisions WHERE model='momentum'")}
    bars = analytics.load_ohlc()
    holdings = combined_holdings(settings)
    rs_cache = {"_tickers": [t for t in holdings if t in closes.columns]}
    sold_until: dict[tuple[str, str], pd.Timestamp] = {}
    rows = []
    for a in alerts:
        b = bars.get(a["ticker"])
        if b is None:
            continue
        ex = backtest._execution(b, a["date"], a["created_at"], settings.tz)
        if ex is None:
            continue
        ex_date, ex_price, _ = ex
        t = pd.Timestamp(a["date"])
        after = b.loc[b.index > t]
        if len(after) < HORIZON:
            continue
        r = float(after.iloc[HORIZON - 1]["close"]) / ex_price - 1
        pos = holdings.get(a["ticker"], {}).get("qty", 0) * ex_price
        fr = alert_fractions(closes, t, a["ticker"], a["raw_pct"], cfg, rs_cache)
        if a["id"] in mom:
            fr["momentum_live"] = 1.0 if mom[a["id"]] == "SELL" else 0.0
        else:   # recompute: drop and below the 50-day average
            fr["momentum_live"] = float(a["raw_pct"] < 0 and closes[a["ticker"]].loc[:t].iloc[-1]
                                        < closes[a["ticker"]].loc[:t].tail(50).mean())
        fr["always_sell"] = 1.0
        for rule, f in fr.items():
            key = (rule, a["ticker"])
            repeat = f > 0 and key in sold_until and t <= sold_until[key]
            if f > 0 and not repeat:
                sold_until[key] = after.index[HORIZON - 1]
            rows.append({"alert_id": a["id"], "date": a["date"], "ticker": a["ticker"], "move_pct": a["raw_pct"],
                         "rule": rule, "sell_fraction": round(f, 3), "repeat": repeat,
                         "fwd_return_20d_pct": round(r * 100, 2),
                         "value_added_usd": 0.0 if repeat else round(-r * pos * f, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(_out("alerts_scored.csv"), index=False)
    return df


def summarize_alerts(df: pd.DataFrame, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    d = df
    if start:
        d = d[d["date"] >= start]
    if end:
        d = d[d["date"] <= end]
    g = d.groupby("rule")
    sold = d[(d.sell_fraction > 0) & ~d.repeat]
    out = pd.DataFrame({
        "alerts": g.size(),
        "sells": sold.groupby("rule").size(),
        "avg_fraction": sold.groupby("rule")["sell_fraction"].mean(),
        "right_pct": sold.assign(ok=sold.fwd_return_20d_pct < 0).groupby("rule")["ok"].mean() * 100,
        "value_added_usd": g["value_added_usd"].sum(),
        "best_trade_usd": g["value_added_usd"].max(),
    }).fillna(0)
    out["without_best_usd"] = out["value_added_usd"] - out["best_trade_usd"].clip(lower=0)
    return out.sort_values("value_added_usd", ascending=False)


# --------------------------------------------------------------------------------------------
# Today's report
# --------------------------------------------------------------------------------------------

def today(settings, closes: pd.DataFrame, cfg: dict, t: pd.Timestamp | None = None) -> pd.DataFrame:
    t = t or closes.index[-1]
    tickers = [k for k in combined_holdings(settings) if k in closes.columns]
    rs = trend.relative_strength(closes, t, tickers)
    rows = []
    for k in tickers:
        px = closes[k].loc[:t].dropna()
        e, votes = trend.trend_exposure(px, t, cfg)
        sma50 = px.tail(50).mean() if len(px) >= 50 else float("nan")
        sma200 = px.tail(200).mean() if len(px) >= 200 else float("nan")
        rows.append({"ticker": k, "price": round(float(px.iloc[-1]), 2),
                     **{v: ("+" if x == 1 else "-" if x == 0 else "n/a") for v, x in votes.items()},
                     "trend_exposure": e, "vs_50d_pct": round((px.iloc[-1] / sma50 - 1) * 100, 1),
                     "vs_200d_pct": round((px.iloc[-1] / sma200 - 1) * 100, 1),
                     "rs_tercile": rs.at[k, "tercile"] if k in rs.index else "n/a",
                     "near_52w_high_pct": round(rs.at[k, "near_high"] * 100, 1) if k in rs.index else None})
    df = pd.DataFrame(rows).sort_values(["trend_exposure", "ticker"])
    panic = trend.panic_state(closes["SPY"], t, cfg["crash_lookback_months"], cfg["vol_window"]) if "SPY" in closes else None
    df.attrs["panic"] = panic
    df.to_csv(_out("today.csv"), index=False)
    return df


def _out(name: str) -> Path:
    d = OUT_DIR / "trend"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m research.trend_backtest", description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["today", "portfolio", "alerts"])
    p.add_argument("--db", help="use another database, e.g. data/eval_<name>.db")
    p.add_argument("--start", default=None, help="portfolio simulation start (default: first date with 12 months of data)")
    p.add_argument("--end", default=None)
    p.add_argument("--fetch-start", help="first download daily prices from this date (needs internet; on the Mac)")
    args = p.parse_args(argv)
    if args.db:
        db.DB_PATH = Path(args.db).resolve()
    settings = load_settings()
    cfg = trend.settings_cfg(settings)
    if args.fetch_start:
        analytics.update_prices(sorted(set(settings.tickers) | {"SPY", "QQQ"}), start=args.fetch_start)
    closes = load_closes()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    if args.cmd == "today":
        df = today(settings, closes, cfg)
        print(f"As of {closes.index[-1].date()}  (market panic state: {df.attrs['panic']})")
        print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    elif args.cmd == "portfolio":
        tickers = [k for k in combined_holdings(settings) if k in closes.columns]
        start = args.start or str((closes[tickers].apply(lambda s: s.first_valid_index()).median()
                                   + pd.Timedelta(days=366)).date())
        print(f"Portfolio simulation {start} to {args.end or closes.index[-1].date()}, {len(tickers)} stocks, "
              f"equal base weights, monthly checks, {cfg['cost_bps']:.0f} bp per trade")
        print(run_portfolio(settings, closes, start, args.end, cfg).round(2).to_string())
    else:
        df = run_alerts(settings, closes, cfg)
        print("All alerts with 20 trading days elapsed:")
        print(summarize_alerts(df).round(2).to_string())
        print("\nJul–Nov 2026:")
        print(summarize_alerts(df, "2026-07-01", "2026-11-30").round(2).to_string())


if __name__ == "__main__":
    main()
