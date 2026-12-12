"""Portfolio risk analytics and a daily open/close price history for backtesting.

All math here is deterministic. Prices come from yfinance (Stooq as backup) and are stored in the
`ohlc` table, so backtests run from the local database and give the same answer every time.
"""
from __future__ import annotations

import io
import logging
import math

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

from . import db
from .config import Settings
from .portfolio import combined_holdings

log = logging.getLogger(__name__)

PROJECT_START = "2026-09-30"   # the day the monitor went live
TRADING_DAYS = 252


# --------------------------------------------------------------------------------------------
# Daily open / high / low / close history
# --------------------------------------------------------------------------------------------

def _ohlc_yfinance(symbols: list[str], start: str) -> dict[str, pd.DataFrame]:
    # auto_adjust=False: real traded open/close prices (what a sell would actually have filled at),
    # plus Adj Close for total-return math.
    df = yf.download(symbols, start=start, interval="1d", auto_adjust=False, progress=False,
                     threads=True, group_by="ticker")
    out = {}
    if df.empty:
        return out
    for sym in symbols:
        try:
            sub = df[sym] if isinstance(df.columns, pd.MultiIndex) else df
        except KeyError:
            continue
        sub = sub.dropna(subset=["Open", "Close"])
        if sub.empty:
            continue
        sub.index = pd.to_datetime(sub.index).tz_localize(None).normalize()
        out[sym] = pd.DataFrame({
            "open": sub["Open"], "high": sub["High"], "low": sub["Low"], "close": sub["Close"],
            "adj_close": sub.get("Adj Close", sub["Close"]), "volume": sub["Volume"],
        })
    return out


def _ohlc_stooq(symbol: str, start: str) -> pd.DataFrame:
    url = f"https://stooq.com/q/d/l/?s={symbol.lower()}.us&i=d&d1={start.replace('-', '')}"
    resp = httpx.get(url, timeout=20)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), parse_dates=["Date"]).set_index("Date")
    return pd.DataFrame({"open": df["Open"], "high": df["High"], "low": df["Low"], "close": df["Close"],
                         "adj_close": df["Close"], "volume": df.get("Volume", 0)})


def update_prices(symbols: list[str], start: str = PROJECT_START) -> dict[str, dict]:
    """Download daily OHLC for `symbols` from `start` to the latest trading day and store it. Idempotent."""
    data = _ohlc_yfinance(symbols, start)
    for sym in [s for s in symbols if s not in data]:
        try:
            log.warning("yfinance had no OHLC for %s; trying Stooq", sym)
            data[sym] = _ohlc_stooq(sym, start)
        except Exception as exc:  # noqa: BLE001
            log.error("no OHLC for %s from any source: %s", sym, exc)
    summary = {}
    with db.connect() as conn:
        for sym, df in data.items():
            rows = [(sym, d.strftime("%Y-%m-%d"), *(float(r[c]) if pd.notna(r[c]) else None
                     for c in ("open", "high", "low", "close", "adj_close", "volume")))
                    for d, r in df.iterrows()]
            db.save_ohlc(conn, rows)
            summary[sym] = {"rows": len(rows), "first": rows[0][1] if rows else None,
                            "last": rows[-1][1] if rows else None}
    return summary


def load_ohlc(symbols: list[str] | None = None, start: str | None = None) -> dict[str, pd.DataFrame]:
    """Stored OHLC as {symbol: DataFrame indexed by date}."""
    with db.connect() as conn:
        rows = db.ohlc_rows(conn, symbols, start)
    if not rows:
        return {}
    df = pd.DataFrame([dict(r) for r in rows])
    df["date"] = pd.to_datetime(df["date"])
    return {sym: g.drop(columns="symbol").set_index("date").sort_index() for sym, g in df.groupby("symbol")}


# --------------------------------------------------------------------------------------------
# Risk measures
# --------------------------------------------------------------------------------------------

def _beta(r: pd.Series, m: pd.Series) -> float:
    pair = pd.concat([r, m], axis=1).dropna()
    if len(pair) < 20 or pair.iloc[:, 1].var() == 0:
        return float("nan")
    return float(pair.iloc[:, 0].cov(pair.iloc[:, 1]) / pair.iloc[:, 1].var())


def _max_drawdown(prices: pd.Series) -> float:
    p = prices.dropna()
    if p.empty:
        return float("nan")
    return float((p / p.cummax() - 1).min() * 100)


def _var(returns: pd.Series, level: float) -> tuple[float, float, float]:
    """1-day historical VaR, expected shortfall (CVaR) and parametric (normal) VaR, as positive % losses."""
    r = returns.dropna()
    if len(r) < 20:
        return float("nan"), float("nan"), float("nan")
    q = np.quantile(r, 1 - level)
    hist_var = -q * 100
    cvar = -r[r <= q].mean() * 100
    z = {0.95: 1.645, 0.99: 2.326}.get(level, 1.645)
    param_var = -(r.mean() - z * r.std()) * 100
    return float(hist_var), float(cvar), float(param_var)


def risk_report(settings: Settings, closes: pd.DataFrame, lookback: int = TRADING_DAYS,
                as_of: str | None = None, level: float = 0.95) -> dict:
    """Volatility, beta, VaR/CVaR, drawdown, Sharpe-like ratio, per holding and for the whole portfolio.

    Uses the last `lookback` trading days of adjusted closes ending at `as_of` (default: latest).
    Portfolio figures use today's share counts (both accounts combined), held constant over the window.
    """
    closes = closes.sort_index().ffill()
    if as_of:
        closes = closes.loc[:pd.Timestamp(as_of)]
    holdings = combined_holdings(settings)
    tickers = [t for t in holdings if t in closes.columns]
    window = closes.tail(lookback + 1)
    rets = window.pct_change().iloc[1:]
    market = "SPY" if "SPY" in rets.columns else settings.market_benchmarks[0]

    last = window.iloc[-1]
    values = {t: holdings[t]["qty"] * float(last[t]) for t in tickers}
    total = sum(values.values()) + sum(settings.cash.values())

    rows = []
    for t in tickers:
        r = rets[t].dropna()
        hv, cvar, pv = _var(r, level)
        vol = float(r.std() * math.sqrt(TRADING_DAYS) * 100) if len(r) > 1 else float("nan")
        vol60 = float(r.tail(60).std() * math.sqrt(TRADING_DAYS) * 100) if len(r) > 20 else float("nan")
        ann_ret = float(((1 + r).prod() ** (TRADING_DAYS / len(r)) - 1) * 100) if len(r) else float("nan")
        bench = settings.benchmark(t)
        rows.append({
            "ticker": t, "value": values[t], "weight": values[t] / total * 100 if total else 0,
            "days": len(r),
            "vol_ann": vol, "vol_60d_ann": vol60,
            "beta_spy": _beta(rets[t], rets[market]),
            "beta_sector": _beta(rets[t], rets[bench]) if bench in rets.columns else float("nan"),
            "sector": bench,
            "var_1d_pct": hv, "cvar_1d_pct": cvar, "var_param_1d_pct": pv,
            "var_1d_usd": hv / 100 * values[t],
            "ann_return": ann_ret,
            "sharpe_rf0": ann_ret / vol if vol and vol == vol else float("nan"),
            "max_drawdown_pct": _max_drawdown(window[t]),
        })

    # Portfolio: historical simulation with today's share counts plus today's cash (cash = no risk), so
    # every % figure is of the whole portfolio, the same basis the weights and the sizing engine use.
    cash = sum(settings.cash.values())
    port_val = sum(holdings[t]["qty"] * window[t] for t in tickers) + cash
    port_ret = port_val.pct_change().dropna()
    hv, cvar, pv = _var(port_ret, level)
    w = np.array([values[t] for t in tickers]) / total
    cov = rets[tickers].dropna().cov().values * TRADING_DAYS
    port_vol = float(math.sqrt(w @ cov @ w) * 100)
    # Each holding's share of total portfolio variance (sums to 100%).
    contrib = (w * (cov @ w)) / (w @ cov @ w) * 100
    for row, c in zip(rows, contrib):
        row["risk_contrib_pct"] = float(c)
    rows.sort(key=lambda r: -r["value"])

    corr = rets[tickers].dropna().corr()
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(tickers) for b in tickers[i + 1:]]
    pairs.sort(key=lambda x: -x[2])

    port = {
        "value": total, "days": len(port_ret),
        "vol_ann": float(port_ret.std() * math.sqrt(TRADING_DAYS) * 100), "vol_ann_cov": port_vol,
        "beta_spy": _beta(port_ret, rets[market]),
        "var_1d_pct": hv, "cvar_1d_pct": cvar, "var_param_1d_pct": pv,
        "var_1d_usd": hv / 100 * total, "cvar_1d_usd": cvar / 100 * total,
        "var_10d_usd": hv / 100 * total * math.sqrt(10),
        "max_drawdown_pct": _max_drawdown(port_val),
        "diversification_ratio": float((w * np.sqrt(np.diag(cov))).sum() * 100 / port_vol) if port_vol else float("nan"),
        "top_correlations": [{"a": a, "b": b, "corr": round(float(c), 2)} for a, b, c in pairs[:3]],
    }
    return {"as_of": window.index[-1].strftime("%Y-%m-%d"), "start": window.index[0].strftime("%Y-%m-%d"),
            "lookback_days": lookback, "confidence": level, "market": market,
            "holdings": rows, "portfolio": port}


def stats_before(closes: pd.DataFrame, ticker: str, benchmark: str, date: str, lookback: int = TRADING_DAYS) -> dict:
    """Risk facts for one stock using only prices before `date` (no look-ahead). Used in model prompts."""
    hist = closes.sort_index().loc[:pd.Timestamp(date) - pd.Timedelta(days=1)].tail(lookback + 1)
    rets = hist.pct_change().iloc[1:]
    r = rets[ticker].dropna()
    p = hist[ticker].dropna()
    hv, cvar, _ = _var(r, 0.95)

    def chg(n):
        return float((p.iloc[-1] / p.iloc[-1 - n] - 1) * 100) if len(p) > n else float("nan")

    return {
        "vol_ann_pct": float(r.std() * math.sqrt(TRADING_DAYS) * 100),
        "beta_spy": _beta(rets[ticker], rets["SPY"]) if "SPY" in rets else float("nan"),
        "beta_sector": _beta(rets[ticker], rets[benchmark]) if benchmark in rets else float("nan"),
        "var95_1d_pct": hv, "cvar95_1d_pct": cvar,
        "chg_5d_pct": chg(5), "chg_20d_pct": chg(20), "chg_60d_pct": chg(60), "chg_250d_pct": chg(250),
        "drawdown_from_52w_high_pct": float((p.iloc[-1] / p.tail(TRADING_DAYS).max() - 1) * 100),
        "prev_close": float(p.iloc[-1]),
    }


def market_backdrop(closes: pd.DataFrame, benchmark: str, date: str, market: str = "SPY") -> dict:
    """Where the market and the sector stood the day before `date` (no look-ahead)."""
    hist = closes.sort_index().loc[:pd.Timestamp(date) - pd.Timedelta(days=1)].ffill()

    def chg(sym, n):
        p = hist[sym].dropna() if sym in hist else pd.Series(dtype=float)
        return float((p.iloc[-1] / p.iloc[-1 - n] - 1) * 100) if len(p) > n else float("nan")

    m = hist[market].dropna()
    return {
        "spy_5d_pct": chg(market, 5), "spy_20d_pct": chg(market, 20), "spy_60d_pct": chg(market, 60),
        "spy_from_52w_high_pct": float((m.iloc[-1] / m.tail(TRADING_DAYS).max() - 1) * 100),
        "spy_vs_200d_avg_pct": float((m.iloc[-1] / m.tail(200).mean() - 1) * 100) if len(m) >= 200 else float("nan"),
        "spy_vol_20d_ann_pct": float(m.pct_change().tail(20).std() * math.sqrt(TRADING_DAYS) * 100),
        "sector": benchmark, "sector_20d_pct": chg(benchmark, 20), "sector_60d_pct": chg(benchmark, 60),
    }


def big_move_days(closes: pd.DataFrame, ticker: str, benchmark: str, *, z_threshold: float = 2.5,
                  min_abs_move_pct: float = 4.0, vol_lookback_days: int = 60,
                  beta_lookback_days: int = 250) -> pd.DataFrame:
    """Every day the detector would have flagged, with the same math as detector.analyze (rolling, no look-ahead)."""
    pair = closes[[ticker, benchmark]].dropna()
    r = pair.pct_change().dropna()
    cov = r[ticker].rolling(beta_lookback_days, min_periods=60).cov(r[benchmark]).shift(1)
    var = r[benchmark].rolling(beta_lookback_days, min_periods=60).var().shift(1)
    beta = (cov / var).fillna(1.0)
    resid = r[ticker] - beta * r[benchmark]
    sigma = resid.rolling(vol_lookback_days, min_periods=vol_lookback_days).std().shift(1)
    z = resid / sigma
    out = pd.DataFrame({"raw_pct": r[ticker] * 100, "benchmark_pct": r[benchmark] * 100,
                        "abnormal_pct": resid * 100, "z": z, "beta": beta})
    flagged = (out["z"].abs() >= z_threshold) & (out["raw_pct"].abs() >= min_abs_move_pct)
    return out[flagged].dropna()


def base_rates(closes: pd.DataFrame, settings, ticker: str, date: str, direction: int,
               horizon: int = 20, market: str = "SPY") -> dict:
    """What happened in the `horizon` days after past big moves, using only outcomes known before `date`."""
    cut = pd.Timestamp(date) - pd.Timedelta(days=1)
    hist = closes.sort_index().loc[:cut]

    def events(t):
        b = settings.benchmark(t)
        if t not in hist or b not in hist:
            return []
        px = hist[t].dropna()
        mk = hist[market].dropna()
        out = []
        for d, row in big_move_days(hist, t, b).iterrows():
            i = px.index.get_loc(d)
            if i + horizon >= len(px):        # outcome not known yet on the alert date
                continue
            fwd = px.iloc[i + horizon] / px.iloc[i] - 1
            md = mk.index.get_indexer([d])[0]
            mfwd = mk.iloc[md + horizon] / mk.iloc[md] - 1 if md >= 0 and md + horizon < len(mk) else float("nan")
            out.append({"ticker": t, "date": d, "up": row["raw_pct"] > 0, "fwd": fwd * 100, "rel": (fwd - mfwd) * 100})
        return out

    def summary(ev):
        if not ev:
            return {"n": 0}
        f = pd.Series([e["fwd"] for e in ev])
        rel = pd.Series([e["rel"] for e in ev]).dropna()
        return {"n": len(ev), "share_lower_pct": round(float((f < 0).mean() * 100)),
                "median_fwd_pct": round(float(f.median()), 1),
                "share_lagged_spy_pct": round(float((rel < 0).mean() * 100)) if len(rel) else None}

    up = direction > 0
    own = [e for e in events(ticker) if e["up"] == up]
    pooled = [e for t in settings.tickers for e in events(t) if e["up"] == up]
    px = hist[ticker].dropna()
    win = (px.shift(-horizon) / px - 1).dropna()
    return {
        "horizon_days": horizon,
        "direction": "up" if up else "down",
        "this_stock_after_similar_moves": summary(own),
        "all_holdings_after_similar_moves": summary(pooled),
        "this_stock_any_20d_window": {"n": len(win), "share_lower_pct": round(float((win < 0).mean() * 100)) if len(win) else None},
    }
