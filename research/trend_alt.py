"""Alternatives to the live momentum rule, each following a published methodology. Research only: nothing here
changes live alerts, emails or config.

The live rule (retire/decide.py `momentum_call`): when a holding has an abnormal DROP alert (|z| >= 2.5 vs its
benchmark AND a raw move of at least 4%), SELL all of it if the close is below its 50-day average. There is no
re-entry rule in the live system.

Three alternatives, chosen from the literature to fix the live rule's specific weaknesses:

1. market_regime  -- trend on the MARKET, not on each stock.
   Antonacci (2014, "Absolute Momentum: A Simple Rule-Based Strategy and Universal Trend-Following Overlay";
   2014 book "Dual Momentum Investing"): hold equities while the market's 12-month total return beats T-bills,
   otherwise move to T-bills. Faber (2007, "A Quantitative Approach to Tactical Asset Allocation"): hold while
   the index is above its 10-month SMA of month-end closes. Checked once a month at the month's last close.
     rule="abs12"  : Antonacci only (binary)
     rule="sma10"  : Faber only (binary)
     rule="blend"  : the average of the two votes (1, 0.5, 0) -- the Hurst, Ooi & Pedersen (2017) idea of
                     blending signals, which trades in half steps and whipsaws less.
   `off_level` is the share of the stock sleeve kept when risk is off (0 = all to T-bills, as in the papers).
   Why: the evidence for trend following is strongest on diversified indices and futures (Moskowitz, Ooi &
   Pedersen 2012; Hurst et al. 2017); on single stocks it is noisy and weak (Huang, Li, Wang & Zhou 2020,
   "Time series momentum: Is it there?"). One signal on the market trades a few times a year, not dozens.

2. stop_reentry  -- the live rule made symmetric and volatility-aware.
   Kaminski & Lo (2014, "When do stop-loss rules stop losses?", J. Financial Markets 18): a 0/1 stop-loss
   rule that EXITS when the cumulative return over the last J periods falls below -gamma and RE-ENTERS when it
   rises back above delta. They show such a rule lowers expected return under a random walk but adds value
   when returns have momentum (positive serial correlation), and that the re-entry rule matters.
   Han, Zhou & Zhu (2016, "Taming momentum crashes: a simple stop-loss strategy") find a stop on individual
   momentum stocks cuts crash losses sharply.
   Here, per stock, checked every day at the close:
     exit     when the J-day return < -k * sigma * sqrt(J)   (sigma = the stock's daily vol over 126 days,
                                                             so a calm stock and a wild one get fair stops)
     re-enter when the J-day return > delta  (default 0: back in once the J-day loss is recovered)
   `exit_fraction` = share sold at the stop (1 = all, as in the papers; 0.5 = halve).
   Defaults J=63 (3 months), k=1.5, delta=0.

3. tsmom_trend  -- per-stock time-series momentum done the way the futures papers do it.
   Moskowitz, Ooi & Pedersen (2012, "Time Series Momentum"): position = signal x (target vol / ex-ante vol),
   ex-ante vol an exponentially weighted variance of daily returns with a 60-day centre of mass.
   Baltas & Kosowski (2020, "Demystifying Time-Series Momentum Strategies: Volatility Estimators, Trading
   Rules and Pairwise Correlations"): replace the binary sign with a CONTINUOUS signal scaled by the
   statistical strength of the trend, clipped to [-1, +1]; it trades only when the trend is clear and cuts
   turnover by about a quarter to a third with no significant loss of performance.
   Here, at each month end and per stock:
     t      = t-statistic of the mean daily excess return over the last 12 months (trend strength)
     signal = clip(t, -1, +1);  exposure = (signal + 1) / 2   (long-only: strong down = 0, no trend = 0.5,
                                                              strong up = 1)
     weight = exposure x inverse-vol base weight (risk parity across stocks, sums to 1, no leverage)
   A no-trade band (`band`, default 1% of the portfolio) skips trades too small to matter.

4. ma_daily  -- the live rule's 50-day check run on every holding at every close, with no alert needed
   (sells if the close is below the average, buys back above it). Variants: sma50_daily, sma50_daily_band
   (2% band each way against whipsaw, as in Brock, Lakonishok & LeBaron 1992) and sma200_daily.

Plus reference methods: buy_hold (equal weight, monthly), live_rule (the live rule, with alerts rebuilt from
prices for the whole history using the detector's own math, and bought back at the first close above the
50-day average), and trend_blend (method A in retire/trend.py).

Simulation: daily, dividend-adjusted closes; signals use closes up to and including day t and trade at the
same close; `cost_bps` per side; uninvested money earns the actual 13-week T-bill yield (^IRX) when it is in
the database, else `rf_annual`.

    python -m research.trend_alt --db data/trend_2000.db --start 2000-01-03
    python -m research.trend_alt --db data/trend_2000.db --start 2000-01-03 --universe etfs
    python -m research.trend_alt --db data/trend_2000.db --periods     # the standard sub-periods too
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from retire import analytics, db
from research import trend

TD_YEAR = 252

ALT_DEFAULTS = {
    "rf_annual": 0.03,          # fallback cash yield when ^IRX is not in the database
    "cost_bps": 10.0,
    "market": "SPY",
    # 1. market_regime
    "regime_rule": "blend",
    "off_level": 0.0,
    # 2. stop_reentry
    "stop_days": 63,
    "stop_k": 1.5,
    "reentry_delta": 0.0,
    "exit_fraction": 1.0,
    "stop_vol_days": 126,
    # 3. tsmom_trend
    "trend_days": 252,
    "vol_com": 60,
    "band": 0.01,
    # ma_daily (daily moving-average check on every holding, no alert needed)
    "ma_days": 50,
    "ma_band": 0.0,
    # live rule
    "z_threshold": 2.5,
    "min_abs_move_pct": 4.0,
}

ETF_UNIVERSE = ["SPY", "QQQ", "XLB", "XLF", "XLI", "SMH", "IGV"]


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------

def load_closes() -> pd.DataFrame:
    bars = analytics.load_ohlc()
    cols = {s: b["adj_close"].where(b["adj_close"].notna(), b["close"]) for s, b in bars.items()}
    return pd.DataFrame(cols).sort_index()


def cash_returns(closes: pd.DataFrame, rf_annual: float) -> pd.Series:
    """Daily cash return: yesterday's 13-week T-bill yield / 252, falling back to rf_annual."""
    if "^IRX" in closes:
        y = closes["^IRX"].ffill().shift(1) / 100
        return (y / TD_YEAR).fillna(rf_annual / TD_YEAR)
    return pd.Series(rf_annual / TD_YEAR, index=closes.index)


def live_down_alerts(closes: pd.DataFrame, tickers: list[str], benchmarks: dict[str, str], cfg: dict) -> set:
    """(date, ticker) for every DOWN alert the live detector would have raised, with its own math.
    Uses the configured benchmark where it has prices, SPY before that."""
    out = set()
    kw = {"z_threshold": cfg["z_threshold"], "min_abs_move_pct": cfg["min_abs_move_pct"]}
    for tk in tickers:
        if tk == "SPY":
            continue
        hits = analytics.big_move_days(closes, tk, "SPY", **kw)
        b = benchmarks.get(tk, "SPY")
        if b not in ("SPY", tk) and b in closes:
            bser = closes[b].dropna()
            cut = bser.index[min(250, len(bser) - 1)]     # sector beta needs ~a year of history
            sector = analytics.big_move_days(closes, tk, b, **kw)
            hits = pd.concat([hits[hits.index < cut], sector[sector.index >= cut]])
        out |= {(d, tk) for d, v in hits["raw_pct"].items() if v < 0}
    return out


# --------------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------------

def simulate(closes: pd.DataFrame, tickers: list[str], method: str, start: str, end: str | None = None,
             cfg: dict | None = None, alerts: set | None = None, **over) -> dict:
    cfg = ALT_DEFAULTS | (cfg or {}) | over
    px = closes[tickers]
    allpx = px.loc[:end] if end else px
    rets = allpx.pct_change(fill_method=None)
    cash = cash_returns(closes, cfg["rf_annual"]).reindex(allpx.index).fillna(cfg["rf_annual"] / TD_YEAR)
    days = allpx.loc[start:].index
    month_end = set(trend.month_end_dates(allpx.index))
    cost = cfg["cost_bps"] / 1e4
    n = len(tickers)
    P = allpx.to_numpy()
    R = rets.to_numpy()
    pos = {d: i for i, d in enumerate(allpx.index)}

    # precomputed signals
    sma50 = allpx.rolling(50, min_periods=50).mean().to_numpy()
    sma_ma = allpx.rolling(cfg["ma_days"], min_periods=cfg["ma_days"]).mean().to_numpy()
    J = cfg["stop_days"]
    retJ = (allpx / allpx.shift(J) - 1).to_numpy()
    sigd = rets.rolling(cfg["stop_vol_days"], min_periods=cfg["stop_vol_days"] // 2).std().to_numpy()
    ewvol = np.sqrt((rets ** 2).ewm(com=cfg["vol_com"], min_periods=60).mean()).to_numpy() * math.sqrt(TD_YEAR)
    excess = rets.sub(cash, axis=0)
    L = cfg["trend_days"]
    tstat = (excess.rolling(L, min_periods=L).mean() /
             (excess.rolling(L, min_periods=L).std() / math.sqrt(L))).to_numpy()
    mkt = closes[cfg["market"]].reindex(allpx.index)
    cash_cum = (1 + cash).cumprod()

    w = np.zeros(n)
    stopped = np.zeros(n, dtype=bool)     # stop_reentry / live_rule state
    nav, navs, invested, turnover, trades = 1.0, [], [], 0.0, 0
    first = True
    for t in days:
        i = pos[t]
        if not first:
            r = np.nan_to_num(R[i])
            c = float(cash.iat[i])
            pr = float(w @ r + (1 - w.sum()) * c)
            nav *= 1 + pr
            w = w * (1 + r) / (1 + pr)
        avail = ~np.isnan(P[i])
        k = int(avail.sum())
        base = np.where(avail, 1.0 / k, 0.0) if k else np.zeros(n)
        me = t in month_end or (first or w.sum() == 0)
        new = None

        if method == "buy_hold":
            if me:
                new = base.copy()

        elif method in ("live_rule", "ma_daily"):
            changed = False
            ma, bd = (sma50, 0.0) if method == "live_rule" else (sma_ma, cfg["ma_band"])
            for j in np.flatnonzero(avail):
                below = not np.isnan(ma[i, j]) and P[i, j] < ma[i, j] * (1 - bd)
                above = not np.isnan(ma[i, j]) and P[i, j] > ma[i, j] * (1 + bd)
                trigger = (t, tickers[j]) in alerts if method == "live_rule" else True
                if not stopped[j] and trigger and below:
                    stopped[j], changed = True, True
                elif stopped[j] and above:
                    stopped[j], changed = False, True
            if me:
                new = np.where(stopped, 0.0, base)
            elif changed:
                new = w.copy()
                for j in np.flatnonzero(avail):
                    if stopped[j]:
                        new[j] = 0.0
                    elif new[j] == 0.0:
                        new[j] = max(0.0, min(base[j], 1.0 - new.sum()))

        elif method == "stop_reentry":
            keep = 1 - cfg["exit_fraction"]
            changed = False
            just_in = np.zeros(n, dtype=bool)
            for j in np.flatnonzero(avail):
                if np.isnan(retJ[i, j]) or np.isnan(sigd[i, j]):
                    continue
                gamma = cfg["stop_k"] * sigd[i, j] * math.sqrt(J)
                if not stopped[j] and retJ[i, j] < -gamma:
                    stopped[j], changed = True, True
                elif stopped[j] and retJ[i, j] > cfg["reentry_delta"]:
                    stopped[j], changed, just_in[j] = False, True, True
            scale = np.where(stopped, keep, 1.0)
            if me:
                new = base * scale
            elif changed:
                new = w.copy()
                for j in np.flatnonzero(avail & stopped):       # sell down to the stop level
                    new[j] = min(new[j], base[j] * keep)
                for j in np.flatnonzero(just_in):
                    new[j] = min(base[j], new[j] + max(0.0, 1.0 - new.sum()))   # buy back from cash

        elif method == "market_regime":
            if me:
                m = mkt.loc[:t].dropna()
                votes = []
                if cfg["regime_rule"] in ("abs12", "blend") and len(m) > TD_YEAR:
                    mret = m.iloc[-1] / m.iloc[-1 - TD_YEAR] - 1
                    cret = cash_cum.iat[i] / cash_cum.iat[max(0, i - TD_YEAR)] - 1
                    votes.append(float(mret > cret))
                if cfg["regime_rule"] in ("sma10", "blend"):
                    v = trend.faber_vote(m, t, 10)
                    if v is not None:
                        votes.append(float(v))
                on = np.mean(votes) if votes else 1.0
                expo = cfg["off_level"] + (1 - cfg["off_level"]) * on
                new = base * expo

        elif method == "tsmom_trend":
            if me:
                iv = np.where(avail & ~np.isnan(ewvol[i]) & (ewvol[i] > 0), 1 / np.where(ewvol[i] > 0, ewvol[i], 1), 0.0)
                if iv.sum() == 0:
                    iv = base.copy()
                bw = iv / iv.sum()
                ts = np.where(np.isnan(tstat[i]), 1.0, tstat[i])         # too short: fully in
                expo = (np.clip(ts, -1, 1) + 1) / 2
                target = bw * expo
                new = np.where(np.abs(target - w) > cfg["band"], target, w)
                if w.sum() == 0:
                    new = target

        elif method == "trend_blend":
            if me:
                tw, _ = trend.targets("trend_blend", allpx, t,
                                      pd.Series(base, index=tickers), trend.DEFAULTS | {"rf_annual": 0.03})
                new = np.zeros(n)
                new[[tickers.index(x) for x in tw.index]] = tw.values
        else:
            raise ValueError(method)

        if new is not None:
            traded = float(np.abs(new - w).sum())
            if traded > 1e-9:
                trades += int((np.abs(new - w) > 1e-6).sum())
                turnover += traded
                nav *= 1 - cost * traded
                w = new
        first = False
        navs.append(nav)
        invested.append(float(w.sum()))
    s = pd.Series(navs, index=days)
    return stats(s, invested, turnover, trades, cash.loc[days]) | {"nav": s}


def stats(nav: pd.Series, invested, turnover: float, trades: int, cash: pd.Series) -> dict:
    years = len(nav) / TD_YEAR
    dr = nav.pct_change().dropna()
    vol = float(dr.std() * math.sqrt(TD_YEAR))
    total = float(nav.iloc[-1] / nav.iloc[0] - 1)
    cagr = (1 + total) ** (1 / years) - 1
    ex = dr - cash.reindex(dr.index).fillna(0)
    downside = float(np.sqrt((np.minimum(ex, 0) ** 2).mean()) * math.sqrt(TD_YEAR))
    yearly = nav.resample("YE").last()
    yearly = pd.concat([nav.iloc[:1], yearly]).pct_change().dropna()
    return {"cagr_pct": cagr * 100, "vol_pct": vol * 100,
            "sharpe": float(ex.mean() * TD_YEAR / vol) if vol else float("nan"),
            "sortino": float(ex.mean() * TD_YEAR / downside) if downside else float("nan"),
            "max_dd_pct": float((nav / nav.cummax() - 1).min() * 100),
            "worst_year_pct": float(yearly.min() * 100),
            "invested_pct": float(np.mean(invested) * 100),
            "turnover_pct_yr": turnover / years * 100, "trades_yr": trades / years}


METHODS = ["buy_hold", "live_rule", "trend_blend", "market_regime", "market_regime_abs12", "market_regime_half",
           "stop_reentry", "stop_reentry_half", "tsmom_trend", "sma50_daily", "sma50_daily_band", "sma200_daily"]

VARIANTS = {"market_regime_abs12": ("market_regime", {"regime_rule": "abs12"}),
            "market_regime_half": ("market_regime", {"regime_rule": "blend", "off_level": 0.5}),
            "stop_reentry_half": ("stop_reentry", {"exit_fraction": 0.5}),
            # The live rule without the alert gate: every holding checked at every close, so a market-wide fall
            # (which raises no abnormal-move alert) still sells. Brock, Lakonishok & LeBaron (1992) test this
            # kind of price-vs-moving-average rule; the band version (exit 2% below, back 2% above) is their
            # standard filter against whipsaw. sma200 = the same with the 200-day average.
            "sma50_daily": ("ma_daily", {"ma_days": 50, "ma_band": 0.0}),
            "sma50_daily_band": ("ma_daily", {"ma_days": 50, "ma_band": 0.02}),
            "sma200_daily": ("ma_daily", {"ma_days": 200, "ma_band": 0.0})}


def run(closes, tickers, start, end, alerts, cfg=None, methods=METHODS) -> pd.DataFrame:
    rows, navs = [], {}
    for name in methods:
        m, over = VARIANTS.get(name, (name, {}))
        res = simulate(closes, tickers, m, start, end, cfg, alerts, **over)
        navs[name] = res.pop("nav")
        rows.append({"method": name} | res)
    spy = closes["SPY"].loc[navs[methods[0]].index]
    cash = cash_returns(closes, (cfg or ALT_DEFAULTS)["rf_annual"]).loc[spy.index]
    rows.append({"method": "SPY"} | stats(spy / spy.iloc[0], [1.0], 0.0, 0, cash))
    navs["SPY"] = spy / spy.iloc[0]
    out = pd.DataFrame(rows).set_index("method")
    out.attrs["navs"] = pd.DataFrame(navs)
    return out


PERIODS = [("2000-01-03", "2002-12-31", "dot-com bust"), ("2003-01-02", "2007-10-09", "2003-07 bull"),
           ("2007-10-10", "2009-12-31", "GFC"), ("2010-01-04", "2019-12-31", "2010s bull"),
           ("2020-01-02", "2020-12-31", "COVID V"), ("2021-01-04", "2022-12-30", "2022 bear"),
           ("2023-01-03", None, "2023-26 AI bull")]


def main(argv=None):
    from retire.config import OUT_DIR, load_settings
    from retire.portfolio import combined_holdings
    p = argparse.ArgumentParser(prog="python -m research.trend_alt", description=__doc__.split("\n")[0])
    p.add_argument("--db")
    p.add_argument("--start", default="2000-01-03")
    p.add_argument("--end")
    p.add_argument("--universe", choices=["holdings", "etfs"], default="holdings")
    p.add_argument("--periods", action="store_true", help="also report the standard sub-periods")
    a = p.parse_args(argv)
    if a.db:
        db.DB_PATH = Path(a.db).resolve()
    settings = load_settings()
    closes = load_closes()
    if a.universe == "etfs":
        tickers = [t for t in ETF_UNIVERSE if t in closes]
    else:
        tickers = [t for t in combined_holdings(settings) if t in closes]
    bm = {t: settings.benchmark(t) for t in tickers}
    alerts = live_down_alerts(closes, tickers, bm, ALT_DEFAULTS)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    windows = [(a.start, a.end, "full")] + (PERIODS if a.periods else [])
    outdir = OUT_DIR / "trend"
    outdir.mkdir(parents=True, exist_ok=True)
    for s, e, label in windows:
        df = run(closes, tickers, s, e, alerts)
        live = [t for t in tickers if closes[t].loc[s:e].notna().any()]
        print(f"\n== {label}: {s} to {e or closes.index[-1].date()}, {a.universe}, {len(live)} names, "
              f"{len([x for x in alerts if x[1] in live and pd.Timestamp(s) <= x[0]])} down alerts ==")
        print(df.round(2).to_string())
        if label == "full":
            df.attrs["navs"].to_csv(outdir / f"alt_nav_{a.universe}.csv")


if __name__ == "__main__":
    main()
