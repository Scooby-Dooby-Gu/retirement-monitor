"""Trend-following and momentum signals from the research, for comparison with the live momentum rule.

Nothing here is used by live alerts. It reads stored daily prices (the `ohlc` table) and answers, per holding,
"how much of the normal position should we keep?" (an exposure between 0 and 1). Three methods, each following
a published methodology, adapted to a long-only stock portfolio (the papers trade long/short futures or
long/short stock portfolios; here "short" becomes "hold less", never below zero):

A. trend_blend  (Hurst, Ooi & Pedersen 2017 "A Century of Evidence on Trend-Following Investing";
                 Moskowitz, Ooi & Pedersen 2012 "Time Series Momentum"; Faber 2007 "A Quantitative Approach to
                 Tactical Asset Allocation")
   Four votes, checked once a month at the month's last close:
     - 1-, 3- and 12-month return above cash (time-series momentum, the sign of the excess return, as in MOP;
       Hurst et al. equal-weight the 1/3/12-month signals)
     - price above its 10-month simple moving average of month-end closes (Faber's timing rule; about the
       200-day average the lead trader uses)
   Exposure = share of the four votes that are positive: 1, 0.75, 0.5, 0.25 or 0. A stock in a clear downtrend
   is cut in quarter steps over the months it stays down, and bought back the same way once it recovers.
   Votes with too little history are left out of the count.

B. vol_managed  (Barroso & Santa-Clara 2015 "Momentum Has Its Moments"; Moreira & Muir 2017 "Volatility-Managed
                 Portfolios"; Daniel & Moskowitz 2016 "Momentum Crashes")
   Method A, then two adjustments:
     - Volatility scaling: the whole stock sleeve is scaled by target_vol / realised vol, where realised vol is
       from the last 126 trading days (6 months) of daily returns of the trend-weighted sleeve, as in
       Barroso & Santa-Clara, capped at 1 (no leverage). The target defaults to the sleeve's own long-run
       median vol, so the book is trimmed only when it is much more volatile than usual.
     - Crash guard: Daniel & Moskowitz find momentum crashes come in "panic states", after the market has
       fallen over the past 24 months and volatility is high, when beaten-down losers rebound sharply. In that
       state, trend exposure is not cut below `crash_floor` (default 0.5): no full exits of losers.

C. relative_strength  (Jegadeesh & Titman 1993; Novy-Marx 2012 "Is Momentum Really Momentum?";
                       George & Hwang 2004 "The 52-Week High and Momentum Investing")
   Ranks holdings against each other once a month on the average of three ranks:
     - 12-1 month return (skip the latest month, which tends to reverse)
     - 12-7 month return (Novy-Marx: the intermediate past drives momentum)
     - price / 52-week high (George & Hwang)
   The bottom third is held at `laggard_weight` (default 0.5) of normal; the freed money goes to the top third,
   pro rata. Note: this one buys as well as sells.

All signals use closes up to and including the signal date, and trades happen at the next day's close.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TD_MONTH = 21           # trading days per month
TD_YEAR = 252

DEFAULTS = {
    "rf_annual": 0.04,          # cash yield for "excess return" (MOP use T-bills); an assumption, adjust
    "tsmom_months": [1, 3, 12],
    "sma_months": 10,
    "vol_window": 126,          # Barroso & Santa-Clara: 6 months of daily returns
    "target_vol": None,         # None = the sleeve's own expanding median realised vol
    "crash_lookback_months": 24,
    "crash_floor": 0.5,
    "laggard_weight": 0.5,
    "cost_bps": 10.0,           # one-way trading cost in the backtest
}


def settings_cfg(settings) -> dict:
    return DEFAULTS | ((getattr(settings, "raw", None) or {}).get("trend") or {})


# --------------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------------

def month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each month present in `index` (the current, unfinished month included)."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby([index.year, index.month]).max().values)


def tsmom_votes(px: pd.Series, t: pd.Timestamp, months=(1, 3, 12), rf_annual: float = 0.04) -> dict[int, int | None]:
    """+1 if the k-month return beats cash, 0 if not, None without enough history (MOP 2012 sign rule)."""
    hist = px.loc[:t].dropna()
    out = {}
    for k in months:
        n = k * TD_MONTH
        if len(hist) <= n:
            out[k] = None
            continue
        r = hist.iloc[-1] / hist.iloc[-1 - n] - 1
        out[k] = int(r > rf_annual * k / 12)
    return out


def faber_vote(px: pd.Series, t: pd.Timestamp, months: int = 10) -> int | None:
    """+1 if the price is above its `months`-month SMA of month-end closes (Faber 2007), None if too short."""
    hist = px.loc[:t].dropna()
    if hist.empty:
        return None
    me = hist.loc[month_end_dates(hist.index)]
    if me.index[-1] != hist.index[-1]:          # mid-month: use today's close as the current month's value
        me = pd.concat([me, hist.iloc[-1:]])
    if len(me) < months:
        return None
    return int(hist.iloc[-1] > me.iloc[-months:].mean())


def trend_exposure(px: pd.Series, t: pd.Timestamp, cfg: dict = DEFAULTS) -> tuple[float | None, dict]:
    """Method A for one stock at date t: share of positive votes, and the votes themselves."""
    votes = {f"r{k}m": v for k, v in tsmom_votes(px, t, cfg["tsmom_months"], cfg["rf_annual"]).items()}
    votes[f"sma{cfg['sma_months']}m"] = faber_vote(px, t, cfg["sma_months"])
    have = [v for v in votes.values() if v is not None]
    return (sum(have) / len(have) if have else None), votes


def realised_vol(returns: pd.Series, window: int = 126) -> float:
    r = returns.dropna().iloc[-window:]
    return float(r.std() * math.sqrt(TD_YEAR)) if len(r) >= window // 2 else float("nan")


def panic_state(market: pd.Series, t: pd.Timestamp, lookback_months: int = 24, vol_window: int = 126) -> bool | None:
    """Daniel & Moskowitz bear indicator: market down over the past 24 months, plus volatility above its median.
    None when there is not enough history."""
    hist = market.loc[:t].dropna()
    n = lookback_months * TD_MONTH
    if len(hist) <= n:
        return None
    bear = hist.iloc[-1] / hist.iloc[-1 - n] < 1
    rv = hist.pct_change().rolling(vol_window).std().dropna()
    high_vol = len(rv) > 0 and rv.iloc[-1] > rv.median()
    return bool(bear and high_vol)


def relative_strength(closes: pd.DataFrame, t: pd.Timestamp, tickers: list[str]) -> pd.DataFrame:
    """Method C scores at date t. Columns: r12_1, r12_7, near_high, score (average percentile rank), tercile."""
    rows = {}
    for tk in tickers:
        h = closes[tk].loc[:t].dropna()
        if len(h) <= TD_YEAR:
            continue
        p = h.iloc
        rows[tk] = {"r12_1": p[-1 - TD_MONTH] / p[-1 - TD_YEAR] - 1,
                    "r12_7": p[-1 - 7 * TD_MONTH] / p[-1 - TD_YEAR] - 1,
                    "near_high": p[-1] / h.iloc[-TD_YEAR:].max()}
    df = pd.DataFrame.from_dict(rows, orient="index")
    if df.empty:
        return df
    df["score"] = df[["r12_1", "r12_7", "near_high"]].rank(pct=True).mean(axis=1)
    df["tercile"] = pd.qcut(df["score"].rank(method="first"), 3, labels=["bottom", "middle", "top"])
    return df.sort_values("score")


# --------------------------------------------------------------------------------------------
# Target weights for each method (fractions of the stock sleeve; the rest is cash)
# --------------------------------------------------------------------------------------------

def targets(method: str, closes: pd.DataFrame, t: pd.Timestamp, base: pd.Series, cfg: dict = DEFAULTS,
            market: str = "SPY", sleeve_vol_hist: list | None = None) -> tuple[pd.Series, dict]:
    """Target weights at date t for `method`, from base weights (summing to 1). Returns (weights, notes)."""
    base = base[base > 0]
    notes: dict = {}
    if method == "buy_hold":
        return base.copy(), notes
    if method in ("trend_blend", "vol_managed"):
        exp = {}
        for tk in base.index:
            e, _ = trend_exposure(closes[tk], t, cfg)
            exp[tk] = 1.0 if e is None else e
        exp = pd.Series(exp)
        if method == "vol_managed":
            panic = panic_state(closes[market], t, cfg["crash_lookback_months"], cfg["vol_window"]) \
                if market in closes else None
            notes["panic"] = panic
            if panic:
                exp = exp.clip(lower=cfg["crash_floor"])
        w = base * exp
        if method == "vol_managed":
            rets = closes[w.index].loc[:t].pct_change().iloc[-cfg["vol_window"]:]
            if w.sum() > 0 and len(rets) >= cfg["vol_window"] // 2:
                mix = w / w.sum()
                sleeve_vol = float((rets.fillna(0) @ mix).std() * math.sqrt(TD_YEAR))
                if sleeve_vol_hist is not None:
                    sleeve_vol_hist.append(sleeve_vol)
                target = cfg["target_vol"] or (float(np.median(sleeve_vol_hist)) if sleeve_vol_hist else sleeve_vol)
                scale = min(1.0, target / sleeve_vol) if sleeve_vol > 0 else 1.0
                notes |= {"sleeve_vol": sleeve_vol, "target_vol": target, "vol_scale": scale}
                w = w * scale
        return w, notes
    if method == "relative_strength":
        rs = relative_strength(closes, t, list(base.index))
        w = base.copy()
        if len(rs) >= 3:
            bottom = rs.index[rs["tercile"] == "bottom"]
            top = rs.index[rs["tercile"] == "top"]
            freed = float((w[bottom] * (1 - cfg["laggard_weight"])).sum())
            w[bottom] *= cfg["laggard_weight"]
            w[top] += freed * w[top] / w[top].sum()
        return w, notes
    raise ValueError(method)


METHODS = ["buy_hold", "trend_blend", "vol_managed", "relative_strength"]
