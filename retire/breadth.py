"""Market breadth and turintrader's risk-on/risk-off votes, for the agent's market_regime tool.

Data, cached in data/breadth/ and re-downloaded when older than `max_age_hours` (a failed download keeps the
cached file):
  breadth_sp500.csv  S&P 500 breadth from point-in-time membership, daily since 1996
                     (github.com/RThong/market-breadth-data, CC BY 4.0)
  BAA10Y.csv, VIXCLS.csv, VXVCLS.csv  FRED: Baa minus 10-year spread, VIX, 3-month VIX

Signals, each from data known at that day's close:
  breadth leg   ratio = NH / (NH + NL) * 100 (50 when both are 0); on when its 20-day SMA >= 70
  credit leg    x = -BAA10Y; h = EMA(x, span 10); v = +1 when h is at its 5-day max, -1 at its 5-day min, else 0;
                z = (cumsum(v) - its 504-day mean) / its 504-day std; on when z >= 0
  vix curve leg r = VXV / VIX; on when EMA(r, 20) >= EMA(r, 200). r < 1 is an inverted curve
  participation_trend  (turintrader's 'turin_LT') p = EMA(pct_above_50dma, span 5); starts on, goes off when
                p < 40, back on when p > 50
  washout       VIX > VXV (r < 1) or pct_above_50dma < 25
Optional config block `breadth:` (enabled, cache_dir, max_age_hours).
"""
from __future__ import annotations

import json
import logging
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from .config import DATA_DIR, Settings
from .market import nyse_open

log = logging.getLogger(__name__)

DEFAULTS = {"enabled": True, "cache_dir": str(DATA_DIR / "breadth"), "max_age_hours": 20, "primary": "own",
            "fallback": "repo", "build_time": "17:30", "alert": True}
SOURCES = {
    "breadth_sp500.csv": "https://raw.githubusercontent.com/RThong/market-breadth-data/main/data/sp500.csv",
    "membership_sp500.csv": "https://raw.githubusercontent.com/RThong/market-breadth-data/main/data/membership/sp500.csv",
    "BAA10Y.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAA10Y",
    "VIXCLS.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS",
    "VXVCLS.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VXVCLS",
}
EXPECT = {"breadth_sp500.csv": "pct_above_50dma", "membership_sp500.csv": "ticker", "BAA10Y.csv": "BAA10Y", "VIXCLS.csv": "VIXCLS",
          "VXVCLS.csv": "VXVCLS"}
STALE_TRADING_DAYS = 3

BREADTH_ON, CREDIT_SPAN, CREDIT_WIN, CREDIT_Z = 70.0, 10, 504, 0.0
LT_OFF, LT_ON, WASHOUT_PCT50 = 40.0, 50.0, 25.0


def cfg(settings: Settings | None) -> dict:
    return DEFAULTS | (((settings.raw if settings else {}) or {}).get("breadth") or {})


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------

def _get(url: str) -> bytes:
    r = httpx.get(url, timeout=30, follow_redirects=True)   # no browser User-Agent: FRED stalls on "Mozilla/5.0"
    r.raise_for_status()
    return r.content


def refresh(settings: Settings | None = None, *, max_age_hours: float | None = None, fetch=_get) -> dict[str, str]:
    """Re-download each source older than max_age_hours. Returns {file: "fresh" | "downloaded" | "failed"};
    a failed download keeps the cached file (if any)."""
    c = cfg(settings)
    folder = Path(c["cache_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    age = float(c["max_age_hours"] if max_age_hours is None else max_age_hours)
    out = {}
    for name, url in SOURCES.items():
        path = folder / name
        if path.exists() and time.time() - path.stat().st_mtime < age * 3600:
            out[name] = "fresh"
            continue
        try:
            body = fetch(url)
            head = body[:300].decode("utf-8", "replace")
            if EXPECT[name] not in head or body.count(b"\n") < 10:
                raise ValueError(f"unexpected content: {head[:80]!r}")
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(body)
            tmp.replace(path)
            out[name] = "downloaded"
        except Exception as exc:  # noqa: BLE001  (offline, FRED hiccup): keep the cache, say so
            log.warning("breadth: download of %s failed (%s); using the cached copy", name, exc)
            out[name] = "failed"
    return out


def _fred(folder: Path, name: str) -> pd.Series:
    df = pd.read_csv(folder / f"{name}.csv")
    s = pd.Series(pd.to_numeric(df[name], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0]), name=name)
    return s.dropna()


def _csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()


def combine(ours: pd.DataFrame | None, repo: pd.DataFrame | None, primary: str = "own") -> tuple[pd.DataFrame | None, dict]:
    """One breadth series, chosen per date: our own Massive build wherever it has a complete row, the GitHub
    set before that (history since 1996) and after it when ours is behind or missing. Returns (frame, source)."""
    usable = None
    if ours is not None and "complete" in ours:
        usable = ours[ours["complete"].astype(bool)].drop(columns="complete")
    if primary != "own" or usable is None or usable.empty:
        why = ("config breadth.primary is not 'own'" if primary != "own" else
               "own build not found" if ours is None else "own build has no complete rows yet")
        return repo, ({"breadth_source": "repo fallback", "fallback_reason": why} if repo is not None else
                      {"breadth_source": "none", "fallback_reason": why + "; GitHub set missing too"})
    first, last = usable.index[0], usable.index[-1]
    parts = [repo.loc[repo.index < first]] if repo is not None else []
    parts.append(usable)
    src = {"breadth_source": "own (Massive)", "breadth_history": f"spliced: repo before {first.date()}"}
    if repo is not None and repo.index[-1] > last:
        parts.append(repo.loc[repo.index > last])
        src = {"breadth_source": "repo fallback", "breadth_history": src["breadth_history"],
               "fallback_reason": f"own build ends {last.date()}, GitHub set has {repo.index[-1].date()}"}
    frame = pd.concat(parts).sort_index()
    return frame[~frame.index.duplicated(keep="last")], src


def load(settings: Settings | None = None) -> dict:
    """{"breadth": DataFrame, "baa": Series, "vix": Series, "vxv": Series, "breadth_source": dict}; missing files
    are left out."""
    c = cfg(settings)
    folder = Path(c["cache_dir"])
    out = {}
    br, src = combine(_csv(folder / "breadth_sp500_ours.csv"), _csv(folder / "breadth_sp500.csv"),
                      c.get("primary", "own"))
    if br is not None:
        out["breadth"] = br
    check = folder / "own_check.json"
    if src.get("breadth_source") == "own (Massive)" and check.exists():
        try:
            warn = json.loads(check.read_text()).get("warning")
        except ValueError:
            warn = None
        if warn:
            src["cross_check_warning"] = warn
    out["breadth_source"] = src
    for key, name in (("baa", "BAA10Y"), ("vix", "VIXCLS"), ("vxv", "VXVCLS")):
        if (folder / f"{name}.csv").exists():
            out[key] = _fred(folder, name)
    return out


def trading_days_behind(last: pd.Timestamp, today: date) -> int:
    """NYSE sessions strictly between the last data day and today."""
    d, n = last.date() + timedelta(days=1), 0
    while d < today:
        n += nyse_open(d)
        d += timedelta(days=1)
    return n


def cut(data: dict, cutoff: str | None) -> dict:
    """Hide rows from `cutoff` on (a run on a past alert sees only what was known the day before)."""
    if not cutoff:
        return data
    end = pd.Timestamp(cutoff)
    return {k: (v.loc[v.index < end] if hasattr(v, "index") and not isinstance(v, dict) else v)
            for k, v in data.items()}


# --------------------------------------------------------------------------------------------
# Signals (pure functions)
# --------------------------------------------------------------------------------------------

def nh_ratio(br: pd.DataFrame) -> pd.Series:
    nh, nl = br["new_high_52w"].astype(float), br["new_low_52w"].astype(float)
    tot = nh + nl
    return (100 * nh / tot.where(tot > 0)).fillna(50.0).where(nh.notna() & nl.notna())


def breadth_leg(br: pd.DataFrame) -> pd.DataFrame:
    sma = nh_ratio(br).rolling(20).mean()
    return pd.DataFrame({"value": sma, "on": (sma >= BREADTH_ON).where(sma.notna())})


def credit_leg(baa: pd.Series) -> pd.DataFrame:
    x = -baa.dropna()
    h = x.ewm(span=CREDIT_SPAN, adjust=False).mean()
    hi, lo = h.rolling(5).max(), h.rolling(5).min()
    v = pd.Series(np.where(h >= hi, 1, np.where(h <= lo, -1, 0)), index=h.index).where(hi.notna(), 0)
    cum = v.cumsum()
    z = (cum - cum.rolling(CREDIT_WIN).mean()) / cum.rolling(CREDIT_WIN).std()
    return pd.DataFrame({"value": z, "on": (z >= CREDIT_Z).where(z.notna())})


def vix_leg(vix: pd.Series, vxv: pd.Series) -> pd.DataFrame:
    r = (vxv / vix).dropna()
    fast, slow = r.ewm(span=20, adjust=False).mean(), r.ewm(span=200, adjust=False).mean()
    on = (fast >= slow).where(pd.Series(np.arange(len(r)) >= 199, index=r.index))
    return pd.DataFrame({"ratio": r, "fast": fast, "slow": slow, "on": on})


def participation_trend(pct50: pd.Series) -> pd.DataFrame:
    p = pct50.dropna().ewm(span=5, adjust=False).mean()
    state, out = True, []
    for v in p:
        if state and v < LT_OFF:
            state = False
        elif not state and v > LT_ON:
            state = True
        out.append(state)
    return pd.DataFrame({"p": p, "on": out}, index=p.index)


def days_since_flip(on: pd.Series) -> int | None:
    s = on.dropna().astype(bool)
    if s.empty:
        return None
    flips = s.index[s != s.shift(1)]
    return int(len(s.loc[flips[-1]:]) - 1) if len(flips) > 1 else int(len(s) - 1)


def last_flip(on: pd.Series) -> str | None:
    s = on.dropna().astype(bool)
    flips = s.index[(s != s.shift(1))][1:]
    return flips[-1].strftime("%Y-%m-%d") if len(flips) else None


# --------------------------------------------------------------------------------------------
# Tool output: every field named so a model reads it without a glossary
# --------------------------------------------------------------------------------------------

SOURCE_NAMES = {"breadth": "sp500_breadth", "baa": "baa_corporate_spread", "vix": "vix", "vxv": "vix_3_month"}

VOTE_TEXT = {
    "high_low_index": {
        "rule": "risk-on when the new-high/new-low ratio, NH/(NH+NL), 20-day average, is 70% or above",
        "risk_on": "New 52-week highs clearly outnumber new lows: broad upward participation.",
        "risk_off": "New highs no longer dominate new lows: leadership is narrowing or the market is weakening."},
    "credit_spread_momentum": {
        "rule": "risk-on when the trend in the Baa-Treasury credit spread is flat or tightening (trend score >= 0)",
        "risk_on": "Credit spreads are flat or tightening: credit markets are calm.",
        "risk_off": "Credit spreads are widening: credit markets are getting nervous."},
    "vix_term_structure": {
        "rule": "risk-on when the 20-day average of VIX3M/VIX is at or above its 200-day average (normal contango)",
        "risk_on": "The VIX term structure is in its normal contango: no unusual near-term fear.",
        "risk_off": "The VIX term structure has flattened toward backwardation: more near-term fear than usual."},
}
PARTICIPATION_TEXT = {
    "risk_off": "Most S&P 500 stocks are below their 50-day moving average; the regime stays risk-off until "
                "participation recovers above 50%.",
    "risk_on": "Most S&P 500 stocks are above their 50-day moving average: broad participation in the uptrend."}
LEVEL_TEXT = {3: "All 3 indicators risk-on: high risk appetite, full exposure is supported.",
              2: "2 of 3 risk-on: risk appetite mostly intact.",
              1: "1 of 3 risk-on: low risk appetite; lean smaller on new buys and position sizes.",
              0: "0 of 3 risk-on: broad risk-off; be defensive."}
CHECKS = ("high_low_index", "credit_spread_momentum", "vix_term_structure")


def _r(x, n=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def _onoff(x) -> str:
    return "risk_on" if x else "risk_off"


def _freshness(data: dict, today: date, refreshed: dict | None) -> dict:
    lags = {SOURCE_NAMES[k]: trading_days_behind(data[k].index[-1], today) for k in SOURCE_NAMES
            if k in data and len(data[k])}
    missing = [SOURCE_NAMES[k] for k in SOURCE_NAMES if SOURCE_NAMES[k] not in lags]
    out = {"data_stale": any(v > STALE_TRADING_DAYS for v in lags.values()) or bool(missing),
           "trading_days_behind_by_source": lags}
    if missing:
        out["sources_missing"] = missing
    if data.get("breadth_source"):
        out |= data["breadth_source"]
    if refreshed and "failed" in refreshed.values():
        out["downloads_failed_using_cached_copy"] = [k for k, v in refreshed.items() if v == "failed"]
    return out


def _vote(name: str, df, value_col: str, extra=None) -> dict:
    t = VOTE_TEXT[name]
    if df is None or df["on"].dropna().empty:
        return {"state": None, "rule": t["rule"], "meaning": "Not enough data for this indicator."}
    s = df["on"].dropna()
    d = s.index[-1]
    st = _onoff(s.iloc[-1])
    return {"state": st, "value": _r(df.at[d, value_col], 3), "rule": t["rule"], "since": last_flip(df["on"]),
            "days_in_state": days_since_flip(df["on"]), "data_as_of": d.strftime("%Y-%m-%d"),
            **(extra(d) if extra else {}), "meaning": t[st]}


BREADTH_FIELDS = {"pct_above_50dma": "pct_above_50_day_average", "pct_above_200dma": "pct_above_200_day_average",
                  "new_high_52w": "new_52_week_highs", "new_low_52w": "new_52_week_lows",
                  "advancers": "stocks_up_on_the_day", "decliners": "stocks_down_on_the_day"}


def breadth_now(br: pd.DataFrame) -> dict:
    last = br.iloc[-1]
    out = {"data_as_of": br.index[-1].strftime("%Y-%m-%d"), "index_members_priced": int(last["members"])}
    for col, name in BREADTH_FIELDS.items():
        s = br[col].astype(float)
        out[name] = {"value": _r(last[col]), "percentile_since_1996": _r(100 * (s <= last[col]).mean(), 0),
                     "change_5_days": _r(last[col] - s.iloc[-6]) if len(s) > 5 else None,
                     "change_20_days": _r(last[col] - s.iloc[-21]) if len(s) > 20 else None}
    return out


def market_regime(data: dict, lookback_days: int = 0, today: date | None = None, refreshed: dict | None = None,
                  owners_regime: dict | None = None) -> dict:
    """The agent's market_regime tool. lookback_days > 0 adds that many days of history."""
    today = today or date.today()
    n = max(0, min(int(lookback_days or 0), 250))
    br = data.get("breadth")
    has_br = br is not None and not br.empty
    vl = vix_leg(data["vix"], data["vxv"]) if "vix" in data and "vxv" in data else None
    frames = {"high_low_index": breadth_leg(br) if has_br else None,
              "credit_spread_momentum": credit_leg(data["baa"]) if "baa" in data else None,
              "vix_term_structure": vl}
    votes = {
        "high_low_index": _vote("high_low_index", frames["high_low_index"], "value"),
        "credit_spread_momentum": _vote("credit_spread_momentum", frames["credit_spread_momentum"], "value"),
        "vix_term_structure": _vote("vix_term_structure", vl, "fast", lambda d: {
            "its_200_day_average": _r(vl.at[d, "slow"], 3), "vix_3_month_over_vix_today": _r(vl.at[d, "ratio"], 3)}),
    }
    n_on = sum(v["state"] == "risk_on" for v in votes.values())
    as_ofs = [v["data_as_of"] for v in votes.values() if v.get("data_as_of")]
    out = {"data_as_of": max(as_ofs) if as_ofs else None, **_freshness(data, today, refreshed),
           "three_risk_votes": {"on": f"{n_on} of 3", **votes}}

    if has_br:
        pt = participation_trend(br["pct_above_50dma"])
        st = _onoff(pt["on"].iloc[-1])
        out["participation_trend"] = {"state": st, "value": _r(pt["p"].iloc[-1]),
                                      "value_is": "5-day average of the % of S&P 500 stocks above their 50-day average",
                                      "off_below": LT_OFF, "on_above": LT_ON, "since": last_flip(pt["on"]),
                                      "days_in_state": days_since_flip(pt["on"]), "meaning": PARTICIPATION_TEXT[st]}
        frames["participation_trend"] = pt

    vix, vxv = data.get("vix"), data.get("vxv")
    pct50 = float(br["pct_above_50dma"].iloc[-1]) if has_br else None
    v = float(vix.iloc[-1]) if vix is not None and len(vix) else None
    v3 = float(vxv.iloc[-1]) if vxv is not None and len(vxv) else None
    ratio = v3 / v if v and v3 else None
    met = ([f"VIX above 3-month VIX ({v:.1f} > {v3:.1f}): VIX term structure in backwardation"] if ratio is not None and ratio < 1
           else []) + ([f"only {pct50:.1f}% of stocks above their 50-day average (under {WASHOUT_PCT50:.0f}%)"]
                       if pct50 is not None and pct50 < WASHOUT_PCT50 else [])
    out["washout"] = {"is_washout": bool(met), "conditions_met": met, "vix": _r(v), "vix_3_month": _r(v3),
                      "pct_above_50_day_average": _r(pct50),
                      "meaning": ("Capitulation: selling looks exhausted; historically a buying opportunity, not a sell signal."
                                  if met else "No capitulation: VIX term structure not in backwardation and at least "
                                  "25% of stocks above their 50-day.")}
    if owners_regime:
        out["owners_monthly_regime"] = {
            "month": owners_regime.get("month"), "stock_exposure": owners_regime.get("exposure"),
            "spy_12_month_return_beats_tbills": bool(owners_regime.get("abs_momentum")),
            "spy_above_10_month_average": bool(owners_regime.get("above_sma"))}
    if has_br:
        out["breadth_now"] = breadth_now(br)
    if n:
        cols = {k: (f["on"].dropna().astype(bool) if f is not None else None) for k, f in frames.items()}
        hist = pd.DataFrame({k: c for k, c in cols.items() if c is not None}).sort_index().ffill()
        if has_br:
            hist = hist.join(br[["pct_above_50dma", "pct_above_200dma"]], how="left")
            hist["new_highs_minus_lows"] = br["new_high_52w"] - br["new_low_52w"]
            hist = hist.loc[hist.index.isin(br.index)]
        rows = []
        for d, r in hist.tail(n).iterrows():
            row = {"date": d.strftime("%Y-%m-%d")}
            for k in frames:
                if k in r:
                    row[k] = None if pd.isna(r[k]) else _onoff(r[k])
            for k, name in (("pct_above_50dma", "pct_above_50_day_average"),
                            ("pct_above_200dma", "pct_above_200_day_average")):
                if k in r:
                    row[name] = _r(r[k])
            if "new_highs_minus_lows" in r and pd.notna(r["new_highs_minus_lows"]):
                row["new_highs_minus_lows"] = int(r["new_highs_minus_lows"])
            rows.append(row)
        out["history"] = rows
    return _grouped(out, votes, n_on)


def _grouped(out: dict, votes: dict, n_on: int) -> dict:
    """One labelled group per signal family, summary first, data freshness last. Industry-standard names."""
    on_names = [k for k, x in votes.items() if x["state"] == "risk_on"]
    on_txt = ", ".join(on_names) if on_names else "none"
    pt = {k: v for k, v in (out.get("participation_trend") or {}).items() if k != "what_it_is"}
    wo = out["washout"]
    cap = {"is_capitulation": wo["is_washout"], **{k: v for k, v in wo.items() if k not in ("is_washout", "what_it_is")}}
    own = out.get("owners_monthly_regime")
    fresh = {k: out[k] for k in ("data_as_of", "data_stale", "trading_days_behind_by_source", "sources_missing",
                                 "downloads_failed_using_cached_copy", "breadth_source", "breadth_history",
                                 "fallback_reason", "cross_check_warning") if k in out}
    pstate = (pt.get("state") or "unknown").replace("_", "-")
    summary = (f"Risk-on/risk-off composite: {n_on} of 3 indicators risk-on ({on_txt}). "
               f"Breadth participation regime: {pstate}. "
               f"Capitulation signal: {'yes' if cap['is_capitulation'] else 'no'}."
               + (f" Owners' trend-following rule: {own['stock_exposure']:.0%} equities."
                  if own and own.get("stock_exposure") is not None else "")
               + (" DATA STALE: check data_freshness." if fresh.get("data_stale") else ""))
    g = {"summary": summary,
         "risk_appetite_composite": {
             "what_it_is": "A risk-on/risk-off composite (a diffusion index of 3 regime indicators): more indicators "
                           "risk-on = higher risk appetite; scale exposure with it rather than treating it as "
                           "all-or-nothing.",
             "level": n_on, "reading": f"{n_on} of 3 risk-on", "how_to_read": LEVEL_TEXT[n_on], "indicators": votes},
         "breadth_participation_regime": {
             "what_it_is": "% of S&P 500 stocks above their 50-day moving average (5-day smoothed), with hysteresis: "
                           "risk-off below 40%, back on above 50%.", **pt} if pt else {"state": None},
         "capitulation_signal": {
             "what_it_is": "Oversold/capitulation: VIX term structure in backwardation (VIX above VIX3M) or under 25% "
                           "of stocks above their 50-day; historically a buying opportunity, not a sell signal.", **cap}}
    if own:
        g["owners_trend_following_rule"] = {
            "what_it_is": "The owners' live allocation rule: absolute (time-series) momentum, SPY's 12-month return "
                          "vs T-bills, plus a 10-month moving-average trend filter; 100/75/50% equities. This sets "
                          "actual exposure.",
            "month": own.get("month"), "equity_exposure": own.get("stock_exposure"),
            "absolute_momentum_spy_12m_beats_tbills": own.get("spy_12_month_return_beats_tbills"),
            "trend_filter_spy_above_10_month_ma": own.get("spy_above_10_month_average")}
    if "breadth_now" in out:
        g["market_breadth"] = {"what_it_is": "Raw S&P 500 breadth indicators with percentiles since 1996; context, "
                                             "not a signal.", **out["breadth_now"]}
    if "history" in out:
        rows = []
        for row in out["history"]:
            r = {"date": row["date"], "risk_appetite_level": sum(row.get(k) == "risk_on" for k in CHECKS)}
            r |= {("breadth_participation_regime" if k == "participation_trend" else k): v
                  for k, v in row.items() if k != "date"}
            rows.append(r)
        g["history"] = rows
    g["data_freshness"] = fresh
    return g


# --------------------------------------------------------------------------------------------
# Tool entry points (never raise)
# --------------------------------------------------------------------------------------------

def _data(settings: Settings | None, cutoff: str | None) -> tuple[dict, dict | None, date]:
    refreshed = None
    if not cutoff and cfg(settings).get("enabled", True):
        try:
            refreshed = refresh(settings)
        except Exception as exc:  # noqa: BLE001
            log.warning("breadth refresh failed: %s", exc)
    data = cut(load(settings), cutoff)
    today = pd.Timestamp(cutoff).date() if cutoff else date.today()
    return data, refreshed, today


def market_regime_tool(settings: Settings | None, lookback_days: int = 0, cutoff: str | None = None) -> dict:
    try:
        data, refreshed, today = _data(settings, cutoff)
        owners = None
        if not cutoff:
            try:
                from . import db, regime
                with db.connect() as conn:
                    owners = regime._last_regime(conn)
            except Exception:  # noqa: BLE001  (no database yet): leave it out
                owners = None
        return market_regime(data, lookback_days, today, refreshed, owners)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}", "data_freshness": {"data_as_of": None, "data_stale": True}}
