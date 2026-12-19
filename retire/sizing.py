"""How much to sell: fixed sizing methods computed in code, for Opus to choose from.

Opus decides SELL / TRIM / HOLD and picks one of these methods; the share counts in a TRIM plan come from here,
never from the model. Each method answers "how many shares of this holding should go?" with a standard rule:

  cap_to_limit        sell down to the single-holding weight limit (concentration cap)
  sector_cap          sell down until its sector is back under the sector limit
  risk_budget         sell until the holding's share of total portfolio risk is at most `max_risk_share_pct`
                      (marginal-contribution-to-risk budgeting, as allocators use)
  inverse_volatility  sell down to its inverse-volatility weight: each holding sized so calmer stocks get more
                      room and volatile ones less (a simple risk-parity rule)
  inverse_volatility_fast      the same, volatility as a zero-mean EWMA with a 20-day half-life (Harvey et al. 2018)
  inverse_volatility_downside  the same, volatility from down days only (semi-deviation x sqrt 2, past year;
                      Wang & Yan 2021)
  var_limit           sell until the portfolio's 1-day 95% VaR is back under the limit
  vol_spike           sell until the portfolio's recent volatility (exponentially weighted, 20-day half-life) is
                      back down to its own past-year volatility: trims only when risk has jumped (Harvey et al.
                      2018; Moreira & Muir 2017; tested in research/vol_backtest.py as rel_ewma20)
  tolerance_band      sell back to a target weight you set, once it drifts past a relative band (default 20%)
  scale_out_N         sell a fixed fraction (1/4, 1/3, 1/2): staged exits when the direction is unclear
  exit                sell everything

Every candidate reports shares by account (pro rata, whole shares), dollars, and the holding's weight, share of
risk, the sector weight and the portfolio VaR afterwards. Sale proceeds stay in the account as cash.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import escalate
from .config import Settings
from .portfolio import combined_holdings

DEFAULTS = {
    "methods": ["cap_to_limit", "sector_cap", "risk_budget", "inverse_volatility", "inverse_volatility_fast",
                "inverse_volatility_downside", "var_limit", "vol_spike",
                "tolerance_band", "scale_out", "exit"],
    "max_risk_share_pct": 25.0,
    "scale_out_fractions": [0.25, 0.33, 0.5],
    "target_weights": {},          # e.g. {TGT: 20, META: 20}; enables tolerance_band for those tickers
    "band_relative_pct": 20.0,
    "lookback_days": 252,
}


def cfg(settings: Settings) -> dict:
    return DEFAULTS | (settings.raw.get("sizing") or {})


class Book:
    """Share counts, prices and return history, with what-if math for selling some of one holding."""

    def __init__(self, settings: Settings, closes: pd.DataFrame, prices: dict[str, float] | None = None,
                 lookback: int = 252):
        self.s = settings
        h = combined_holdings(settings)
        self.tickers = [t for t in h if t in closes.columns]
        self.qty = {t: h[t]["qty"] for t in self.tickers}
        self.by_account = {t: h[t]["by_account"] for t in self.tickers}
        hist = closes.sort_index().ffill()[self.tickers].tail(lookback + 1)
        self.hist = hist
        self.rets = hist.pct_change().iloc[1:].dropna()
        self.cov = self.rets.cov().values * 252
        last = hist.iloc[-1]
        self.price = {t: float((prices or {}).get(t, last[t])) for t in self.tickers}
        self.cash = sum(settings.cash.values())
        self.vol = {t: float(self.rets[t].std() * math.sqrt(252)) for t in self.tickers}
        self.vol_fast = {t: math.sqrt(float((self.rets[t] ** 2).ewm(halflife=20).mean().iloc[-1]) * 252)
                         for t in self.tickers}
        self.vol_down = {t: math.sqrt(float((np.minimum(self.rets[t], 0) ** 2).mean()) * 2 * 252)
                         for t in self.tickers}

    def metrics(self, ticker: str, sell: float) -> dict:
        qty = dict(self.qty)
        qty[ticker] = max(qty[ticker] - sell, 0)
        values = np.array([qty[t] * self.price[t] for t in self.tickers])
        cash = self.cash + sell * self.price[ticker]
        total = values.sum() + cash
        w = values / total
        var_p = float(w @ self.cov @ w)
        contrib = ((w * (self.cov @ w)) / var_p * 100 if var_p > 0 else np.zeros(len(w))) if math.isfinite(var_p) \
            else np.full(len(w), np.nan)     # a NaN/inf price: no share of risk, so no rule passes
        i = self.tickers.index(ticker)
        sector = self.s.benchmark(ticker)
        sector_w = sum(w[j] for j, t in enumerate(self.tickers) if self.s.benchmark(t) == sector) * 100
        # Historical 1-day 95% VaR of the whole portfolio (cash = no risk), as % of the total. Today's positions at
        # today's prices (self.price, which may override the last close) replayed over the past returns, so these
        # history-based figures describe the same book as the weights above.
        port = sum(qty[t] * self.hist[t] * self._scale(t) for t in self.tickers) + cash
        pr = port.pct_change().dropna()
        var = float(-np.quantile(pr, 0.05) * 100) if len(pr) > 20 else float("nan")
        # Recent volatility: zero-mean EWMA of daily returns, 20-day half-life (Harvey et al. 2018's default).
        fast = math.sqrt(float((pr ** 2).ewm(halflife=20).mean().iloc[-1]) * 252) * 100 if len(pr) > 20 else float("nan")
        return {"weight_pct": float(w[i] * 100), "share_of_risk_pct": float(contrib[i]), "sector_weight_pct": float(sector_w),
                "portfolio_var95_1d_pct": var, "portfolio_vol_pct": math.sqrt(var_p) * 100,
                "portfolio_vol_recent_pct": fast}

    def _scale(self, t: str) -> float:
        last = float(self.hist[t].iloc[-1])
        return self.price[t] / last if math.isfinite(last) and last > 0 else 1.0

    def shares_for(self, ticker: str, ok) -> int | None:
        """Fewest whole shares to sell so that ok(metrics) is true (binary search; metrics move one way).

        None when even selling the whole position doesn't meet the rule, or the metric can't be computed
        (NaN never passes ok): "can't be done by selling this stock" is not the same as "sell it all".
        """
        lo, hi = 0, int(self.qty[ticker])
        if ok(self.metrics(ticker, 0)):
            return 0
        if not ok(self.metrics(ticker, hi)):
            return None
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if ok(self.metrics(ticker, mid)) else (mid, hi)
        return hi

    def split(self, ticker: str, shares: int) -> dict[str, int]:
        """Pro rata across accounts, whole shares, never more than an account holds."""
        held = self.by_account[ticker]
        total = sum(held.values())
        if not total or shares <= 0:
            return {}
        exact = {a: shares * q / total for a, q in held.items()} if total else {}
        out = {a: int(math.floor(x)) for a, x in exact.items()}
        rest = shares - sum(out.values())
        for a in sorted(held, key=lambda a: -(exact[a] - out[a])):   # largest remainder first
            if rest <= 0:
                break
            if out[a] < held[a]:
                out[a] += 1
                rest -= 1
        return {a: n for a, n in out.items() if n}


def candidates(settings: Settings, closes: pd.DataFrame, ticker: str, prices: dict[str, float] | None = None,
               alias: dict[str, str] | None = None) -> dict:
    """Every sizing method's answer for one holding."""
    c, lim = cfg(settings), escalate.cfg(settings)
    b = Book(settings, closes, prices, c["lookback_days"])
    if ticker not in b.tickers:
        raise ValueError(f"{ticker} is not a holding")
    now = b.metrics(ticker, 0)
    out: dict[str, dict] = {}

    def add(name, shares, rule, note=None):
        if shares is None or not math.isfinite(b.price[ticker]):
            out[name] = {"rule": rule, "shares_to_sell": None, "feasible": False, "by_account": {},
                         "note": "selling all of this holding still doesn't meet this rule, or the figure "
                                 "can't be computed from the price history; not usable as a sizing method"}
            return
        shares = int(min(max(shares, 0), b.qty[ticker]))
        after = b.metrics(ticker, shares)
        out[name] = {"rule": rule, "shares_to_sell": shares,
                     "by_account": {(alias or {}).get(a, a): n for a, n in b.split(ticker, shares).items()},
                     "proceeds_usd": round(shares * b.price[ticker]),
                     "after": {k: round(v, 1) for k, v in after.items()}} | ({"note": note} if note else {})

    methods = c["methods"]
    if "cap_to_limit" in methods:
        cap = lim["max_holding_weight_pct"]
        add("cap_to_limit", b.shares_for(ticker, lambda m: m["weight_pct"] <= cap),
            f"sell down to the {cap:.0f}% single-holding limit")
    if "sector_cap" in methods:
        cap = lim["max_sector_weight_pct"]
        add("sector_cap", b.shares_for(ticker, lambda m: m["sector_weight_pct"] <= cap),
            f"sell this holding until its sector is under the {cap:.0f}% limit",
            None if now["sector_weight_pct"] <= cap else "selling only this stock; other holdings in the sector also count")
    if "risk_budget" in methods:
        cap = c["max_risk_share_pct"]
        add("risk_budget", b.shares_for(ticker, lambda m: m["share_of_risk_pct"] <= cap),
            f"sell until it carries at most {cap:.0f}% of the portfolio's total risk")
    invested = sum(b.qty[t] * b.price[t] for t in b.tickers)
    for name, vols, how in [("inverse_volatility", b.vol, "past-year volatility"),
                            ("inverse_volatility_fast", b.vol_fast, "recent volatility, 20-day half-life"),
                            ("inverse_volatility_downside", b.vol_down, "past-year downside volatility")]:
        if name not in methods:
            continue
        inv = {t: 1 / v for t, v in vols.items() if v > 0}
        if ticker not in inv:
            add(name, None, "inverse-volatility weight")
            continue
        target = inv[ticker] / sum(inv.values()) * invested / (invested + b.cash) * 100
        add(name, b.shares_for(ticker, lambda m, x=target: m["weight_pct"] <= x + 1e-9),
            f"sell down to its inverse-volatility weight by {how}, {target:.1f}% (more volatile = smaller)")
    if "var_limit" in methods:
        cap = lim["max_var_1d_pct"]
        add("var_limit", b.shares_for(ticker, lambda m: m["portfolio_var95_1d_pct"] <= cap),
            f"sell until the portfolio's 1-day 95% VaR is under {cap:.1f}%")
    if "vol_spike" in methods:
        cap = now["portfolio_vol_pct"]
        add("vol_spike", b.shares_for(ticker, lambda m: m["portfolio_vol_recent_pct"] <= cap + 1e-9),
            f"sell until the portfolio's recent volatility ({now['portfolio_vol_recent_pct']:.1f}% now) is back to "
            f"its past-year level, {cap:.1f}%",
            None if now["portfolio_vol_recent_pct"] <= cap else "risk has jumped; only this holding's sale counts")
    if "tolerance_band" in methods and ticker in (c["target_weights"] or {}):
        tgt = float(c["target_weights"][ticker])
        upper = tgt * (1 + c["band_relative_pct"] / 100)
        shares = 0 if now["weight_pct"] <= upper else b.shares_for(ticker, lambda m: m["weight_pct"] <= tgt)
        add("tolerance_band", shares, f"if above {upper:.1f}% (target {tgt:.0f}% + {c['band_relative_pct']:.0f}%), "
            f"sell back to the {tgt:.0f}% target")
    if "scale_out" in methods:
        for f in c["scale_out_fractions"]:
            add(f"scale_out_{round(f * 100)}", round(b.qty[ticker] * f), f"sell {f:.0%} of the position")
    if "exit" in methods:
        add("exit", b.qty[ticker], "sell the whole position")
    return {"ticker": ticker, "shares_held": b.qty[ticker], "price": round(b.price[ticker], 2),
            "now": {k: round(v, 1) for k, v in now.items()},
            "limits": {"holding_pct": lim["max_holding_weight_pct"], "sector_pct": lim["max_sector_weight_pct"],
                       "var_1d_pct": lim["max_var_1d_pct"], "risk_share_pct": c["max_risk_share_pct"]},
            "methods": out,
            "how_to_use": "Pick the method whose rule fits the situation and name it in the plan "
                          "step's method. The plan uses that method's share counts. A method showing 0 shares "
                          "means its rule is already met. A method with feasible: false can't be met by selling this "
                          "holding alone and can't be used."}
