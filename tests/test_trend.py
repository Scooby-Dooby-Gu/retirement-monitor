"""Trend-following research signals (research/trend.py) and their backtests."""
import numpy as np
import pandas as pd

from research import trend, trend_backtest


def _px(daily, n=400, start=100.0):
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.Series(start * np.cumprod(np.full(n, 1 + daily)), index=idx)


def test_uptrend_all_votes_positive():
    px = _px(0.002)
    e, votes = trend.trend_exposure(px, px.index[-1])
    assert e == 1.0 and set(votes.values()) == {1}


def test_downtrend_zero_exposure():
    px = _px(-0.002)
    e, _ = trend.trend_exposure(px, px.index[-1])
    assert e == 0.0


def test_return_must_beat_cash():
    px = _px(0.0001)                      # about +2.5% a year: positive, but below 4% cash
    assert trend.tsmom_votes(px, px.index[-1], (12,), 0.04)[12] == 0
    assert trend.tsmom_votes(px, px.index[-1], (12,), 0.0)[12] == 1


def test_short_history_leaves_votes_out():
    px = _px(0.002, n=100)
    e, votes = trend.trend_exposure(px, px.index[-1])
    assert votes["r12m"] is None and votes["sma10m"] is None and e == 1.0


def test_faber_uses_month_end_closes():
    px = _px(0.0, n=300)
    px.iloc[-1] = 90                       # last close drops below a flat 10-month average
    assert trend.faber_vote(px, px.index[-1]) == 0


def test_panic_state_needs_bear_and_high_vol():
    rng = np.random.default_rng(0)
    n = 600
    r = np.r_[rng.normal(-0.0008, 0.005, n - 100), rng.normal(-0.001, 0.03, 100)]
    spy = pd.Series(100 * np.cumprod(1 + r), index=pd.bdate_range("2023-01-02", periods=n))
    assert trend.panic_state(spy, spy.index[-1]) is True
    assert trend.panic_state(spy.iloc[:300], spy.index[299]) is None


def test_relative_strength_terciles_and_targets():
    closes = pd.DataFrame({k: _px(d) for k, d in [("A", 0.002), ("B", 0.001), ("C", 0.0), ("D", -0.001),
                                                   ("E", -0.002), ("F", 0.0015)]})
    t = closes.index[-1]
    rs = trend.relative_strength(closes, t, list(closes))
    assert set(rs.index[rs.tercile == "bottom"]) == {"D", "E"}
    base = pd.Series(1 / 6, index=closes.columns)
    w, _ = trend.targets("relative_strength", closes, t, base)
    assert abs(w.sum() - 1) < 1e-9 and w["E"] < base["E"] < w["A"]


def test_vol_managed_never_levers_up():
    closes = pd.DataFrame({"A": _px(0.002), "SPY": _px(0.001)})
    base = pd.Series({"A": 1.0})
    w, notes = trend.targets("vol_managed", closes, closes.index[-1], base, sleeve_vol_hist=[])
    assert w.sum() <= 1.0 + 1e-9


def test_simulate_buy_hold_matches_stock():
    closes = pd.DataFrame({"A": _px(0.001)})
    res = trend_backtest.simulate(closes, ["A"], "buy_hold", "2024-06-03", cfg=trend.DEFAULTS | {"cost_bps": 0})
    nav = res["nav"]
    expected = closes["A"].loc["2024-06-03":] / closes["A"].loc["2024-06-03"]
    assert np.allclose(nav.values, expected.values)


def test_trend_blend_goes_to_cash_in_downtrend():
    closes = pd.DataFrame({"A": _px(-0.002)})
    res = trend_backtest.simulate(closes, ["A"], "trend_blend", "2025-01-02", cfg=trend.DEFAULTS | {"cost_bps": 0})
    assert res["avg_invested_pct"] < 5 and res["total_return_pct"] > 0
