"""Alternative trend methods (research/trend_alt.py) on synthetic prices."""
import numpy as np
import pandas as pd

from research import trend_alt as ta


def _closes(path_a, path_spy):
    idx = pd.bdate_range("2020-01-01", periods=len(path_a))
    return pd.DataFrame({"AAA": path_a, "SPY": path_spy}, index=idx)


def _trend(daily, n):
    return 100 * np.cumprod(np.full(n, 1 + daily))


def test_market_regime_goes_to_cash_when_market_falls():
    up, down = _trend(0.001, 400), _trend(-0.002, 300)
    spy = np.concatenate([up, up[-1] * down / 100])
    c = _closes(spy, spy)
    res = ta.simulate(c, ["AAA"], "market_regime", str(c.index[300].date()))
    assert res["invested_pct"] < 80          # out for most of the fall
    bh = ta.simulate(c, ["AAA"], "buy_hold", str(c.index[300].date()))
    assert res["max_dd_pct"] > bh["max_dd_pct"]


def test_stop_reentry_exits_then_comes_back():
    rng = np.random.default_rng(0)
    r = np.concatenate([rng.normal(0.001, 0.01, 300), np.full(60, -0.01), np.full(200, 0.004)])
    a = 100 * np.cumprod(1 + r)
    c = _closes(a, _trend(0.0005, len(a)))
    res = ta.simulate(c, ["AAA"], "stop_reentry", str(c.index[200].date()))
    nav = res["nav"]
    assert 0 < res["invested_pct"] < 100
    assert nav.iloc[-1] > nav.loc[c.index[400]]   # back in for the recovery


def test_tsmom_exposure_tracks_trend_strength():
    c = _closes(_trend(-0.002, 400), _trend(0.001, 400))
    down = ta.simulate(c, ["AAA"], "tsmom_trend", str(c.index[300].date()))
    c2 = _closes(_trend(0.002, 400), _trend(0.001, 400))
    up = ta.simulate(c2, ["AAA"], "tsmom_trend", str(c2.index[300].date()))
    assert down["invested_pct"] < 5 and up["invested_pct"] > 95


def test_sma50_daily_sells_in_market_wide_fall_without_alerts():
    up, down = _trend(0.001, 300), _trend(-0.003, 120)
    a = np.concatenate([up, up[-1] * down / 100])
    c = _closes(a, a)                            # stock falls exactly with the market: no abnormal alert
    start = str(c.index[250].date())
    live = ta.simulate(c, ["AAA"], "live_rule", start, alerts=set())
    daily = ta.simulate(c, ["AAA"], "ma_daily", start, alerts=set())
    assert live["max_dd_pct"] < -25              # the live rule never fires
    assert daily["max_dd_pct"] > -10             # the daily check is out early
