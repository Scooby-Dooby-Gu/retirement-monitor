import numpy as np
import pandas as pd

from research.riskkit import data, harness
from research.riskkit.strategies.drawdown_control import DrawdownControl
from research.riskkit.strategies.vol_target import VolTarget


def test_vol_target_cuts_exposure_when_volatility_jumps():
    calm = data.synthetic(n_days=300, seed=7)
    rng = np.random.default_rng(0)
    wild = calm.copy()
    wild.iloc[-21:] = wild.iloc[-22].to_numpy() * np.cumprod(1 + rng.normal(0, 0.05, (21, calm.shape[1])), axis=0)
    s = VolTarget()
    assert s.exposure(wild, pd.Series(dtype=float)) < 0.5 * s.exposure(calm, pd.Series(dtype=float)) + 1e-9


def test_drawdown_control_math():
    s = DrawdownControl(max_drawdown=0.25, multiplier=4)
    peak_nav = pd.Series([1.0, 1.0])
    assert s.exposure(None, peak_nav) == 1.0                 # at a peak: 4 * 0.25 = 1.0
    down = pd.Series([1.0, 0.85])
    assert abs(s.exposure(None, down) - 4 * (0.85 - 0.75) / 0.85) < 1e-12
    assert s.exposure(None, pd.Series([1.0, 0.74])) == 0.0  # below the floor: all cash


def test_drawdown_control_limits_a_crash():
    px = data.synthetic(n_days=800, seed=2, crash_at=500)
    hold = harness.run(None, px, rebalance="daily")
    dd = harness.run(DrawdownControl(max_drawdown=0.25), px, rebalance="daily")
    assert dd.stats["max_drawdown_pct"] > hold.stats["max_drawdown_pct"]   # less negative
    assert dd.stats["max_drawdown_pct"] > -26                               # floor roughly holds with daily checks


def test_trend_ensemble_counts_up_lookbacks():
    from research.riskkit.strategies.trend_ensemble import TrendEnsemble
    idx = pd.bdate_range("2020-01-01", periods=300)
    up = pd.Series(np.linspace(100, 200, 300), index=idx)
    down = pd.Series(np.linspace(200, 100, 300), index=idx)
    late_dip = up.copy(); late_dip.iloc[-21:] = np.linspace(up.iloc[-22], up.iloc[-22] * 0.95, 21)
    px = pd.DataFrame({"UP": up, "DOWN": down, "DIP": late_dip})
    ex = TrendEnsemble().exposure(px, pd.Series(dtype=float))
    assert ex["UP"] == 1.0 and ex["DOWN"] == 0.0
    assert abs(ex["DIP"] - 2 / 3) < 1e-12          # 1 month down, 3 and 12 months still up


def _correlated_stress(n_days=1300, stress_days=30, seed=11):
    """Independent stocks, then a last stretch where they all fall together hard."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0003, 0.01, (n_days, 6))
    common = rng.normal(-0.01, 0.03, stress_days)
    r[-stress_days:] = common[:, None] + rng.normal(0, 0.003, (stress_days, 6))
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    return pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=list("ABCDEF"))


def test_turbulence_cuts_exposure_in_correlated_crash():
    from research.riskkit.strategies.turbulence import Turbulence
    px = _correlated_stress()
    s = Turbulence()
    assert s.exposure(px.iloc[:-30], pd.Series(dtype=float)) == 1.0
    assert s.exposure(px.iloc[:-20], pd.Series(dtype=float)) == 0.5    # ten days into the stress


def test_absorption_flags_when_one_factor_takes_over():
    from research.riskkit.strategies.absorption import Absorption, absorption_ratio
    rng = np.random.default_rng(0)
    indep = rng.normal(0, 0.01, (500, 10))
    one_factor = rng.normal(0, 0.02, (500, 1)) + rng.normal(0, 0.002, (500, 10))
    assert absorption_ratio(one_factor, 250) > 0.9 > absorption_ratio(indep, 250) + 0.5
    px = _correlated_stress(stress_days=40)
    s = Absorption()
    assert s.exposure(px.iloc[:-40], pd.Series(dtype=float)) == 1.0
    assert s.exposure(px, pd.Series(dtype=float)) == 0.5


def test_deflated_sharpe_penalizes_many_trials():
    from research.riskkit.metrics import deflated_sharpe
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0005, 0.01, 2500))      # about 0.8 annual Sharpe
    alone = deflated_sharpe(r, [0.05])
    mined = deflated_sharpe(r, list(rng.normal(0.0, 0.02, 200)))
    assert alone["dsr"] > 0.95 and mined["dsr"] < alone["dsr"]
