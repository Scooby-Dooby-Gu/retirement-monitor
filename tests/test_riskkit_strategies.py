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
