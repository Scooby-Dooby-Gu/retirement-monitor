"""Rules every registered strategy must pass. A new strategy gets these for free."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from research.riskkit import all_strategies, data, harness

STRATS = all_strategies()
INDEX = {p["key"] for p in yaml.safe_load((Path(__file__).parents[1] / "research" / "riskkit" / "papers" / "index.yaml").read_text())}


@pytest.fixture(scope="module")
def prices():
    return data.synthetic(n_days=1400, seed=1, crash_at=1150)


@pytest.mark.parametrize("name", STRATS)
def test_has_paper_listed_in_index(name):
    pr = STRATS[name].paper
    assert pr.key in INDEX, f"add {pr.key} to papers/index.yaml"
    assert pr.url.startswith("http") and pr.year > 1900 and pr.finding


@pytest.mark.parametrize("name", STRATS)
def test_no_lookahead(name, prices):
    """Scrambling every price after day t must not change the answer at t."""
    s = STRATS[name]()
    t = 1250
    hist = prices.iloc[: t + 1]
    nav = pd.Series(np.linspace(1, 0.9, t + 1), index=hist.index)
    before = s.exposure(hist, nav)
    future = prices.copy()
    future.iloc[t + 1:] *= np.random.default_rng(9).uniform(0.5, 1.5, future.iloc[t + 1:].shape)
    after = s.exposure(future.iloc[: t + 1], nav)
    assert np.allclose(np.asarray(before, float), np.asarray(after, float))


@pytest.mark.parametrize("name", STRATS)
def test_exposure_in_range_and_runs(name, prices):
    res = harness.run(STRATS[name](), prices, rebalance="weekly")
    assert res.exposure.between(0, 1.0 + 1e-9).all()
    assert np.isfinite(res.nav).all() and (res.nav > 0).all()
