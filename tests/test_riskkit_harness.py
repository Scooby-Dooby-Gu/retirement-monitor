import numpy as np
import pandas as pd
import pytest

from research.riskkit import data, harness
from research.riskkit.base import PaperRef, Strategy


class Fixed(Strategy):
    name = "fixed"
    paper = PaperRef("x", "x", "x", 2000, "http://x", "x")

    def __init__(self, x):
        super().__init__()
        self.x = x

    def exposure(self, prices, nav):
        return self.x


def test_buy_hold_matches_single_asset():
    px = data.synthetic(n_days=300, symbols=1, seed=3)
    res = harness.run(None, px, cost_bps=0)
    expect = px.iloc[:, 0] / px.iloc[0, 0]
    assert np.allclose(res.nav.to_numpy(), expect.to_numpy())


def test_zero_exposure_earns_cash_rate():
    px = data.synthetic(n_days=253, seed=4)
    res = harness.run(Fixed(0.0), px, cost_bps=0, rf_annual=0.04, rebalance="daily")
    assert res.nav.iloc[-1] == pytest.approx(1.04, rel=1e-3)


def test_costs_are_charged():
    px = data.synthetic(n_days=300, seed=5)
    free = harness.run(Fixed(0.5), px, cost_bps=0, rebalance="daily")
    paid = harness.run(Fixed(0.5), px, cost_bps=50, rebalance="daily")
    assert paid.nav.iloc[-1] < free.nav.iloc[-1]


def test_late_listing_joins_on_first_price():
    px = data.synthetic(n_days=100, symbols=2, seed=6)
    px.iloc[:50, 1] = np.nan
    res = harness.run(None, px, rebalance="monthly", cost_bps=0)
    assert np.isfinite(res.nav).all()


def test_retire_db_loader_reads_both_tables(tmp_path):
    import sqlite3
    db = tmp_path / "retire.db"
    con = sqlite3.connect(db)
    con.executescript("""
      CREATE TABLE prices (symbol TEXT, date TEXT, close REAL);
      CREATE TABLE ohlc (symbol TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, adj_close REAL, volume REAL);
      INSERT INTO ohlc VALUES ('AAA','2026-01-02',1,1,1,10,9.5,0), ('AAA','2026-01-05',1,1,1,11,NULL,0);
      INSERT INTO prices VALUES ('AAA','2026-01-02',99), ('BBB','2026-01-02',20);
    """)
    con.commit(); con.close()
    px = data.load_retire_db(db)
    assert px.loc["2026-01-02", "AAA"] == 9.5      # ohlc adj_close wins over prices
    assert px.loc["2026-01-05", "AAA"] == 11       # falls back to close
    assert px.loc["2026-01-02", "BBB"] == 20       # prices table fills missing symbols
