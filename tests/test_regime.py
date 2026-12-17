"""Monthly market regime (half step) and 50-day buy-back signals (retire/regime.py)."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from retire import config, db, notify, regime


@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(notify, "OUT_DIR", tmp_path)
    sent = []
    monkeypatch.setattr(notify, "deliver", lambda subject, html, kind, dry_run=False: sent.append((subject, html, kind))
                        or "sent")
    return sent


def _series(daily, n=400, start="2025-06-02"):
    idx = pd.bdate_range(start, periods=n)
    return pd.Series(100 * np.cumprod(np.full(n, 1 + daily)), index=idx)


def _settings():
    raw = {"securities": {"AAA": {"benchmark": "SPY"}}, "market_benchmarks": ["SPY"],
           "schedule": {"timezone": "America/New_York"}}
    pos = [config.Position("acct1", "Owner A", "AAA", 101, 1000), config.Position("acct2", "Owner B", "AAA", 7, 100)]
    return config.Settings(raw=raw, positions=pos, cash={"acct1": 0.0, "acct2": 0.0})


def test_votes_and_exposure():
    up = _series(0.001)
    v = regime.regime_votes(up, up.index[-1], 0.04)
    assert v["abs_momentum"] == 1 and v["above_sma"] == 1 and regime.exposure(v) == 1.0
    down = _series(-0.001)
    v = regime.regime_votes(down, down.index[-1], 0.04)
    assert regime.exposure(v) == 0.5
    assert regime.exposure({"abs_momentum": 1, "above_sma": 0}) == 0.75
    assert regime.exposure({"abs_momentum": None, "above_sma": None}) == 1.0


def test_tbill_return_from_irx_and_fallback():
    irx = pd.Series(4.0, index=pd.bdate_range("2025-01-01", periods=300))
    assert abs(regime.tbill_return_12m(irx, irx.index[-1], 0.01) - 0.0408) < 0.001
    assert regime.tbill_return_12m(None, irx.index[-1], 0.03) == 0.03


def test_last_completed_month_end_skips_current_month():
    px = _series(0.0, n=60, start="2026-10-01")
    me = regime.last_completed_month_end(px, date(2026, 12, 12))
    assert me == pd.Timestamp("2026-11-30")


def test_scale_shares_rounds_down():
    rows = regime.scale_shares(_settings(), {"AAA": 10.0}, 0.5)
    assert {(r["account"], r["delta"]) for r in rows} == {("acct1", -50), ("acct2", -3)}
    rows = regime.scale_shares(_settings(), {"AAA": 10.0}, 2.0)
    assert {r["delta"] for r in rows} == {101, 7}


def test_buyback_signal_from_the_crossing_day_for_a_few_closes():
    px = pd.Series(np.r_[np.full(60, 100.0), np.linspace(99, 80, 20), np.linspace(81, 101, 21)],
                   index=pd.bdate_range("2026-06-01", periods=101))
    closes = pd.DataFrame({"AAA": px})
    sells = [{"alert_id": 1, "date": str(px.index[65].date()), "ticker": "AAA"}]
    # find the first close above the 50-day average after the sell, and cut the history there
    ma = px.rolling(50).mean()
    cross = [d for d in px.index[66:] if px[d] > ma[d]][0]
    today = cross.date()
    hit = regime.buyback_signals(sells, closes.loc[:cross], today)
    assert len(hit) == 1 and hit[0]["date"] == str(cross.date())
    i = px.index.get_loc(cross)
    nxt = px.index[i + 1]                       # a missed day: still signalled (run() emails it once)
    assert regime.buyback_signals(sells, closes.loc[:nxt], nxt.date())[0]["date"] == str(cross.date())
    late = px.index[i + regime.BUYBACK_GRACE_BARS]
    assert regime.buyback_signals(sells, closes.loc[:late], late.date()) == []


def test_run_monthly_then_change(tmpdb):
    s = _settings()
    up = _series(0.001, n=400, start="2025-06-02")
    closes = pd.DataFrame({"SPY": up, "AAA": up})
    with db.connect():
        pass
    out = regime.run(s, today=date(2026, 12, 12), closes=closes)
    assert out["regime"]["exposure"] == 1.0 and "first" not in out
    assert len(tmpdb) == 1 and "unchanged" in tmpdb[0][0]
    # same month again: nothing new
    out = regime.run(s, today=date(2026, 12, 15), closes=closes)
    assert "regime" not in out and len(tmpdb) == 1
    # next month the market has fallen: 50%, halve every holding
    down = pd.concat([up, _series(-0.004, n=60, start=str((up.index[-1] + pd.Timedelta(days=3)).date())) * up.iloc[-1] / 100])
    closes = pd.DataFrame({"SPY": down, "AAA": down})
    out = regime.run(s, today=(down.index[-1] + pd.Timedelta(days=40)).date(), closes=closes)
    assert out["regime"]["exposure"] == 0.5 and out["regime"]["previous"] == 1.0
    assert "CHANGED" in tmpdb[-1][0] and "-50 sh" in tmpdb[-1][1]


def test_run_sends_buyback_for_momentum_sell(tmpdb):
    s = _settings()
    px = pd.Series(np.r_[np.full(60, 100.0), np.linspace(99, 80, 20), np.linspace(81, 101, 21)],
                   index=pd.bdate_range("2026-06-01", periods=101))
    ma = px.rolling(50).mean()
    cross = [d for d in px.index[66:] if px[d] > ma[d]][0]
    closes = pd.DataFrame({"AAA": px.loc[:cross], "SPY": px.loc[:cross]})
    with db.connect() as conn:
        aid = db.save_alert(conn, str(px.index[65].date()), "AAA", -6.0, -5.0, -3.0, True, None)
        conn.execute("INSERT INTO decisions(alert_id, model, decision, mode, created_at) "
                     "VALUES (?, 'momentum', 'SELL', 'live', 'x')", (aid,))
    out = regime.run(s, today=cross.date(), closes=closes)
    assert [b["ticker"] for b in out["buybacks"]] == ["AAA"]
    assert any("back above its 50-day" in x[0] for x in tmpdb)
    out = regime.run(s, today=cross.date(), closes=closes)
    assert out["buybacks"] == []
    nxt = px.index[px.index.get_loc(cross) + 1]          # the next day: already sent, not again
    out = regime.run(s, today=nxt.date(), closes=pd.DataFrame({"AAA": px.loc[:nxt], "SPY": px.loc[:nxt]}))
    assert out["buybacks"] == []


def test_run_sends_a_missed_buyback_the_next_day(tmpdb):
    s = _settings()
    px = pd.Series(np.r_[np.full(60, 100.0), np.linspace(99, 80, 20), np.linspace(81, 101, 21)],
                   index=pd.bdate_range("2026-06-01", periods=101))
    ma = px.rolling(50).mean()
    cross = [d for d in px.index[66:] if px[d] > ma[d]][0]
    nxt = px.index[px.index.get_loc(cross) + 1]          # the job didn't run on the crossing day
    with db.connect() as conn:
        aid = db.save_alert(conn, str(px.index[65].date()), "AAA", -6.0, -5.0, -3.0, True, None)
        conn.execute("INSERT INTO decisions(alert_id, model, decision, mode, created_at) "
                     "VALUES (?, 'momentum', 'SELL', 'live', 'x')", (aid,))
    out = regime.run(s, today=nxt.date(), closes=pd.DataFrame({"AAA": px.loc[:nxt], "SPY": px.loc[:nxt]}))
    assert [b["ticker"] for b in out["buybacks"]] == ["AAA"]
