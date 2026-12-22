"""snapshots.py: the nightly record of holdings, late runs, late fills and unexplained changes."""
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from retire import config, db, market, scheduler, snapshots, trades

ET = ZoneInfo("America/New_York")
TUE, WED = "2026-12-22", "2026-12-23"
CLOSES = {"AAA": {"2026-12-21": 9.0, TUE: 10.0, WED: 11.0, "2026-12-24": 12.0},
          "BBB": {"2026-12-21": 19.0, TUE: 20.0, WED: 21.0, "2026-12-24": 22.0},
          "SPY": {"2026-12-21": 499.0, TUE: 500.0, WED: 501.0, "2026-12-24": 502.0}}


@pytest.fixture
def px(tmpdb, monkeypatch):
    """Prices the fake market returns; a test can remove or change them. No bars after `px['today']`."""
    data = {s: dict(v) for s, v in CLOSES.items()} | {"today": "2026-12-24"}

    def fetch(symbols, start):
        out = {}
        for s in symbols:
            days = {d: c for d, c in data.get(s, {}).items() if start <= d <= data["today"]}
            if days:
                out[s] = pd.DataFrame({"close": list(days.values())}, index=pd.to_datetime(list(days)))
        return out
    monkeypatch.setattr(market, "fetch_ohlc", fetch)
    return data


def _s(a=10.0, cash=100.0, b=0.0, start=TUE):
    pos = [config.Position("owner_a", "A", t, q, 1.0) for t, q in (("AAA", a), ("BBB", b)) if q]
    pos.append(config.Position("owner_b", "B", "AAA", 5.0, 1.0))
    return config.Settings(raw={"schedule": {"timezone": "America/New_York", "check_times": [], "recap_day": 1,
                                             "recap_time": "08:00"},
                                "snapshots": {"enabled": True, "time": "16:45", "start": start}},
                           positions=pos, cash={"owner_a": cash, "owner_b": 50.0})


def _at(day, hhmm="16:50"):
    return datetime.fromisoformat(f"{day}T{hhmm}").replace(tzinfo=ET)


def _run(px, s, day, hhmm="16:50", taken=None):
    px["today"] = day
    return snapshots.run(s, _at(day, hhmm), taken)


def _trade(day, action, shares, price, ticker="AAA", created=None):
    with db.connect() as conn:
        i = trades.add(conn, date=day, account="owner_a", ticker=ticker, action=action, shares=shares, price=price)
        if created:
            conn.execute("UPDATE trades SET created_at = ? WHERE id = ?", (created, i))


def _book(day):
    with db.connect() as conn:
        return snapshots._stored_book(conn, day)


def _check():
    with db.connect() as conn:
        return snapshots.check(conn)


def test_due_days(tmpdb):
    s = _s()
    assert snapshots.due(s, _at(TUE, "16:30")) == []                       # before the close is in
    assert snapshots.due(s, _at(TUE)) == [TUE]
    assert snapshots.due(s, _at(WED, "09:00")) == [TUE]                    # slept through the evening
    assert snapshots.due(s, _at("2026-12-28", "09:00")) == [TUE, WED, "2026-12-24"]   # Christmas and the weekend
    assert len(snapshots.due(_s(start=None), _at(TUE))) <= 23              # capped, not since the beginning
    assert snapshots.due(config.Settings(raw={}, positions=[], cash={}), _at(TUE)) == []


def test_a_snapshot_stores_shares_cash_prices_and_value(px):
    assert _run(px, _s(), TUE)["taken"] == [TUE]
    with db.connect() as conn:
        (row,) = snapshots.report(conn)
        pos = conn.execute("SELECT * FROM snapshot_positions WHERE account = 'owner_a'").fetchall()
    assert row["accounts"]["owner_a"] == {"cash": 100.0, "stock_value": 100.0, "total_value": 200.0}
    assert row["total"] == 300.0 and row["spy_close"] == 500.0             # owner_b: 5 x 10 + 50
    assert [(p["ticker"], p["qty"], p["close"], p["value"]) for p in pos] == [("AAA", 10.0, 10.0, 100.0)]


def test_a_late_run_undoes_the_next_days_fill(px):
    # Held 10 AAA on Tuesday; sold 4 at $11 on Wednesday morning, recorded before Tuesday's snapshot was taken.
    _trade(WED, "sell", 4, 11.0)
    assert _run(px, _s(a=6, cash=144), WED, "11:00")["taken"] == [TUE]
    assert _book(TUE)["owner_a"] == {"cash": 100.0, "qty": {"AAA": 10.0}}
    _run(px, _s(a=6, cash=144), WED)
    assert _book(WED)["owner_a"] == {"cash": 144.0, "qty": {"AAA": 6.0}}
    assert _check() == []


def test_a_fill_reported_after_the_snapshot_corrects_it(px):
    _run(px, _s(), TUE, taken="2026-12-22T21:50:00+00:00")
    # That night the owner reports Tuesday's trades: sold 4 AAA at $10, bought 1 BBB at $20.
    _trade(TUE, "sell", 4, 10.0, created="2026-12-23T01:00:00+00:00")
    _trade(TUE, "buy", 1, 20.0, "BBB", created="2026-12-23T01:00:00+00:00")
    s = _s(a=6, b=1, cash=120)
    assert _run(px, s, WED, taken="2026-12-23T21:50:00+00:00")["corrected"] == [TUE]
    assert _book(TUE)["owner_a"] == {"cash": 120.0, "qty": {"AAA": 6.0, "BBB": 1.0}}
    with db.connect() as conn:
        assert snapshots.report(conn)[0]["accounts"]["owner_a"]["total_value"] == 200.0   # 60 + 20 + 120
    assert _check() == []
    assert _run(px, s, "2026-12-24", taken="2026-12-24T21:50:00+00:00")["corrected"] == []   # once only


def test_a_fill_already_in_the_file_is_not_counted_twice(px):
    # portfolio.yaml was edited just before the snapshot, the trade logged just after.
    _run(px, _s(a=6, cash=140), TUE, taken="2026-12-22T21:50:00+00:00")
    _trade(TUE, "sell", 4, 10.0, created="2026-12-22T21:51:00+00:00")
    assert _run(px, _s(a=6, cash=140), WED, taken="2026-12-23T21:50:00+00:00")["corrected"] == []
    assert _book(TUE)["owner_a"] == {"cash": 140.0, "qty": {"AAA": 6.0}}


def test_unrecorded_changes_are_named_until_recorded(px):
    _run(px, _s(), TUE)
    out = _run(px, _s(a=12, cash=578), WED)          # +2 AAA at $11 and a $500 deposit, neither recorded
    assert out["unexplained"] == [f"{WED} owner_a: AAA +2 shares", f"{WED} owner_a: cash +$478.00"]
    _trade(WED, "buy", 2, 11.0)
    assert _check() == [f"{WED} owner_a: cash +$500.00"]
    with db.connect() as conn:
        snapshots.add_flow(conn, date=WED, account="owner_a", kind="deposit", amount=500)
    assert _check() == []
    assert _run(px, _s(a=12, cash=578), "2026-12-24")["corrected"] == []   # both were in the file already


def test_a_deposit_reported_late_corrects_the_snapshot(px):
    _run(px, _s(), TUE, taken="2026-12-22T21:50:00+00:00")
    with db.connect() as conn:
        snapshots.add_flow(conn, date=TUE, account="owner_a", kind="withdrawal", amount=30)
        conn.execute("UPDATE cash_flows SET created_at = '2026-12-23T01:00:00+00:00'")
    assert _run(px, _s(cash=70), WED, taken="2026-12-23T21:50:00+00:00")["corrected"] == [TUE]
    assert _book(TUE)["owner_a"]["cash"] == 70.0 and _check() == []


def test_missing_prices_and_surprise_closures(px):
    del px["AAA"][TUE]
    out = _run(px, _s(), TUE)
    assert out["status"] == "partial" and out["taken"] == [] and "AAA" in out["errors"][0]
    assert _run(px, _s(), WED, "09:00")["taken"] == [TUE]                  # a gap in the past uses the last close
    with db.connect() as conn:
        assert snapshots.report(conn)[0]["accounts"]["owner_a"]["stock_value"] == 90.0
    del px["SPY"][WED]                                                     # the market never opened on Wednesday
    out = _run(px, _s(), "2026-12-24")
    assert (out["status"], out["closed"], out["taken"]) == ("ok", [WED], ["2026-12-24"])


def test_add_flow_rejects_bad_input(tmpdb):
    with db.connect() as conn:
        for kw in ({"kind": "gift", "amount": 1}, {"kind": "deposit", "amount": -1}):
            with pytest.raises(ValueError):
                snapshots.add_flow(conn, date=TUE, account="owner_a", **kw)


def test_tick_takes_it_once_with_fresh_holdings(px, monkeypatch):
    monkeypatch.setattr(scheduler, "JOBS", [j for j in scheduler.JOBS if j.kind == "snapshot"])
    monkeypatch.setattr(scheduler.notify, "flush_outbox", lambda: {"sent": [], "gave_up": []})
    monkeypatch.setattr(scheduler, "load_settings", lambda: _s(a=7))       # the file changed since the tick began
    px["today"] = TUE
    scheduler.tick(_s(), _at(TUE))
    scheduler.tick(_s(), _at(TUE, "17:05"))
    assert _book(TUE)["owner_a"]["qty"] == {"AAA": 7.0}
    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs WHERE kind = 'snapshot'").fetchone()[0] == 1
