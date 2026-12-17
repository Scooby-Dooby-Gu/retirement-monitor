import pandas as pd
import pytest

from retire import db, notify, trades


@pytest.fixture
def tdb(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")


def _closes(n=70, start=100.0, step=1.0):
    idx = pd.bdate_range("2026-12-01", periods=n)
    return pd.DataFrame({"ORCL": [start + i * step for i in range(n)], "SPY": 500.0}, index=idx)


def _plan(conn):
    plan = {"plan": {"summary": "trim", "revisit_if": "", "steps": [
        {"ticker": "ORCL", "action": "trim", "shares": 25.0, "account": "A", "why": ""},
        {"ticker": "ORCL", "action": "trim", "shares": 38.0, "account": "B", "why": ""},
        {"ticker": "ORCL", "action": "hold", "why": ""}]},
        "accounts": {"A": "owner_a", "B": "owner_b"}}
    return db.save_plan(conn, "alert", None, "ORCL", "TRIM", 0.47, plan, [])


def test_sale_effect_and_frozen_marks(tdb):
    closes = _closes()                      # rises $1 a day from $100 on 2026-12-01
    with db.connect() as conn:
        pid = _plan(conn)
        ids = trades.from_plan(conn, db.get_plan(conn, pid), {"ORCL": 100.0}, "2026-12-01", note="why")
    assert len(ids) == 2                    # the hold step is skipped
    assert trades.mark(closes) == 6         # 5, 20, 60 days for each trade
    assert trades.mark(closes) == 0         # frozen: not marked twice
    rows = trades.report(None, closes)
    r = rows[0]
    assert (r["account"], r["shares"], r["note"]) == ("owner_a", 25.0, "why")
    # 5 trading days later ORCL is $105: kept shares worth 25*105, the sale raised 25*100, so it cost $125
    assert r["marks"][5]["value"] == pytest.approx(2625)
    assert r["marks"][5]["effect"] == pytest.approx(-125)
    assert r["latest"]["effect"] == pytest.approx(-25 * 69)
    g = trades.by_plan(rows)
    assert len(g) == 1 and g[0]["shares"] == 63
    assert g[0]["marks"][20]["effect"] == pytest.approx(-63 * 20)


def test_last_row_is_never_frozen(tdb):
    closes = _closes(n=6)                   # index 5 is the last (possibly live) row
    with db.connect() as conn:
        trades.add(conn, date="2026-12-01", account="owner_a", ticker="ORCL", action="sell", shares=1, price=100)
    assert trades.mark(closes) == 0


def test_buy_effect_and_as_of(tdb):
    closes = _closes(step=-1.0)
    with db.connect() as conn:
        trades.add(conn, date="2026-12-01", account="owner_a", ticker="ORCL", action="buy", shares=10, price=100)
        trades.add(conn, date="2027-01-20", account="owner_a", ticker="ORCL", action="buy", shares=1, price=50)
    rows = trades.report(None, closes, as_of="2026-12-31")
    assert len(rows) == 1                   # the later trade is after as_of
    assert rows[0]["latest"]["date"] == "2026-12-31"
    assert rows[0]["latest"]["effect"] == pytest.approx(10 * (100 - 22) - 1000)


def test_plan_without_price_is_refused(tdb):
    with db.connect() as conn:
        pid = _plan(conn)
        with pytest.raises(ValueError):
            trades.from_plan(conn, db.get_plan(conn, pid), {}, "2026-12-01")


def test_recap_renders_acted_plans(tdb):
    closes = _closes()
    with db.connect() as conn:
        pid = _plan(conn)
        trades.from_plan(conn, db.get_plan(conn, pid), {"ORCL": 100.0}, "2026-12-01", note="a note")
    trades.mark(closes)
    acted = trades.by_plan(trades.report(None, closes))
    stats = {"month_name": "December", "year": 2026, "month_pct": 1.0, "total_end": 1000, "month_change": 10,
             "ytd_pct": 1.0, "unrealized": 1, "unrealized_pct": 1.0, "benchmarks": {}, "holdings": [],
             "accounts": {}}
    html = notify.render("recap.html", s=stats, n=None, alerts=[], usage_line="", acted=acted,
                         horizons=trades.HORIZONS)
    assert "Sold 63 ORCL" in html and "a note" in html and "plan #" in html
