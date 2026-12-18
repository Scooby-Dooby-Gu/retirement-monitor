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


def _sized_plan(conn, price=100.0):
    plan = {"plan": {"summary": "trim", "revisit_if": "", "steps": [
        {"ticker": "ORCL", "action": "trim", "shares": 25.0, "account": "A", "why": ""},
        {"ticker": "ORCL", "action": "trim", "shares": 38.0, "account": "B", "why": ""},
        {"ticker": "ORCL", "action": "trim", "shares": 9.0, "account": None, "why": ""},   # no account: skipped
        {"ticker": "CRM", "action": "watch", "why": ""}]},
        "accounts": {"A": "owner_a", "B": "owner_b"}, "agent": "Gemini 4 Neon",
        "sizing": {"ORCL": {"price": price}}}
    pid = db.save_plan(conn, "alert", None, "ORCL", "TRIM", 0.47, plan, [])
    conn.execute("UPDATE plans SET created_at = '2026-12-01T16:20:00+00:00' WHERE id = ?", (pid,))
    return pid


def test_paper_trades_at_proposal_price_kept_apart_from_real(tdb):
    closes = _closes()                      # ORCL rises $1 a day from $100 on 2026-12-01
    with db.connect() as conn:
        pid = _sized_plan(conn, price=99.5)
        ids = trades.paper_from_plan(conn, db.get_plan(conn, pid), "America/New_York")
        assert len(ids) == 2
        assert trades.paper_from_plan(conn, db.get_plan(conn, pid), "America/New_York") == []   # once per plan
        for acct, n in (("owner_a", 25), ("owner_b", 38)):                                     # your real fills
            trades.add(conn, date="2026-12-02", account=acct, ticker="ORCL", action="sell", shares=n, price=101.0,
                       plan_id=pid)
    trades.mark(closes)
    paper = trades.report(None, closes, kind="paper")
    real = trades.report(None, closes, kind="real")
    assert len(paper) == 2 and len(real) == 2
    assert {r["price"] for r in paper} == {99.5} and {r["date"] for r in paper} == {"2026-12-01"}
    assert {r["price"] for r in real} == {101.0}
    assert paper[0]["agent"] == "Neon"
    g = trades.by_plan(paper)
    assert len(g) == 1 and g[0]["kind"] == "paper" and g[0]["shares"] == 63
    # 5 trading days on ORCL is $105: 63 shares sold at 99.5 vs kept at 105
    assert g[0]["marks"][5]["effect"] == pytest.approx(63 * (99.5 - 105))
    assert len(trades.by_plan(trades.report(None, closes))) == 2   # real and paper never merge
    sc = trades.scorecard(g)
    assert sc[5]["n"] == 1 and sc[5]["helped"] == 0 and sc[5]["effect"] == pytest.approx(63 * (99.5 - 105))


def test_paper_backfill_uses_the_close_for_old_plans(tdb):
    closes = _closes()
    with db.connect() as conn:
        pid = _plan(conn)                  # no sizing price: falls back to that day's close
        conn.execute("UPDATE plans SET created_at = '2026-12-03T20:00:00+00:00' WHERE id = ?", (pid,))
    ids = trades.paper_backfill("America/New_York", closes)
    assert len(ids) == 2
    assert trades.paper_backfill("America/New_York", closes) == []
    rows = trades.report(None, closes, kind="paper")
    assert {r["price"] for r in rows} == {102.0} and rows[0]["agent"] == "Opus"


def test_old_trades_table_gets_kind_real(tmp_path, monkeypatch):
    import sqlite3
    path = tmp_path / "old.db"
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, date TEXT NOT NULL,"
              " account TEXT NOT NULL, ticker TEXT NOT NULL, action TEXT NOT NULL, shares REAL NOT NULL,"
              " price REAL NOT NULL, plan_id INTEGER, note TEXT)")
    c.execute("INSERT INTO trades VALUES (1,'x','2026-12-15','owner_a','ORCL','sell',25,109.71,2,'')")
    c.commit(); c.close()
    monkeypatch.setattr(db, "DB_PATH", path)
    with db.connect() as conn:
        assert conn.execute("SELECT kind FROM trades").fetchone()["kind"] == "real"


def test_recap_renders_paper_plans(tdb):
    closes = _closes()
    with db.connect() as conn:
        _sized_plan(conn)
    trades.paper_backfill("America/New_York", closes)
    trades.mark(closes)
    paper = trades.by_plan(trades.report(None, closes, kind="paper"))
    stats = {"month_name": "December", "year": 2026, "month_pct": 1.0, "total_end": 1000, "month_change": 10,
             "ytd_pct": 1.0, "unrealized": 1, "unrealized_pct": 1.0, "benchmarks": {}, "holdings": [],
             "accounts": {}}
    html = notify.render("recap.html", s=stats, n=None, alerts=[], usage_line="", acted=[], paper=paper,
                         paper_score=trades.scorecard(paper), horizons=trades.HORIZONS)
    assert "Every agent plan on paper" in html and "Neon: sell 63 ORCL" in html and "0 of 1 helped" in html
