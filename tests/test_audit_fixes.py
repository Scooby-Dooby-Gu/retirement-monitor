"""Regression tests for the 2026-12-12 code audit (Astra 6.3, checked by hand): one or more per fix."""
from datetime import date

import pandas as pd
import pytest

from retire import agent, analytics, backtest, config, db, escalate, evalset, jobs, learn, market, notify, sizing
from tests.test_agent import ANSWER, _closes, _settings, tmpdb  # noqa: F401  (tmpdb is a fixture)


def _with_cash(s, cash):
    return config.Settings(raw=s.raw, positions=s.positions, cash={"acct1": cash, "acct2": 0.0})


# 1. Weekly risk covers the whole portfolio, cash included -------------------------------------------

def test_risk_report_counts_cash_as_riskless():
    s, closes = _settings(), _closes()
    stocks = analytics.risk_report(s, closes)["portfolio"]
    half = analytics.risk_report(_with_cash(s, stocks["value"]), closes)["portfolio"]   # as much cash as stock
    assert half["value"] == pytest.approx(2 * stocks["value"])
    # Historical VaR holds today's cash amount fixed while past stock values varied, so it's only roughly half.
    assert half["var_1d_pct"] == pytest.approx(stocks["var_1d_pct"] / 2, rel=0.1)
    assert half["vol_ann_cov"] == pytest.approx(stocks["vol_ann_cov"] / 2, rel=1e-6)
    assert half["var_1d_usd"] == pytest.approx(stocks["var_1d_usd"], rel=0.1)       # about the same dollars at risk


def test_risk_report_and_sizing_agree_on_var():
    s, closes = _settings(), _closes()
    s = _with_cash(s, 5000.0)
    rep = analytics.risk_report(s, closes)["portfolio"]
    book = sizing.Book(s, closes, lookback=analytics.TRADING_DAYS)
    assert book.metrics("AAA", 0)["portfolio_var95_1d_pct"] == pytest.approx(rep["var_1d_pct"], rel=0.02)


# 2. Sizing never turns "can't be done" into "sell everything" -----------------------------------

def test_shares_for_returns_none_when_rule_cant_be_met_or_metric_is_nan():
    b = sizing.Book(_settings(), _closes())
    assert b.shares_for("AAA", lambda m: m["weight_pct"] <= -1) is None            # impossible
    assert b.shares_for("AAA", lambda m: float("nan") <= 4) is None                 # NaN never passes
    s = _settings()
    s.raw["sizing"] = {"methods": ["var_limit"]}
    short = _closes().tail(10)                                                     # too little history for VaR
    m = sizing.candidates(s, short, "AAA")["methods"]["var_limit"]
    assert m["feasible"] is False and m["shares_to_sell"] is None and m["by_account"] == {}


def test_agent_rejects_an_infeasible_method():
    s = _settings()
    s.raw["sizing"] = {"methods": ["var_limit", "exit"]}
    box = agent.Toolbox(s, _closes().tail(10))
    a = agent.Answer(**(ANSWER | {"plan": ANSWER["plan"] | {"steps": [
        {"ticker": "AAA", "action": "trim", "method": "var_limit", "why": "risk"}]}}))
    problem = box.apply_sizing(a)
    assert problem and "can't meet its rule" in problem


# 3. A plan can't sell more shares than are held -------------------------------------------------

def test_two_sell_steps_on_one_holding_are_rejected():
    box = agent.Toolbox(_settings(), _closes())
    a = agent.Answer(**(ANSWER | {"plan": ANSWER["plan"] | {"steps": [
        {"ticker": "AAA", "action": "trim", "method": "scale_out_50", "why": "a"},
        {"ticker": "aaa", "action": "sell", "method": "exit", "why": "b"}]}}))
    problem = box.apply_sizing(a)
    assert problem and "more than one sell/trim step for AAA" in problem


# 4. Missing risk numbers are not "within limits" ------------------------------------------------

def test_nan_var_is_flagged_not_passed():
    s = _settings()
    risk = {"portfolio": {"var_1d_pct": float("nan")},
            "holdings": [{"ticker": "AAA", "weight": 30.0, "sector": "IGV"}]}
    reasons, flags = escalate.portfolio_reasons(s, risk, {"portfolio": {"var_1d_pct": 2.0}})
    assert reasons == []
    assert escalate.missing_figures(risk) == ["portfolio 1-day VaR"]
    assert any("Couldn't compute portfolio 1-day VaR" in f for f in flags)


def test_weekly_subject_says_figures_missing(tmpdb, monkeypatch):
    s = _settings(max_holding_weight_pct=100, max_sector_weight_pct=100)
    sent = []
    monkeypatch.setattr(notify, "deliver", lambda subject, html, kind, dry_run=False: sent.append(subject) or "sent")
    jobs.run_weekly(s, closes=_closes().tail(15))       # 14 returns: too few for VaR
    assert sent and "some risk figures missing" in sent[0]


# 5. Missing SMTP settings fail loudly; queued mail stays queued ---------------------------------

@pytest.fixture
def no_smtp(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(notify, "OUT_DIR", tmp_path)
    vals = {}
    monkeypatch.setattr(notify, "env", lambda k, default="": vals.get(k, default))
    return vals


def test_missing_smtp_queues_instead_of_pretending_to_send(no_smtp, tmp_path):
    with pytest.raises(notify.NotConfigured, match="SMTP_HOST"):
        notify.send("Hi", "<p>x</p>", "t")
    assert notify.deliver("Hi", "<p>x</p>", "t").startswith("queued")
    assert notify.flush_outbox()["sent"] == []
    with db.connect() as conn:
        assert len(db.pending_emails(conn)) == 1                # still waiting, not marked sent
    assert not list(tmp_path.glob("*.html"))


def test_file_mode_and_dry_run_still_write_files(no_smtp):
    assert notify.send("Hi", "<p>x</p>", "t", dry_run=True).startswith("written to")
    no_smtp["EMAIL_MODE"] = "file"
    assert notify.send("Hi", "<p>x</p>", "t").startswith("written to")


# 6. A data outage on a trading day is not a holiday ---------------------------------------------

def test_nyse_calendar():
    assert not market.nyse_open(date(2026, 12, 25))      # Christmas
    assert not market.nyse_open(date(2026, 4, 3))        # Good Friday
    assert not market.nyse_open(date(2026, 7, 3))        # July 4th observed (Saturday)
    assert not market.nyse_open(date(2026, 11, 26))      # Thanksgiving
    assert not market.nyse_open(date(2026, 12, 12))      # Saturday
    assert market.nyse_open(date(2026, 12, 11))
    assert market.nyse_open(date(2027, 12, 31))          # New Year's 2028 is a Saturday: not observed


@pytest.mark.parametrize("today, status", [(date(2026, 12, 11), "partial"), (date(2026, 12, 25), "market_closed")])
def test_stale_data_on_trading_day_is_an_error(monkeypatch, today, status):
    s = _settings()
    closes = _closes()
    closes.index = pd.bdate_range(end="2026-12-10", periods=len(closes))
    monkeypatch.setattr(market, "fetch_closes", lambda *a, **k: closes)

    class FakeNow:
        @staticmethod
        def now(tz=None):
            return pd.Timestamp(today).tz_localize(tz).to_pydatetime().replace(hour=11)
    monkeypatch.setattr(jobs, "datetime", FakeNow)
    out = jobs.run_check(s)
    assert out["status"] == status
    if status == "partial":
        assert out["errors"] and "no prices for today" in out["errors"][0]


# 7. Failure emails are only marked sent once sent or queued -------------------------------------

def test_failure_email_retries_after_a_failure(tmpdb, monkeypatch):
    s = _settings()
    calls = []

    def flaky(subject, html, kind, dry_run=False):
        calls.append(kind)
        if len(calls) == 1:
            raise RuntimeError("database locked")
        return "emailed"
    monkeypatch.setattr(notify, "deliver", flaky)
    jobs.send_failure(s, "check", "boom")
    jobs.send_failure(s, "check", "boom")      # first attempt failed outright: tried again
    jobs.send_failure(s, "check", "boom")      # now done for today
    jobs.send_failure(s, "learn", "other")     # a different job still gets its own email
    assert len(calls) == 3


# 8. Learning-loop errors reach the scheduler -----------------------------------------------------

def test_learn_error_is_reported(monkeypatch):
    monkeypatch.setattr(learn, "run", lambda settings, closes: {"scored": 0, "error": "bad data"})
    out = jobs.run_learn(_settings(), closes=_closes())
    assert out["status"] == "partial" and out["errors"] == ["learning loop: bad data"]


# 9. The agent's real call is scored; a redo can't erase the live one -----------------------------

def _decision(alert_id, mode, decision="SELL", **kw):
    return {"alert_id": alert_id, "model": "m", "decision": decision, "p_sell": 0.7, "mode": mode} | kw


def test_live_decision_survives_backfill_and_failed_redo(tmpdb):
    with db.connect() as conn:
        aid = db.save_alert(conn, "2026-06-10", "AAA", -6, -5, -4, True, {})
        assert db.save_decision(conn, _decision(aid, "live"))
        first = db.decisions_for(conn, aid)["m"]
        db.save_score(conn, first["id"], 5, -2.0, -1.0, True)
        assert not db.save_decision(conn, _decision(aid, "backfill", "HOLD"))
        assert not db.save_decision(conn, _decision(aid, "live", None, error="timeout"))
        assert db.decisions_for(conn, aid)["m"]["decision"] == "SELL"
        assert db.scores_for(conn, first["id"])
        # A new live answer replaces in place (same id) and drops the old answer's scores.
        assert db.save_decision(conn, _decision(aid, "live", "HOLD"))
        now = db.decisions_for(conn, aid)["m"]
        assert now["id"] == first["id"] and now["decision"] == "HOLD" and not db.scores_for(conn, now["id"])


def test_backtest_credits_trim_with_its_fraction(tmpdb):
    s = _settings()
    closes = _closes()
    day = closes.index[200].strftime("%Y-%m-%d")
    with db.connect() as conn:
        db.save_ohlc(conn, [(t, d.strftime("%Y-%m-%d"), v, v, v, v, v, None)
                            for t in closes for d, v in closes[t].items()])
        aid = db.save_alert(conn, day, "AAA", -6, -5, -4, True, {})
        conn.execute("UPDATE alerts SET created_at = ? WHERE id = ?", (f"{day}T15:00:00+00:00", aid))
        db.save_decision(conn, {"alert_id": aid, "model": "opus_agent", "decision": "TRIM", "p_sell": 0.6,
                                "mode": "live", "sell_fraction": 0.25})
    rows = [r for r in backtest.evaluate(s, horizons=[5]) if r["horizon"] == 5 and r["complete"]]
    trim = next(r for r in rows if r["model"] == "opus_agent")
    sell = next(r for r in rows if r["model"] == "always SELL")
    assert trim["decision"] == "TRIM" and trim["sell_fraction"] == 0.25
    assert trim["value_added_usd"] == pytest.approx(sell["value_added_usd"] * 0.25, abs=0.02)


# 10. Historical investigations only see what was known at the time -----------------------------

def test_past_calls_hide_scores_from_after_the_cutoff(tmpdb):
    s, closes = _settings(), _closes()
    d0 = closes.index[200]
    with db.connect() as conn:
        aid = db.save_alert(conn, d0.strftime("%Y-%m-%d"), "AAA", -6, -5, -4, True, {})
        db.save_decision(conn, {"alert_id": aid, "model": "opus", "decision": "SELL", "p_sell": 0.7, "mode": "live"})
        conn.execute("UPDATE decisions SET created_at = ?", (d0.strftime("%Y-%m-%dT16:00:00"),))
        did = db.decisions_for(conn, aid)["opus"]["id"]
        db.save_score(conn, did, 5, -3.0, -1.0, True)
        db.save_score(conn, did, 20, -6.0, -2.0, True)
    # Cutoff 10 trading days later: the 5-day outcome was known, the 20-day one wasn't.
    box = agent.Toolbox(s, closes, cutoff=closes.index[210].strftime("%Y-%m-%d"))
    call = box.past_calls("AAA")["calls"][0]
    assert "stock_after_5d_pct" in call and "stock_after_20d_pct" not in call
    # A call written after the cutoff (a later backfill) isn't visible at all.
    box = agent.Toolbox(s, closes, cutoff=d0.strftime("%Y-%m-%d"))
    assert box.past_calls("AAA")["calls"] == []


# 11. evalset can't delete the live database ------------------------------------------------------

def test_evalset_refuses_live_db_and_keeps_old_output_on_failure(tmp_path, monkeypatch):
    live = tmp_path / "retire.db"
    monkeypatch.setattr(evalset, "DB_PATH", live)
    monkeypatch.setattr(db, "DB_PATH", live)
    with db.connect() as conn:
        db.save_prices(conn, [("AAA", "2026-01-02", 10.0)])
    with pytest.raises(ValueError, match="refusing to overwrite the live database"):
        evalset.build(_settings(), live)
    assert live.exists()
    out = tmp_path / "eval.db"
    out.write_text("old eval db")
    monkeypatch.setattr(evalset, "_fill", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        evalset.build(_settings(), out)
    assert out.read_text() == "old eval db" and db.DB_PATH == live
