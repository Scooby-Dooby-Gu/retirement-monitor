import json

import numpy as np
import pandas as pd
import pytest

from retire import analytics, backtest, config, db, decide


@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    path = tmp_path / "t.db"
    monkeypatch.setattr(db, "DB_PATH", path)
    return path


def _closes(n=300, seed=0):
    rng = np.random.default_rng(seed)
    spy = rng.normal(0.0004, 0.01, n)
    idx = pd.bdate_range("2025-09-01", periods=n)
    data = {"SPY": spy, "QQQ": spy * 1.2}
    for t, beta in [("AAA", 2.0), ("BBB", 0.5)]:
        data[t] = beta * spy + rng.normal(0, 0.01, n)
    return pd.DataFrame({k: 100 * np.cumprod(1 + v) for k, v in data.items()}, index=idx)


def _settings():
    raw = {"securities": {"AAA": {"benchmark": "SPY"}, "BBB": {"benchmark": "SPY"}}, "market_benchmarks": ["SPY"],
           "schedule": {"timezone": "America/New_York"}}
    pos = [config.Position("s", "S", "AAA", 10, 1000), config.Position("s", "S", "BBB", 10, 1000)]
    return config.Settings(raw=raw, positions=pos, cash={"s": 0.0})


def test_risk_report_recovers_beta_and_sane_var():
    rep = analytics.risk_report(_settings(), _closes())
    by = {h["ticker"]: h for h in rep["holdings"]}
    assert 1.6 < by["AAA"]["beta_spy"] < 2.4 and 0.2 < by["BBB"]["beta_spy"] < 0.8
    assert by["AAA"]["vol_ann"] > by["BBB"]["vol_ann"]
    assert abs(sum(h["risk_contrib_pct"] for h in rep["holdings"]) - 100) < 1e-6
    p = rep["portfolio"]
    assert 0 < p["var_1d_pct"] < p["cvar_1d_pct"]


def test_stats_before_ignores_alert_day():
    c = _closes()
    day = c.index[-1].strftime("%Y-%m-%d")
    a = analytics.stats_before(c, "AAA", "SPY", day)
    c2 = c.copy()
    c2.iloc[-1] *= 2  # a huge move on the alert day itself must not change the inputs
    assert analytics.stats_before(c2, "AAA", "SPY", day) == a


def test_backtest_scores_sell_and_hold(tmpdb):
    s = _settings()
    days = pd.bdate_range("2026-11-02", periods=25)
    closes = [100.0] + [90.0] * 24          # stock falls after the alert: SELL was right
    with db.connect() as conn:
        db.save_ohlc(conn, [("AAA", d.strftime("%Y-%m-%d"), c, c, c, c, c, 1) for d, c in zip(days, closes)])
        aid = db.save_alert(conn, "2026-11-02", "AAA", -6.0, -5.0, -3.0, True, None)
        conn.execute("UPDATE alerts SET created_at = '2026-11-02T15:30:00+00:00' WHERE id = ?", (aid,))
        for model, dec, p in [("m_sell", "SELL", 0.8), ("m_hold", "HOLD", 0.3)]:
            db.save_decision(conn, {"alert_id": aid, "model": model, "decision": dec, "p_sell": p, "mode": "backfill"})
    rows = backtest.evaluate(s)
    summ = {r["model"]: r for r in backtest.summarize(rows, 20)}
    assert summ["m_sell"]["hit_rate_pct"] == 100 and summ["m_hold"]["hit_rate_pct"] == 0
    assert summ["m_sell"]["value_added_usd"] == pytest.approx(100.0)   # 10 shares x $10 avoided
    assert summ["m_hold"]["value_added_usd"] == 0
    assert summ["m_sell"]["brier"] == pytest.approx(0.04)
    assert backtest.summarize(rows, 20)[0]["model"] in ("m_sell", "always SELL")


def test_backtest_repeat_sell_counts_once(tmpdb):
    s = _settings()
    days = pd.bdate_range("2026-11-02", periods=30)
    closes = [100.0, 95.0] + [90.0] * 28
    with db.connect() as conn:
        db.save_ohlc(conn, [("AAA", d.strftime("%Y-%m-%d"), c, c, c, c, c, 1) for d, c in zip(days, closes)])
        for day in ("2026-11-02", "2026-11-03"):   # two alerts a day apart, both SELL
            aid = db.save_alert(conn, day, "AAA", -6.0, -5.0, -3.0, True, None)
            conn.execute("UPDATE alerts SET created_at = ? WHERE id = ?", (f"{day}T15:30:00+00:00", aid))
            db.save_decision(conn, {"alert_id": aid, "model": "m", "decision": "SELL", "p_sell": 0.8, "mode": "backfill"})
    rows = backtest.evaluate(s)
    m = [r for r in rows if r["model"] == "m" and r["horizon"] == 20]
    assert [r["repeat_sell"] for r in m] == [False, True]
    assert m[1]["value_added_usd"] == 0
    assert {r["model"]: r for r in backtest.summarize(rows, 20)}["m"]["sells"] == 1


def test_missing_key_is_logged_not_raised(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    row = decide.ask_one("gemini_neon", decide.DEFAULT_MODELS["gemini_neon"], "prompt")
    assert row["error"] == "GEMINI_API_KEY is not set in .env" and "decision" not in row


def test_jev_response_parsing(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    body = {"action": {"type": "choice", "choice": "HOLD", "confidence": 0.7,
                       "probabilities": {"SELL": 0.3, "HOLD": 0.7}}, "usage": {"cost": 0.0001}}

    class R:
        status_code = 200
        text = json.dumps(body)
        def raise_for_status(self): pass
        def json(self): return body

    monkeypatch.setattr(decide.httpx, "post", lambda *a, **k: R())
    row = decide.ask_one("jev", decide.DEFAULT_MODELS["jev"], "prompt")
    assert row["decision"] == "HOLD" and row["p_sell"] == pytest.approx(0.3)


def test_base_rates_use_only_known_outcomes():
    s = _settings()
    c = _closes(n=500, seed=2)
    day = c.index[-10].strftime("%Y-%m-%d")
    a = analytics.base_rates(c, s, "AAA", day, -1)
    c2 = c.copy()
    c2.iloc[-30:] *= 0.5   # crash in the last 30 days: outcomes not yet known 20 days before `day` must not count
    cut = analytics.base_rates(c2.loc[:c.index[-31]], s, "AAA", day, -1)
    assert a["this_stock_after_similar_moves"]["n"] >= cut["this_stock_after_similar_moves"]["n"]
    for e in [a, cut]:
        assert e["this_stock_any_20d_window"]["n"] > 0


def test_v2_prompt_and_parse(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    req = {"version": "v2", "system": decide.SYSTEM_V2, "user": "u", "schema": decide.SCHEMA_V2,
           "parse": decide.DecisionV2, "jev_state": {}, "jev_instructions": "", "jev_criteria": {}}

    def fake(cfg, r, timeout):
        d = r["parse"].model_validate_json(json.dumps(
            {"reasoning": "r", "p_lower": 0.7, "p_lag_market": 0.4, "decision": "HOLD"}))
        return decide._norm(d), "m", "{}"

    monkeypatch.setitem(decide.PROVIDERS, "anthropic", fake)
    row = decide.ask_one("opus_v2", decide.DEFAULT_MODELS["opus_v2"], req)
    # A model that contradicts its own probability gets the call implied by the probability.
    assert row["decision"] == "SELL" and row["p_sell"] == 0.7 and row["p_lag_market"] == 0.4


def test_alert_email_shows_model_calls(monkeypatch):
    from retire import notify
    from retire.detector import Move

    for k in decide.KEY_FOR.values():
        monkeypatch.setenv(k, "x")

    def fake(cfg, req, timeout):
        if cfg["provider"] == "gemini":
            raise RuntimeError("429 quota")
        return {"decision": "SELL", "p_sell": 0.62, "p_lag_market": None,
                "reasoning": "Guidance cut points to more downside."}, cfg["model"], "{}"

    for k in decide.PROVIDERS:
        monkeypatch.setitem(decide.PROVIDERS, k, fake)
    s = _settings()
    c = _closes()
    move = Move("AAA", "SPY", c.index[-1].strftime("%Y-%m-%d"), float(c["AAA"].iloc[-1]), -9.0, -0.5, 2.0, -8.0, -4.0, True)
    calls = decide.for_email(s, move, {"llm": None, "sources": []}, c)
    assert {r["model"] for r in calls} == {"momentum", "opus", "gemini_neon", "jev"}
    mom = next(r for r in calls if r["model"] == "momentum")
    assert mom["decision"] in ("SELL", "HOLD") and "50-day average" in mom["reasoning"]
    html = notify.render("alert.html", move=move, name="Aaa", t=None, sources=[], calls=calls,
                         position={"day_change": -100.0, "value": 1000.0, "weight": 5.0},
                         snap={"total_value": 20000.0, "day_change": -300.0})
    assert "Two calls: a momentum rule and Claude Opus" in html and "Momentum rule" in html and "Claude Opus 5.5" in html and "62% chance" in html
    assert "Guidance cut points" in html and "no answer this time" in html and "gives a call and odds" in html
    no_calls = notify.render("alert.html", move=move, name="Aaa", t=None, sources=[], calls=[],
                             position={"day_change": -100.0, "value": 1000.0, "weight": 5.0},
                             snap={"total_value": 20000.0, "day_change": -300.0})
    assert "Two calls" not in no_calls
