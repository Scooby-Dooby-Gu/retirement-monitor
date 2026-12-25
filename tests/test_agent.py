"""Tiers 2-3: escalation rules, the Opus tool loop (with a fake client), usage/cost, learning loop, weekly review."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from retire import agent, config, db, decide, escalate, jobs, learn, llmlog, notify, review, usage
from retire.detector import Move


@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(notify, "OUT_DIR", tmp_path)
    llmlog.configure({})
    return tmp_path


def _closes(n=320, seed=1):
    rng = np.random.default_rng(seed)
    spy = rng.normal(0.0004, 0.01, n)
    idx = pd.bdate_range("2025-09-01", periods=n)
    data = {"SPY": spy, "QQQ": spy * 1.2, "IGV": spy * 1.1 + rng.normal(0, 0.004, n)}
    for t, beta in [("AAA", 1.5), ("BBB", 0.7)]:
        data[t] = beta * spy + rng.normal(0, 0.012, n)
    return pd.DataFrame({k: 100 * np.cumprod(1 + v) for k, v in data.items()}, index=idx)


def _settings(**esc):
    raw = {"securities": {"AAA": {"name": "Aaa Corp", "benchmark": "IGV"}, "BBB": {"benchmark": "SPY"}},
           "market_benchmarks": ["SPY", "QQQ"], "schedule": {"timezone": "America/New_York"},
           "detector": {"min_abs_move_pct": 4.0, "z_threshold": 2.5, "beta_lookback_days": 250,
                        "vol_lookback_days": 60, "realert_extra_pct": 5.0},
           "triage": {"suppress_macro_with_confidence": ["high"]},
           "llm": {"base_url": "http://127.0.0.1:9/v1", "model": "none", "timeout_seconds": 1},
           "escalation": esc, "agent": {"max_turns": 4}}
    pos = [config.Position("acct1", "Owner A", "AAA", 100, 8000), config.Position("acct2", "Owner B", "AAA", 50, 4000),
           config.Position("acct2", "Owner B", "BBB", 40, 4000)]
    return config.Settings(raw=raw, positions=pos, cash={"acct1": 0.0, "acct2": 0.0})


def _move(raw=-9.0, ticker="AAA"):
    return Move(ticker, "IGV", "2026-11-05", 50.0, raw, -1.0, 1.2, raw + 1.2, -5.0, True)


USAGE = {"input_tokens": 1000, "output_tokens": 500, "cache_creation_input_tokens": 2000,
         "cache_creation": {"ephemeral_5m_input_tokens": 2000, "ephemeral_1h_input_tokens": 0},
         "cache_read_input_tokens": 10000}


def _block(kind, **kw):
    return NS(type=kind, **kw)


ANSWER = {"decision": "TRIM", "p_lower": 0.62, "reasoning": "The miss looks real.", "key_facts": ["guidance cut"],
          "plan": {"summary": "Trim AAA by a third.", "revisit_if": "the next quarter recovers",
                   "steps": [{"ticker": "AAA", "action": "trim", "method": "scale_out_33", "why": "too big"}]}}


class FakeClient:
    """Plays back scripted turns and records what was sent."""

    def __init__(self, turns):
        self.turns, self.sent = list(turns), []
        self.messages = self

    def create(self, **kw):
        self.sent.append(kw | {"messages": list(kw["messages"])})
        blocks, stop = self.turns.pop(0)
        return NS(content=blocks, stop_reason=stop, model="claude-opus-5-5", usage=dict(USAGE))


# ---------------------------------------------------------------- usage

def _log_opus(purpose, ref):
    """One logged Opus call with USAGE tokens, as providers.anthropic_message would write it."""
    with llmlog.call("anthropic", "claude-opus-5-5", purpose, ref=ref) as lc:
        lc.anthropic(NS(model="claude-opus-5-5", content=[], stop_reason="end_turn", usage=dict(USAGE)))
    return lc.rec["cost_usd"]


def test_cost_uses_all_four_token_buckets(tmpdb):
    t = llmlog.anthropic_tokens(USAGE)
    assert t == {"input_tokens": 1000, "output_tokens": 500, "cache_write_5m": 2000, "cache_write_1h": 0,
                 "cache_read_tokens": 10000}
    # 1000*4 + 500*20 + 2000*5 + 10000*0.2 = 26,000 per million
    assert llmlog.anthropic_cost("claude-opus-5-5", t) == pytest.approx(0.026)
    llmlog.configure({"anthropic_pricing": {"claude-opus-5-5": {"input": 1, "output": 1, "cache_read": 0}}})
    assert llmlog.anthropic_cost("claude-opus-5-5", t) == pytest.approx((1000 + 500 + 2000 * 1.25) / 1e6)


def test_usage_totals_come_from_the_call_log(tmpdb):
    assert _log_opus("agent", "agent:1:turn1") == pytest.approx(0.026)
    _log_opus("agent", "agent:1:turn2")
    _log_opus("lesson", "lesson:9")
    with llmlog.call("local", "gemma", "triage") as lc:      # the local model is free and not counted
        lc.rec |= {"cost_usd": 0.0, "cost_source": "local"}
    t = usage.totals()
    assert t["calls"] == 3 and t["cost_usd"] == pytest.approx(0.078) and t["agent_runs"] == 1
    assert set(t["by_purpose"]) == {"agent", "lesson"}
    line = usage.summary_line(days=7)
    assert "3 calls" in line and "$0.08" in line and "1 deeper review" in line
    assert usage.by_month()[0]["n"] == 3


def test_old_api_usage_rows_are_imported_once(tmpdb):
    with db.connect() as conn:
        conn.execute("INSERT INTO api_usage(created_at, model_id, purpose, ref, input_tokens, output_tokens, cost_usd)"
                     " VALUES ('2026-12-01T10:00:00', 'claude-opus-5-5', 'agent', 'agent:1:turn1', 10, 5, 0.5)")
        conn.execute("INSERT INTO api_usage(created_at, model_id, purpose, ref, input_tokens, output_tokens, cost_usd)"
                     " VALUES ('2026-12-01T10:00:00', 'claude-opus-5-5', 'decision', 'decision:1', 10, 5, 0.5)")
    _log_opus("agent", "agent:2:turn1")         # the log starts today: later api_usage rows were double-kept
    assert llmlog.backfill_api_usage([db.DB_PATH]) == 1     # decisions come from backfill_decisions instead
    assert llmlog.backfill_api_usage([db.DB_PATH]) == 0
    assert usage.totals(month="2026-12")["cost_usd"] >= 0.5


# ---------------------------------------------------------------- escalation rules

def test_alert_escalation_rules():
    s = _settings()
    calm = {"llm": {"confidence": "high", "catalyst_type": "product", "event_tags": ["product_news"],
                    "explains_move": True}}
    assert escalate.alert_reasons(s, _move(-5.0), calm, {"weight": 10}) == []
    assert "big move" in escalate.alert_reasons(s, _move(-8.0), calm, {"weight": 10})[0]
    bad = {"llm": calm["llm"] | {"event_tags": ["guidance_cut", "product_news"]}}
    assert escalate.alert_reasons(s, _move(-5.0), bad, {"weight": 10}) == ["news event: guidance cut"]
    assert escalate.alert_reasons(s, _move(-5.0), {"llm": None}, {"weight": 10}) == ["The news reader couldn't summarise the news"]
    unsure = {"llm": calm["llm"] | {"explains_move": False}}
    assert "doesn't explain" in escalate.alert_reasons(s, _move(-5.0), unsure, {"weight": 10})[0]
    assert "40% of the portfolio" in escalate.alert_reasons(s, _move(-5.0), calm, {"weight": 40})[0]
    assert escalate.alert_reasons(_settings(enabled=False), _move(-20.0), {"llm": None}, {"weight": 90}) == []


def test_budget_block(tmpdb):
    s = _settings(monthly_budget_usd=0.03, max_agent_runs_per_day=1)
    assert escalate.budget_block(s) is None
    with db.connect() as conn:
        db.save_escalation(conn, "alert", 1, ["x"], "ran")
    assert "daily cap" in escalate.budget_block(s)
    _log_opus("agent", "a:1")
    _log_opus("agent", "a:2")
    assert "monthly AI budget" in escalate.budget_block(s)


def test_portfolio_limits():
    s = _settings(max_holding_weight_pct=50, max_sector_weight_pct=60, max_var_1d_pct=0.1)
    rep = __import__("retire.analytics", fromlist=["x"]).risk_report(s, _closes())
    reasons, _ = escalate.portfolio_reasons(s, rep)
    assert any("VaR" in r for r in reasons) and any("AAA is" in r for r in reasons)
    assert any("software" in r for r in reasons)


# ---------------------------------------------------------------- the Opus tool loop

def _alert(tmpdb, raw=-9.0):
    tri = {"llm": {"headline": "Aaa cuts outlook", "summary": "s", "catalyst_type": "guidance", "confidence": "high",
                   "event_tags": ["guidance_cut"]}, "items": [{"kind": "headline", "title": "Aaa cuts outlook",
                                                               "source": "X", "published": "2026-11-05", "summary": ""}]}
    with db.connect() as conn:
        aid = db.save_alert(conn, "2026-06-10", "AAA", raw, raw + 1, -5, True, tri)
        return db.get_alert(conn, aid)


def plan_steps(plan) -> list[dict]:
    return json.loads(plan["plan"])["plan"]["steps"]


def test_agent_investigates_then_submits_plan(tmpdb):
    s, closes = _settings(), _closes()
    alert = _alert(tmpdb)
    fake = FakeClient([
        ([_block("thinking", thinking=""),
          _block("tool_use", id="t1", name="past_calls", input={"ticker": "AAA"}),
          _block("tool_use", id="t2", name="price_history", input={"ticker": "AAA", "days": 10}),
          _block("tool_use", id="t3", name="portfolio_risk", input={}),
          _block("tool_use", id="t4", name="price_history", input={"ticker": "ZZZ", "days": 10})], "tool_use"),
        ([_block("tool_use", id="t5", name="submit_answer", input=ANSWER)], "tool_use"),
    ])
    out = agent.review_alert(s, alert, closes, ["big move"], mode="backfill", client=fake)
    assert out["answer"].decision == "TRIM" and out["turns"] == 2
    assert out["cost_usd"] == pytest.approx(0.052)
    # Tool results went back in one user message; the unknown symbol came back as an error, not a crash.
    results = fake.sent[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2", "t3", "t4"]
    assert results[3]["is_error"] and "unknown symbol" in results[3]["content"]
    # Backfill: no prices from the alert day on.
    hist = json.loads(results[1]["content"])
    assert hist["rows"][-1]["date"] < "2026-06-10"
    # Account owners never go to the API by name.
    risk = json.loads(results[2]["content"])
    assert risk["holdings"][0]["shares_by_account"] in ({"A": 100, "B": 50}, {"B": 40})
    assert "Owner A" not in json.dumps(fake.sent[0]["messages"]) + json.dumps(results)
    assert fake.sent[0]["output_config"] == {"effort": "high"} and fake.sent[0]["thinking"] == {"type": "adaptive"}
    with db.connect() as conn:
        plan = db.get_plan(conn, out["plan_id"])
        dec = db.decisions_for(conn, alert["id"])["opus_agent"]
    u = [r for r in llmlog.recent(20) if r["purpose"] == "agent"]
    assert plan["status"] == "pending" and plan["decision"] == "TRIM"
    ref = json.loads(plan["plan"])["run_ref"]          # the plan points at its turns in the model-call log
    assert ref.startswith(f"agent:{alert['id']}-") and f"{ref}:turn1" in {llmlog.get(r["id"])["ref"] for r in u}
    # The agent's own call is recorded (TRIM, not a SELL reconstructed from p_lower), with the share it sells.
    assert dec["decision"] == "TRIM" and dec["p_sell"] == 0.62
    sold = sum(st["shares"] for st in plan_steps(plan) if st["ticker"] == "AAA" and st["action"] in ("sell", "trim"))
    assert 0 < dec["sell_fraction"] < 1 and dec["sell_fraction"] == pytest.approx(sold / 150, abs=1e-4)
    assert len(u) == 2 and all(r["purpose"] == "agent" and r["alert_id"] == alert["id"] for r in u)
    p = agent.plan_for_email(s, plan)
    assert p["plan"]["steps"][0]["account_name"] == "Owner A"
    html = notify.render("plan.html", p=p, title="t", when="d")
    assert "plans approve" in html and "Owner A" in html and "$0.05" in html


def test_agent_retries_bad_answer_and_nudges_text(tmpdb):
    s, closes = _settings(), _closes()
    bad = ANSWER | {"p_lower": 3}
    fake = FakeClient([
        ([_block("text", text="I think HOLD.")], "end_turn"),
        ([_block("tool_use", id="a", name="submit_answer", input=bad)], "tool_use"),
        ([_block("tool_use", id="b", name="submit_answer", input=ANSWER)], "tool_use"),
    ])
    out = agent.review_alert(s, _alert(tmpdb), closes, ["x"], mode="backfill", client=fake)
    assert out["turns"] == 3
    assert fake.sent[1]["messages"][-1]["content"].startswith("Please call submit_answer")
    assert fake.sent[2]["messages"][-1]["content"][0]["is_error"]


def test_agent_failure_is_logged_not_raised(tmpdb):
    s, closes = _settings(), _closes()
    alert = _alert(tmpdb)
    fake = FakeClient([([_block("text", text="")], "refusal")])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(agent, "investigate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        res = jobs.escalate_alert(s, alert["id"], ["big move"], closes, dry_run=True)
    assert res.startswith("failed") and fake.turns
    with db.connect() as conn:
        assert conn.execute("SELECT status FROM escalations").fetchone()["status"] == "failed"
    assert jobs.escalate_alert(s, alert["id"], [], closes) is None


def test_escalate_alert_emails_plan(tmpdb):
    s, closes = _settings(), _closes()
    alert = _alert(tmpdb)
    fake = FakeClient([([_block("tool_use", id="x", name="submit_answer", input=ANSWER)], "tool_use")])
    orig = agent.investigate
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(agent, "investigate", lambda *a, **k: orig(*a, **(k | {"client": fake})))
        res = jobs.escalate_alert(s, alert["id"], ["big move"], closes, dry_run=True, mode="backfill")
    assert res.startswith("plan #1 TRIM ($0.03)") and "written to" in res
    assert list(tmpdb.glob("*plan-1*.html"))


# ---------------------------------------------------------------- learning loop

def test_scores_and_lessons(tmpdb):
    s, closes = _settings(), _closes()
    assert learn.write_lessons(s) == 0                       # notes are off unless config learning.notes
    s.raw["learning"] = {"notes": True}
    d = closes.index[200].strftime("%Y-%m-%d")
    with db.connect() as conn:
        aid = db.save_alert(conn, d, "AAA", -9, -8, -5, True, None)
        db.save_decision(conn, {"alert_id": aid, "model": "opus", "decision": "SELL", "p_sell": 0.7,
                                "reasoning": "r", "mode": "live"})
        db.save_decision(conn, {"alert_id": aid, "model": "jev", "decision": "HOLD", "p_sell": 0.3, "mode": "live"})
    assert learn.score_calls(closes) == 4
    assert learn.score_calls(closes) == 0
    px = closes["AAA"]
    r20 = (px.iloc[220] / px.iloc[200] - 1) * 100
    with db.connect() as conn:
        sc = {(r["decision_id"], r["horizon"]): r for r in conn.execute("SELECT * FROM call_scores")}
    assert sc[(1, 20)]["stock_pct"] == pytest.approx(r20) and sc[(1, 20)]["correct"] == (r20 < 0)
    assert sc[(2, 20)]["correct"] == (r20 >= 0)
    fake = FakeClient([([_block("text", text='{"lesson": "Guidance cuts tend to linger."}')], "end_turn")])
    assert learn.write_lessons(s, client=fake) == 1          # only the Opus call gets a lesson
    assert learn.write_lessons(s, client=fake) == 0
    assert fake.sent[0]["output_config"]["effort"] == "low"
    with db.connect() as conn:
        assert db.recent_lessons(conn)[0]["text"] == "Guidance cuts tend to linger."
    assert usage.totals()["by_purpose"]["lesson"]["calls"] == 1
    box = agent.Toolbox(s, closes)
    pc = box.past_calls("AAA")
    assert pc["lessons"] == [] and "right_after_20d" in pc["calls"][0]   # notes are never shown to the agent


# ---------------------------------------------------------------- weekly review

def test_weekly_review_within_limits(tmpdb):
    s = _settings(max_holding_weight_pct=99, max_sector_weight_pct=99)
    res = jobs.run_weekly(s, dry_run=True, closes=_closes())
    assert res["reasons"] == [] and res["plan"] is None and res["llm_error"]   # Gemma unreachable: numbers still go out
    html = next(tmpdb.glob("*weekly*.html")).read_text()
    assert "Risk within your limits" in html and "Paid AI use in the last 7 days: none" in html


def test_weekly_review_escalates_and_includes_usage(tmpdb):
    s = _settings(max_holding_weight_pct=50)
    fake = FakeClient([([_block("tool_use", id="x", name="submit_answer", input=ANSWER)], "tool_use")])
    res = jobs.run_weekly(s, dry_run=True, closes=_closes(), client=fake)
    assert res["plan"] == 1 and any("AAA is" in r for r in res["reasons"])
    assert "WEEKLY RISK REVIEW" in fake.sent[0]["messages"][0]["content"]
    html = next(tmpdb.glob("*weekly*.html")).read_text()
    assert "A risk limit was crossed" in html and "Trim AAA by a third" in html and "1 call" in html


def test_weekly_note_number_check():
    facts = review.facts_text({"var": "2.9%", "holdings": [], "x": {"a": "30.1%"}})
    chk = review._check(facts)
    assert chk(review.WeeklyNote(summary="VaR is 2.9% and A is 30.1%.", flags=[])) is None
    assert "not in the FACTS" in chk(review.WeeklyNote(summary="VaR rose to 3.4%.", flags=[]))


def test_live_check_escalates_after_the_alert_email(tmpdb, monkeypatch):
    """The real alert path: alert email (with the Opus note) first, then the plan email."""
    from retire import decide, detector, portfolio, triage
    s = _settings()
    closes = _closes()
    move = _move(-9.0)
    tri = {"llm": {"headline": "Aaa cuts outlook", "summary": "s", "catalyst_type": "guidance", "company_specific": True,
                   "confidence": "high", "event_tags": ["guidance_cut"], "explains_move": True}, "sources": [], "items": []}
    monkeypatch.setattr(detector, "analyze", lambda *a, **k: move if a[1] == "AAA" else None)
    monkeypatch.setattr(triage, "triage", lambda *a, **k: tri)
    monkeypatch.setattr(decide, "enabled", lambda s: False)
    sent = []
    monkeypatch.setattr(notify, "deliver", lambda subject, html, kind, dry_run=False: sent.append((subject, html)) or "sent")
    fake = FakeClient([([_block("tool_use", id="x", name="submit_answer", input=ANSWER)], "tool_use")])
    orig = agent.investigate
    monkeypatch.setattr(agent, "investigate", lambda *a, **k: orig(*a, **(k | {"client": fake})))
    snap = portfolio.snapshot(s, closes)
    summary = {"moves": [], "alerts": [], "errors": []}
    jobs._check_one(s, "AAA", closes, {h["ticker"]: h for h in snap["holdings"]}, snap, summary, [], False)
    assert [x[0] for x in sent] == ["AAA -9.0% today: Aaa cuts outlook",
                                    "AAA: Opus proposes TRIM (plan #1, needs your OK)"]
    assert "Sent to Claude Opus for a closer look" in sent[0][1] and "guidance cut" in sent[0][1]
    assert summary["escalations"][0]["result"].startswith("plan #1 TRIM")
    with db.connect() as conn:
        e = conn.execute("SELECT * FROM escalations").fetchone()
    assert e["status"] == "ran" and json.loads(e["reasons"]) == ["big move: -9.0% (escalates at 8% or more)",
                                                                  "news event: guidance cut",
                                                                  "AAA is 69% of the portfolio (limit 35%)"]


def test_plans_command_parses_number_and_actions(tmpdb, capsys, monkeypatch):
    from retire import cli
    s = _settings()
    with db.connect() as conn:
        db.save_plan(conn, "alert", None, "AAA", "TRIM", 0.6, ANSWER | {"reasons": ["x"], "accounts": {"A": "acct1"}}, [])
    for argv in (["plans"], ["plans", "1"], ["plans", "list", "--all"]):
        a = cli.argparse.Namespace(words=argv[1:2] if argv[1:2] != ["--all"] else [], all="--all" in argv, note=None)
        if argv == ["plans", "list", "--all"]:
            a.words = ["list"]
        cli.cmd_plans(s, a)
    out = capsys.readouterr().out
    assert out.count("#1 ") == 3 and "Revisit if" in out
    cli.cmd_plans(s, cli.argparse.Namespace(words=["approve", "1"], all=False, note="ok"))
    with db.connect() as conn:
        assert db.get_plan(conn, 1)["status"] == "approved"


# ---------------------------------------------------------------- sizing methods

def test_sizing_methods_meet_their_rules_with_fewest_shares():
    from retire import sizing
    s = _settings(max_holding_weight_pct=50, max_sector_weight_pct=55, max_var_1d_pct=1.0)
    s.raw["sizing"] = {"max_risk_share_pct": 60, "target_weights": {"AAA": 40}}
    c = sizing.candidates(s, _closes(), "AAA", alias={"acct1": "A", "acct2": "B"})
    m = c["methods"]
    assert c["now"]["weight_pct"] > 60
    b = sizing.Book(s, _closes())
    for name, key, cap in [("cap_to_limit", "weight_pct", 50), ("sector_cap", "sector_weight_pct", 55),
                           ("risk_budget", "share_of_risk_pct", 60), ("var_limit", "portfolio_var95_1d_pct", 1.0),
                           ("tolerance_band", "weight_pct", 40)]:
        n = m[name]["shares_to_sell"]
        assert 0 < n <= 150, name
        assert m[name]["after"][key] <= cap + 0.05, name
        assert b.metrics("AAA", n - 1)[key] > cap, name                 # one share fewer would not be enough
        assert sum(m[name]["by_account"].values()) == n
    assert m["scale_out_33"]["by_account"] == {"A": 33, "B": 17} and m["exit"]["shares_to_sell"] == 150
    assert m["inverse_volatility"]["after"]["weight_pct"] < c["now"]["weight_pct"]


def test_vol_spike_sells_only_when_recent_vol_is_above_the_past_year():
    from retire import sizing
    s = _settings()
    closes = _closes()
    jump = np.random.default_rng(7).normal(0, 0.05, 25)           # AAA turns wild over the last 25 days
    closes.loc[closes.index[-25:], "AAA"] = closes["AAA"].iloc[-26] * np.cumprod(1 + jump)
    c = sizing.candidates(s, closes, "AAA")
    m = c["methods"]["vol_spike"]
    assert c["now"]["portfolio_vol_recent_pct"] > c["now"]["portfolio_vol_pct"]
    assert m["shares_to_sell"] > 0
    assert m["after"]["portfolio_vol_recent_pct"] <= c["now"]["portfolio_vol_pct"] + 0.05
    b = sizing.Book(s, closes)
    assert b.metrics("AAA", m["shares_to_sell"] - 1)["portfolio_vol_recent_pct"] > c["now"]["portfolio_vol_pct"]


def test_opus_cannot_invent_share_counts(tmpdb):
    s, closes = _settings(max_holding_weight_pct=99), _closes()
    zero = ANSWER | {"plan": ANSWER["plan"] | {"steps": [{"ticker": "AAA", "action": "trim", "method": "cap_to_limit",
                                                          "why": "w"}]}}
    made_up = ANSWER | {"plan": ANSWER["plan"] | {"steps": [{"ticker": "AAA", "action": "trim", "method": "gut_feel",
                                                             "why": "w"}]}}
    fake = FakeClient([
        ([_block("tool_use", id="a", name="submit_answer", input=zero)], "tool_use"),
        ([_block("tool_use", id="b", name="submit_answer", input=made_up)], "tool_use"),
        ([_block("tool_use", id="c", name="submit_answer", input=ANSWER)], "tool_use"),
    ])
    out = agent.review_alert(s, _alert(tmpdb), closes, ["x"], mode="backfill", client=fake)
    errs = [m["messages"][-1]["content"][0] for m in fake.sent[1:]]
    assert "sells 0 shares" in errs[0]["content"] and "not one of" in errs[1]["content"]
    steps = out["answer"].plan.steps
    assert [(x.account, x.shares, x.method) for x in steps] == [("A", 33.0, "scale_out_33"), ("B", 17.0, "scale_out_33")]
    assert "AAA" in out["plan"]["sizing"]


def test_inverse_volatility_variants_and_trend_signals():
    from retire import signals, sizing
    s = _settings()
    m = sizing.candidates(s, _closes(), "AAA")["methods"]
    for name in ["inverse_volatility", "inverse_volatility_fast", "inverse_volatility_downside"]:
        assert m[name]["shares_to_sell"] is not None and "inverse-volatility weight" in m[name]["rule"], name
    up = pd.Series(100 * 1.01 ** np.arange(400), index=pd.bdate_range("2024-01-01", periods=400))
    sig = signals.trend_signals(up)
    assert sig["trend_strength"]["s"] > 0 and 0 < sig["trend_strength"]["saturated"] <= 1
    assert sig["turning_point"]["flag"] is False
    fall = up.iloc[-1] * 0.99 ** np.arange(1, 30)                       # a month of 1% daily drops
    turned = pd.Series(np.concatenate([up.to_numpy(), fall]), index=pd.bdate_range("2024-01-01", periods=429))
    assert signals.trend_signals(turned)["turning_point"]["flag"] is True
    box = agent.Toolbox(s, _closes())
    out, err = box.run("trend_signals", {"ticker": "AAA"})
    assert not err and "trend_strength" in out
    assert any(t["name"] == "trend_signals" for t in agent.TOOLS)


class FakeOpenRouter:
    """Plays back OpenAI-format chat completions (OpenRouter) and records each request body."""

    def __init__(self, messages):
        self.replies, self.sent = list(messages), []

    def post(self, url, json=None, headers=None, timeout=None):
        import copy
        self.sent.append(copy.deepcopy(json))
        msg = self.replies.pop(0)
        data = {"id": "gen-1", "model": "openai/gpt-6.3-astra",
                "choices": [{"message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "cost": 0.01}}
        return NS(status_code=200, json=lambda: data, raise_for_status=lambda: None, text="")


def _call(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_agent_runs_on_an_openrouter_model(tmpdb):
    from retire import usage
    s = _settings(max_holding_weight_pct=99)
    s.raw["agent"] = {"provider": "openrouter_chat", "model": "openai/gpt-6.3-astra", "effort": "high"}
    fake = FakeOpenRouter([
        {"role": "assistant", "content": "", "tool_calls": [_call("c1", "sizing", {"ticker": "AAA"}),
                                                            _call("c2", "price_history", {"ticker": "AAA"})]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c3", "type": "function",
                                                                "function": {"name": "news", "arguments": "{bad"}}]},
        {"role": "assistant", "content": "", "tool_calls": [_call("c4", "submit_answer", ANSWER)]},
    ])
    out = agent.review_alert(s, _alert(tmpdb), _closes(), ["big move"], mode="backfill", client=fake)
    first = fake.sent[0]
    assert first["model"] == "openai/gpt-6.3-astra" and first["reasoning"] == {"effort": "high"}
    assert first["messages"][0]["role"] == "system" and "You are the risk manager" in first["messages"][0]["content"]
    assert {t["function"]["name"] for t in first["tools"]} == {t["name"] for t in agent.TOOLS}
    assert first["session_id"].startswith("agent:") and ":turn" not in first["session_id"]
    assert {b["session_id"] for b in fake.sent} == {first["session_id"]}   # same session every turn, for caching
    second = fake.sent[1]["messages"]
    tool_msgs = [m for m in second if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2"]
    assert tool_msgs[1]["content"].startswith("ERROR: ")       # price_history without days: an error, sent back
    bad = [m for m in fake.sent[2]["messages"] if m["role"] == "tool"][-1]
    assert bad["tool_call_id"] == "c3" and "not valid JSON" in bad["content"]
    assert out["answer"].decision == "TRIM" and out["turns"] == 3
    assert out["plan"]["plan"]["steps"][0]["shares"] > 0
    with db.connect() as conn:
        assert conn.execute("SELECT model FROM decisions WHERE model LIKE 'agent_%'").fetchone()[0] == \
            "agent_gpt-6.3-astra"
    assert abs(out["cost_usd"] - 0.03) < 1e-9 and usage.month_to_date_usd() >= 0.03


def test_agent_provider_must_be_known(tmpdb):
    s = _settings(max_holding_weight_pct=99)
    s.raw["agent"] = {"provider": "nope", "model": "x"}
    with pytest.raises(RuntimeError, match="not supported"):
        agent.investigate(s, "brief", agent.Toolbox(s, _closes()), run_ref="t")


class FakeGemini:
    """Plays back Gemini generateContent responses and records each request (url, body)."""

    def __init__(self, parts_list, cache_status=None):
        self.replies, self.sent, self.cache_status = list(parts_list), [], cache_status

    def post(self, url, json=None, headers=None, timeout=None):
        import copy
        self.sent.append((url, copy.deepcopy(json)))
        if url.endswith("/cachedContents"):
            ok = self.cache_status == 200
            data = {"name": "cachedContents/abc", "usageMetadata": {"totalTokenCount": 3300}} if ok else {}
            return NS(status_code=self.cache_status, json=lambda: data, text="no",
                      raise_for_status=(lambda: None) if ok else _raise)
        reply = self.replies.pop(0)
        if isinstance(reply, int):   # an HTTP error status, e.g. 503
            return NS(status_code=reply, json=dict, text="busy", raise_for_status=_raise)
        data = {"candidates": [{"content": {"role": "model", "parts": reply}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 4000, "cachedContentTokenCount": 3000,
                                  "candidatesTokenCount": 100, "thoughtsTokenCount": 100},
                "modelVersion": "gemini-4-neon", "responseId": "r1"}
        return NS(status_code=200, json=lambda: data, raise_for_status=lambda: None, text="")


def _raise():
    raise RuntimeError("HTTP error")


def _fc(name, args, sig=None):
    return {"functionCall": {"name": name, "args": args}} | ({"thoughtSignature": sig} if sig else {})


def test_agent_runs_on_gemini_directly(tmpdb, monkeypatch):
    from retire import llmlog, usage
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    monkeypatch.setitem(llmlog.PRICING, "gemini-4-neon", {"input": 3.0, "output": 15.0, "cache_read": 0.15})
    s = _settings(max_holding_weight_pct=99)
    s.raw["agent"] = {"provider": "gemini", "model": "gemini-4-neon", "effort": "low", "max_tokens": 4000}
    fake = FakeGemini([
        [_fc("sizing", {"ticker": "AAA"}, sig="SIG1"), _fc("price_history", {"ticker": "AAA"})],
        503,                                                 # retried
        [{"text": "thinking out loud", "thoughtSignature": "SIG2"}],   # no call: nudged
        [_fc("submit_answer", ANSWER, sig="SIG3")],
    ])
    out = agent.review_alert(s, _alert(tmpdb), _closes(), ["big move"], mode="backfill", client=fake)
    url, first = fake.sent[0]
    assert url.endswith("/models/gemini-4-neon:generateContent")
    assert first["generationConfig"] == {"maxOutputTokens": 4000,
                                         "thinkingConfig": {"thinkingLevel": "low", "includeThoughts": True}}
    assert "You are the risk manager" in first["systemInstruction"]["parts"][0]["text"]
    assert {d["name"] for d in first["tools"][0]["functionDeclarations"]} == {t["name"] for t in agent.TOOLS}
    bodies = [b for _, b in fake.sent]
    assert all(b["systemInstruction"] == first["systemInstruction"] and b["tools"] == first["tools"] for b in bodies)
    second = bodies[1]["contents"]
    assert second[1] == {"role": "model", "parts": [_fc("sizing", {"ticker": "AAA"}, sig="SIG1"),
                                                     _fc("price_history", {"ticker": "AAA"})]}   # signature kept
    resp = [p["functionResponse"] for p in second[2]["parts"]]
    assert [r["name"] for r in resp] == ["sizing", "price_history"]
    assert "result" in resp[0]["response"] and "error" in resp[1]["response"]   # price_history without days
    assert bodies[2] == bodies[1]                              # the 503 retry sent the same request
    assert bodies[3]["contents"][-1]["parts"][-1]["text"].startswith("Please call submit_answer")
    assert out["answer"].decision == "TRIM" and out["turns"] == 3
    per_turn = (1000 * 3.0 + 200 * 15.0 + 3000 * 0.15) / 1e6
    assert abs(out["cost_usd"] - 3 * per_turn) < 1e-9 and usage.month_to_date_usd() >= 3 * per_turn
    with db.connect() as conn:
        assert conn.execute("SELECT model FROM decisions WHERE model LIKE 'agent_%'").fetchone()[0] == \
            "agent_gemini-4-neon"
    with llmlog.connect() as conn:
        logged = conn.execute("SELECT cached_tokens, ok FROM llm_calls WHERE provider='gemini' ORDER BY id").fetchall()
    assert [r[1] for r in logged] == [1, 0, 1, 1]               # the 503 is logged as a failed call
    assert [r[0] for r in logged if r[1]] == [3000, 3000, 3000]


def test_gemini_explicit_cache_and_fallback(tmpdb):
    agent._GEMINI_CACHES.clear()
    c = agent.DEFAULTS | {"provider": "gemini", "model": "gemini-4-neon", "effort": "low", "cache": "explicit"}
    ok = FakeGemini([[{"text": "hi"}]], cache_status=200)
    chat = agent._GeminiChat(c, ok)
    chat.start("brief")
    chat.turn(1, "agent:x:turn1", None, None)
    _, body = ok.sent[-1]
    assert body["cachedContent"] == "cachedContents/abc" and "systemInstruction" not in body and "tools" not in body
    agent._GEMINI_CACHES.clear()
    refused = FakeGemini([[{"text": "hi"}]], cache_status=400)
    chat = agent._GeminiChat(c, refused)
    chat.start("brief")
    chat.turn(1, "agent:y:turn1", None, None)
    _, body = refused.sent[-1]
    assert "cachedContent" not in body and body["systemInstruction"] and body["tools"]   # fell back to implicit
    agent._GEMINI_CACHES.clear()


def test_every_alert_sends_calm_moves_to_the_agent():
    s = _settings(every_alert=True)
    calm = {"llm": {"catalyst_type": "company_news", "confidence": "high", "explains_move": True, "event_tags": []}}
    assert escalate.alert_reasons(s, _move(-5.0), calm, {"weight": 10}) == ["every move alert gets a review"]
    assert "big move" in escalate.alert_reasons(s, _move(-8.0), calm, {"weight": 10})[0]   # real reasons come first


def test_alert_email_shows_momentum_and_every_alert_goes_to_the_agent(tmpdb, monkeypatch):
    from retire import detector, jobs, notify, triage
    s = _settings(every_alert=True)
    s.raw["decisions"] = {"enabled": True, "in_email": True,
                          "models": {"momentum": {"provider": "rule", "model": "drop_below_50d"},
                                     "opus": {"provider": "anthropic", "model": "x", "live": False}}}
    closes = _closes()
    calm = {"llm": {"catalyst_type": "product", "company_specific": True, "confidence": "high", "explains_move": True,
                    "event_tags": [], "headline": "h", "summary": "s"}, "sources": [], "items": []}
    monkeypatch.setattr(detector, "analyze", lambda *a, **k: _move(-5.0))
    monkeypatch.setattr(triage, "triage", lambda *a, **k: calm)
    sent, ran = [], []
    monkeypatch.setattr(notify, "deliver", lambda subject, html, **k: sent.append(html) or "sent")
    monkeypatch.setattr(jobs, "escalate_alert", lambda settings, alert_id, reasons, closes: ran.append(reasons) or "ran")
    summary = {"moves": [], "alerts": [], "errors": []}
    jobs._check_one(s, "AAA", closes, {"AAA": {"weight": 10.0, "value": 1000.0, "qty": 150, "day_change": -50.0}},
                    {"total_value": 20000.0, "day_change": -300.0}, summary, [], False)
    assert ran == [["every move alert gets a review"]]
    assert "The momentum rule" in sent[0]
    with db.connect() as conn:
        models = {r["model"] for r in conn.execute("SELECT model FROM decisions").fetchall()}
    assert models == {"momentum", "news_prior"}       # no Opus one-shot asked


def test_agent_run_becomes_a_phoenix_trace(tmpdb, monkeypatch):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from retire import tracing
    mem = InMemorySpanExporter()

    def fake_tracer(c):
        tp = TracerProvider()
        tp.add_span_processor(SimpleSpanProcessor(mem))
        return tp, tp.get_tracer("t")

    monkeypatch.setattr(tracing, "_tracer", fake_tracer)
    monkeypatch.setattr(tracing, "_up", lambda *a, **k: True)
    s, closes = _settings(), _closes()
    alert = _alert(tmpdb)
    fake = FakeClient([
        ([_block("tool_use", id="t1", name="price_history", input={"ticker": "AAA", "days": 10}),
          _block("tool_use", id="t2", name="price_history", input={"ticker": "ZZZ", "days": 10})], "tool_use"),
        ([_block("tool_use", id="t3", name="submit_answer", input=ANSWER)], "tool_use"),
    ])
    agent.review_alert(s, alert, closes, ["big move"], client=fake)     # exports at the end of the run
    spans = {sp.name: sp for sp in mem.get_finished_spans()}
    kinds = [sp.attributes["openinference.span.kind"] for sp in mem.get_finished_spans()]
    assert sorted(kinds) == ["AGENT", "LLM", "LLM", "TOOL", "TOOL"]
    root = next(sp for sp in mem.get_finished_spans() if sp.attributes["openinference.span.kind"] == "AGENT")
    assert "TRIM" in root.name and '"decision": "TRIM"' in root.attributes["output.value"]
    tools = [sp for sp in mem.get_finished_spans() if sp.attributes["openinference.span.kind"] == "TOOL"]
    assert all(sp.parent.span_id == root.context.span_id for sp in tools)
    assert '"rows"' in tools[0].attributes["output.value"] and "unknown symbol" in tools[1].attributes["output.value"]
    assert json.loads(tools[0].attributes["input.value"]) == {"ticker": "AAA", "days": 10}
    assert "turn 1" in spans and "price_history" in spans["turn 1"].attributes["output.value"]


def test_tracing_is_skipped_quietly_when_phoenix_is_off(tmpdb):
    from retire import tracing
    assert tracing.export(None, 1) is False          # conftest: nothing listening


def test_brief_context_lines(tmpdb, monkeypatch):
    from retire import briefing
    s, closes = _settings(), _closes()
    alert = _alert(tmpdb)
    d = alert["date"]
    with db.connect() as conn:
        db.save_alert(conn, d, "BBB", -6.0, -5.0, -3.1, True, None)                       # same day, another stock
        old = db.save_alert(conn, "2026-01-01", "AAA", -5.0, -4.0, -2.8, True, None)
        conn.execute("UPDATE alerts SET date = date(?, '-20 days') WHERE id = ?", (d, old))
        db.save_decision(conn, {"alert_id": old, "model": "momentum", "decision": "SELL", "p_sell": 0.51,
                                "reasoning": "r", "mode": "live"})
        db.record_run(conn, "regime", "2026-05", "ok", json.dumps({"regime": {"month": "2026-05", "exposure": 0.75}}))
    ctx = decide.build_context(s, alert, closes)
    text = briefing.context_lines(s, ctx, closes, ["big move: -9.0%", briefing.EVERY_ALERT])
    assert text.splitlines()[0] == "Risk flags: big move: -9.0%"
    assert "mixed, 75%" in text and "Cash: $0 (0.0% of the portfolio)" in text
    assert "Other alerts today: BBB -6.0% (z -3.1)." in text
    assert "alert -5.0%" in text and "Open buy-back: the momentum rule said SELL" in text
    assert briefing.risk_flags([briefing.EVERY_ALERT]) == "Risk flags: none (an ordinary move alert)"
    # A failing piece is left out, never raised; past alerts skip the "now only" parts.
    monkeypatch.setattr(briefing, "_regime", lambda *a: 1 / 0)
    calls = []
    monkeypatch.setattr(briefing, "_earnings", lambda *a: calls.append(a))
    text = briefing.context_lines(s, ctx, closes, [], live=False)
    assert "regime" not in text and calls == []


def test_prompts_frame_a_risk_manager_not_a_trader():
    from retire import agent, decide
    text = agent.base_prompt()
    assert "risk manager" in text and "not to trade for profit" in text
    assert "do better than simply holding" not in text and "weigh them evenly" not in text
    assert "deep or lasting loss costs more than" in text and agent.PROMPT_VERSION == "risk-1"
    one = decide.system_prompt()
    assert "not to trade for profit" in one and "costs return" not in one and "evenly" not in one
    assert decide.PROMPT_VERSION == "v2"
