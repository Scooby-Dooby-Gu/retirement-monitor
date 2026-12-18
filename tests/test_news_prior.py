"""News vs no-news base rate (retire/news_prior.py): the rule, logging, backfill, scoring, the Opus brief."""
import pytest

from retire import agent, db, decide, learn, llmlog, news_prior, notify

from test_agent import ANSWER, FakeClient, _alert, _block, _closes, _settings


@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(notify, "OUT_DIR", tmp_path)
    llmlog.configure({})
    return tmp_path


NEWS = {"catalyst_type": "guidance", "company_specific": True, "confidence": "high", "explains_move": True}
NO_NEWS = {"catalyst_type": "no_clear_news", "company_specific": False, "confidence": "medium"}


@pytest.mark.parametrize("raw,t,decision,p", [
    (-9, NEWS, "SELL", 0.55),                          # drop with news: drift continues
    (-9, NO_NEWS, "HOLD", 0.45),                       # drop without news: partial reversal
    (9, NEWS, "HOLD", 0.45),                           # jump with news: keeps going
    (9, NO_NEWS, "SELL", 0.55),                        # jump without news: gives some back
    (-9, NEWS | {"explains_move": False}, "HOLD", 0.45),   # news that doesn't explain the move counts as none
])
def test_rule(raw, t, decision, p):
    out = news_prior.prior(raw, t)
    assert out["decision"] == decision and out["p_sell"] == pytest.approx(p)


@pytest.mark.parametrize("t", [None, {}, {"catalyst_type": "macro_or_sector", "company_specific": False},
                               NEWS | {"confidence": "low"}])
def test_no_lean(t):
    assert news_prior.prior(-9, t) is None
    assert "no lean" in news_prior.brief_line(None)


def test_backfill_logs_once_and_learning_loop_scores_it(tmpdb):
    closes = _closes()
    d = closes.index[200].strftime("%Y-%m-%d")
    with db.connect() as conn:
        a1 = db.save_alert(conn, d, "AAA", -9, -8, -5, True, {"llm": NEWS})
        db.save_alert(conn, d, "BBB", 6, 5, 3, False, {"llm": {"catalyst_type": "macro_or_sector"}})
        db.save_alert(conn, d, "BBB", 7, 6, 3, True, None)
    assert news_prior.backfill() == 1
    assert news_prior.backfill() == 0
    with db.connect() as conn:
        row = db.decisions_for(conn, a1)["news_prior"]
    assert row["decision"] == "SELL" and row["mode"] == "backfill" and row["model_id"] == "rule"
    assert learn.score_calls(closes) == 2
    board = {(r["model"], r["horizon"]) for r in learn.scoreboard()}
    assert ("news_prior", 20) in board


def test_learning_run_backfills_but_writes_no_lessons_for_the_rule(tmpdb):
    closes = _closes()
    d = closes.index[200].strftime("%Y-%m-%d")
    with db.connect() as conn:
        db.save_alert(conn, d, "AAA", -9, -8, -5, True, {"llm": NO_NEWS})
    out = learn.run(_settings(), closes, client=object())   # a client that would fail if called
    assert out["news_prior_added"] == 1 and out["scored"] == 2 and out["lessons"] == 0


def test_brief_includes_the_lean():
    line = news_prior.brief_line(news_prior.prior(-9, NO_NEWS))
    assert "no clear news" in line and "0.45" in line


def test_opus_sees_the_lean_and_the_rule_is_logged_beside_it(tmpdb):
    s, closes = _settings(), _closes()
    alert = _alert(tmpdb)                               # a -9% drop on a guidance cut
    fake = FakeClient([([_block("tool_use", id="x", name="submit_answer", input=ANSWER)], "tool_use")])
    agent.review_alert(s, alert, closes, ["big move"], client=fake)
    brief = fake.sent[0]["messages"][0]["content"]
    assert "News base rate" in brief and "company news explains it" in brief and "0.55" in brief
    with db.connect() as conn:
        rows = db.decisions_for(conn, alert["id"])
    assert rows["news_prior"]["decision"] == "SELL" and "opus_agent" in rows


def test_agent_brief_carries_the_momentum_call_and_50_day_average(tmpdb):
    s, closes = _settings(), _closes()
    alert = _alert(tmpdb)
    fake = FakeClient([([_block("tool_use", id="x", name="submit_answer", input=ANSWER)], "tool_use")])
    agent.review_alert(s, alert, closes, ["big move"], client=fake)
    brief = fake.sent[0]["messages"][0]["content"]
    ctx = decide.build_context(s, alert, closes)
    want = "SELL" if ctx["raw_pct"] < 0 and ctx["price"] < ctx["ma50"] else "HOLD"
    assert f"Momentum rule (fixed, no model" in brief and f"): {want}." in brief
    assert f"50-day average ${ctx['ma50']:.2f}" in brief


def test_momentum_line_without_50_closes():
    assert "no call" in agent.momentum_line({"ma50": float("nan")})
