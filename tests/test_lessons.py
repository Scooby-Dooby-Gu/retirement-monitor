"""Gated lessons: the store and its state machine, tag matching, the brief block, the gate checks and a whole
round with a fake agent and a fake Opus (no model calls, no money)."""
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from research.dspy_neon import lesson_round as lr
from research.dspy_neon.agent_adapter import Outcome
from research.dspy_neon.cases import Case
from retire import db, lessons, notify, scheduler, states

SETTINGS = SimpleNamespace(raw={}, tz="America/New_York", tickers=["AAA", "BBB"], name=lambda t: "Aaa Corp")
BOOK = {"vals": {"AAA": 100.0, "BBB": 900.0}, "total": 1000.0, "sector": {"AAA": "XLK", "BBB": "XLF"}}


# ---------------------------------------------------------------- store

def test_store_status_machine_and_versions(tmpdb):
    with db.connect() as conn:
        assert lessons.current_version(conn) == "L0"
        a = lessons.add(conn, round_="2027-01", text="Earnings drops below trend deserve a closer look.",
                        tags={"move": "down", "bogus": ["x"]}, cites=[3, 1, 1], against=[], prompt="risk-1")
        x = lessons.get(conn, a)
        assert x["tags"] == {"move": ["down"]} and x["cites"] == [1, 3] and x["status"] == "candidate"
        lessons.update(conn, a, status="live", margin=0.05)
        assert lessons.current_version(conn) == "L1" and lessons.live_ids(conn) == [a]
        lessons.update(conn, a, fails=1)                      # no change to the live set: same version
        assert lessons.current_version(conn) == "L1"
        with pytest.raises(states.InvalidTransition):
            lessons.update(conn, a, status="candidate")
        lessons.update(conn, a, status="retired", note="failed twice")
        assert lessons.current_version(conn) == "L2" and lessons.live_ids(conn) == []
        assert lessons.blocked_texts(conn) == ["Earnings drops below trend deserve a closer look."]


def test_matching_pick_and_block():
    t = {"move": "down", "trend": "below_50d", "market": "uptrend", "sector": "IGV"}
    assert lessons.matches({"move": ["down"], "trend": ["below_50d", "above_50d"]}, t)
    assert not lessons.matches({"move": ["up"]}, t)
    live = [{"id": i, "text": f"lesson {i}", "tags": {"move": ["down"]}, "margin": m, "profile": "p1"}
            for i, m in [(1, 0.01), (2, 0.05), (3, 0.03), (4, 0.04)]]
    live.append({"id": 5, "text": "other owners", "tags": {}, "margin": 0.9, "profile": "p0"})
    live.append({"id": 6, "text": "rises", "tags": {"move": ["up"]}, "margin": 0.9, "profile": "p1"})
    picked = lessons.pick(live, t, profile="p1")
    assert [x["id"] for x in picked] == [2, 4, 3]           # at most 3, largest margin first, profile and tags match
    block = lessons.brief_block(picked)
    assert block.count("\n- ") == 3 and "not orders" in block
    assert lessons.brief_block([]) is None


def test_for_alert_is_off_unless_configured(tmpdb):
    s = SimpleNamespace(raw={"learning": {"lessons": False}})
    assert lessons.for_alert(s, {}, pd.DataFrame()) == (None, "off", [])


def test_market_trend():
    idx = pd.bdate_range("2025-01-01", periods=260)
    up = pd.DataFrame({"SPY": range(100, 360)}, index=idx)
    assert lessons.market_trend(up, str(idx[-1].date())) == "uptrend"
    assert lessons.market_trend(up.iloc[::-1].set_axis(idx), str(idx[-1].date())) == "downtrend"
    assert lessons.market_trend(up.iloc[:50], str(idx[49].date())) == "unknown"


def test_decision_records_lesson_set(tmpdb):
    with db.connect() as conn:
        aid = db.save_alert(conn, "2026-11-05", "AAA", -9, -8, -5, True, None)
        db.save_decision(conn, {"alert_id": aid, "model": "agent_x", "decision": "HOLD", "p_sell": 0.3,
                                "mode": "live", "lesson_set": "L3", "lessons_shown": "[2, 5]"})
        r = db.decisions_for(conn, aid)["agent_x"]
    assert r["lesson_set"] == "L3" and r["lessons_shown"] == "[2, 5]"


# ---------------------------------------------------------------- gate checks

def _cmp(**kw):
    c = {"n": 12, "base": 0.70, "lesson": 0.80, "momentum": 0.75, "gain": 0.10, "gain_without_best": 0.05,
         "floor": 0.06, "sell_rate_base": 0.30, "sell_rate_lesson": 0.45, "big_drops": 4,
         "big_drops_sold_base": 2, "big_drops_sold_lesson": 3}
    return c | kw


def test_gate_checks():
    assert lr.passed(lr.gate_checks(_cmp()))
    for bad, name in [({"n": 9}, "enough test cases"), ({"floor": 0.12}, "noise floor"),
                      ({"floor": None}, "noise floor"), ({"lesson": 0.74}, "momentum"),
                      ({"gain_without_best": -0.01}, "best case"), ({"sell_rate_lesson": 0.56}, "SELL rate"),
                      ({"big_drops_sold_lesson": 1}, "big drops")]:
        checks = lr.gate_checks(_cmp(**bad))
        assert not lr.passed(checks) and name in lr.failed(checks)


def test_noise_floor_shrinks_with_n():
    assert lr.floor_for(0.2, 16) == pytest.approx(0.1)
    assert lr.floor_for(None, 16) is None


def test_lint_lesson():
    dev = [lr.Tagged(_case(i, "dev", -6), {"move": "down"}, "HOLD") for i in range(10)]
    ok = {"text": "A drop with no clear news is usually noise.", "tags": {"move": ["down"]},
          "cites": list(range(10)) + [99], "against": [], "contradicts": []}
    clean, why = lr.lint_lesson(ok, SETTINGS, dev)
    assert why is None and clean["cites"] == list(range(10))          # 99 isn't a matching dev case
    assert lr.lint_lesson(ok | {"text": "AAA drops are noise."}, SETTINGS, dev)[1] == "names a holding or a date"
    assert lr.lint_lesson(ok | {"text": "Since May 3 drops are noise."}, SETTINGS, dev)[1] == "names a holding or a date"
    assert "no tags" in lr.lint_lesson(ok | {"tags": {}}, SETTINGS, dev)[1]
    assert "need 8" in lr.lint_lesson(ok | {"cites": [1, 2]}, SETTINGS, dev)[1]


def test_reflection_prompt_is_dev_only_and_anonymised():
    dev = [lr.Tagged(_case(i, "dev", -6, big=i % 2 == 0), {"move": "down", "market": "uptrend"}, "HOLD")
           for i in range(4)]
    base = {i: {"decision": "HOLD", "sell_fraction": 0.0, "reasoning": "AAA (Aaa Corp) looks fine."} for i in range(4)}
    text = lr.reflect_prompt(SETTINGS, dev, base, [], ["an old idea"])
    assert "AAA" not in text and "Aaa Corp" not in text and "[the stock]" in text
    assert "move=down" in text and "an old idea" in text
    system = lr.reflect_system({"who": "a couple", "years_to_retirement": 30, "accounts": "IRA", "goal": "growth",
                                "new_money_here": False})
    assert "IRA" in system and "30 years" in system and "risk manager" in system


# ---------------------------------------------------------------- a whole round, faked

def _case(aid, split, move, big=False, date=None):
    path = [95, 85, 80, 82] if big else [99, 101, 104, 106]
    return Case(alert_id=aid, date=date or f"2026-{6 if split == 'dev' else 9}-{(aid % 27) + 1:02d}", ticker="AAA",
                move_pct=move, split=split, exec_price=100.0, path=[float(x) for x in path], position_usd=100.0,
                book=BOOK, alert={"id": aid})


def _tagged(n_dev=40, n_test=30):
    out = []
    for i in range(n_dev + n_test):
        split = "dev" if i < n_dev else "test"
        down = i % 2 == 0
        out.append(lr.Tagged(_case(i, split, -7 if down else 7, big=down and i % 10 == 0),
                             {"move": "down" if down else "up", "market": "uptrend", "trend": "above_50d"}, "HOLD"))
    return out


class FakeBatch:
    def __init__(self, left):
        self.spent = 0.0

    def run(self, jobs):
        self.spent = 0.04 * len(jobs)
        return [j(None) for j in jobs]


def _runner(sell_with_lesson):
    def run(settings, case, closes, client, tag, lessons_block=None, ref="gepa"):
        noise = tag.endswith("-2") and case.alert_id % 9 == 0          # run 2 answers a few cases differently
        f = 1.0 if (lessons_block and sell_with_lesson(case)) or noise else 0.0
        return Outcome(alert_id=case.alert_id, decision="SELL" if f else "HOLD", sell_fraction=f, reasoning="r",
                       cost_usd=0.04)
    return run


def _round(tmp_path, proposals, sell_with_lesson, rid="2027-01", budget=10.0):
    def reflect_fn(settings, dev, base, live, blocked, client=None, spend=None):
        assert all(t.case.split == "dev" for t in dev)                 # Opus never sees a test case
        return [lr.lint_lesson(p, settings, dev)[0] for p in proposals], []
    return lr.run_round(SETTINGS, budget=budget, runner=_runner(sell_with_lesson), client_factory=FakeBatch,
                        reflect_fn=reflect_fn, runs_path=tmp_path / "runs.jsonl", round_id=rid,
                        prepared=(_tagged(), pd.DataFrame()))


DOWN = {"text": "A sharp drop that keeps sliding is worth protecting against.", "tags": {"move": ["down"]},
        "against": [], "contradicts": []}


def test_round_promotes_a_lesson_that_protects_big_drops(tmpdb, tmp_path, monkeypatch):
    monkeypatch.setattr(lr, "TEST_USES", tmp_path / "test_uses.jsonl")
    p = DOWN | {"cites": list(range(0, 40, 2))}
    rep = _round(tmp_path, [p], lambda c: c.loss_below_alert_pct >= 15)
    assert rep.noise["pairs"] >= lr.MIN_NOISE_PAIRS and rep.stopped is None
    assert [x["id"] for x in rep.promoted] == [1], rep.rejected
    with db.connect() as conn:
        x = lessons.get(conn, 1)
        assert x["status"] == "live" and x["tags"]["market"] == ["uptrend"]       # pinned to the tested trend
        assert lessons.current_version(conn) == "L1"
    assert rep.lesson_set == "L1" and (tmp_path / "test_uses.jsonl").read_text().count("lesson 1") == 1
    assert rep.spent_usd > 0 and (tmp_path / "rounds" / "2027-01.json").exists()
    # A second round reuses the stored baseline: only the new candidate's runs cost anything.
    rep2 = _round(tmp_path, [], lambda c: False, rid="2027-02")
    assert rep2.spent_usd == 0 and rep2.proposed == []


def test_round_rejects_a_lesson_that_only_sells_more(tmpdb, tmp_path, monkeypatch):
    monkeypatch.setattr(lr, "TEST_USES", tmp_path / "test_uses.jsonl")
    p = DOWN | {"cites": list(range(0, 40, 2))}
    rep = _round(tmp_path, [p], lambda c: True)                          # sells every drop
    assert rep.promoted == [] and "SELL rate" in rep.rejected[0]["why"]
    with db.connect() as conn:
        assert lessons.get(conn, 1)["status"] == "rejected" and lessons.current_version(conn) == "L0"


def test_round_waits_when_too_few_cases_match(tmpdb, tmp_path, monkeypatch):
    monkeypatch.setattr(lr, "TEST_USES", tmp_path / "test_uses.jsonl")
    p = DOWN | {"tags": {"move": ["down"], "trend": ["above_50d"]}, "cites": list(range(0, 40, 2))}
    monkeypatch.setattr(lr, "MIN_TEST", 50)
    rep = _round(tmp_path, [p], lambda c: True)
    assert rep.waiting and rep.waiting[0]["id"] == 1 and not (tmp_path / "test_uses.jsonl").exists()


def test_round_stops_at_the_budget(tmpdb, tmp_path):
    rep = _round(tmp_path, [DOWN | {"cites": list(range(0, 40, 2))}], lambda c: True, budget=0.0)
    assert rep.stopped and "budget" in rep.stopped and rep.proposed == []


# ---------------------------------------------------------------- schedule and email

def test_lessons_due_first_saturday_only_when_enabled():
    s = SimpleNamespace(raw={"learning": {"rounds": {"enabled": True, "time": "09:00"}}})
    tz = None
    assert scheduler._lessons_due(s, datetime(2027, 1, 1, 12, 0, tzinfo=tz)) == []       # Friday the 1st
    assert scheduler._lessons_due(s, datetime(2027, 1, 2, 8, 0, tzinfo=tz)) == []        # Sat 2nd, too early
    assert scheduler._lessons_due(s, datetime(2027, 1, 2, 9, 0, tzinfo=tz)) == ["2027-01"]
    assert scheduler._lessons_due(s, datetime(2027, 1, 20, 9, 0, tzinfo=tz)) == ["2027-01"]   # caught up later
    off = SimpleNamespace(raw={})
    assert scheduler._lessons_due(off, datetime(2027, 1, 2, 9, 0)) == []


def test_round_email_renders(tmpdb):
    rep = lr.RoundReport(round="2027-01", cases={"dev": {"n": 52}, "test": {"n": 37}},
                         noise={"pairs": 60, "sd": 0.2, "floor_at_10": 0.126, "floor_at_20": 0.089},
                         proposed=[{"id": 1}, {"id": 2}], promoted=[{"id": 1, "text": "T1", "margin": 0.02, "n_test": 12}],
                         rejected=[{"id": 2, "text": "T2", "why": "test gate: beats the noise floor"}],
                         lesson_set="L1", spent_usd=5.1, budget_usd=10)
    html = notify.render("lesson_round.html", r=rep, lessons_on=False)
    assert "2 proposed, 1 passed" in html and "T2" in html and "learning.lessons is off" in html
