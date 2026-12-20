"""research/dspy_neon: the risk metric, the date split, the prompt lint and the GEPA adapter, with no model calls.
The adapter and DSPy tests run only where gepa/dspy are installed (.venv-dspy); the rest run everywhere."""
from types import SimpleNamespace

import pytest

from research.dspy_neon import cases, metric
from research.dspy_neon.cases import Case

SETTINGS = SimpleNamespace(raw={}, tz="America/New_York", tickers=["AAA", "BBB"])
BOOK = {"vals": {"AAA": 100.0, "BBB": 900.0}, "total": 1000.0, "sector": {"AAA": "XLK", "BBB": "XLF"}}  # AAA 10%


def case(path, *, aid=1, date="2026-06-01", move=-6.0, book=BOOK):
    return Case(alert_id=aid, date=date, ticker="AAA", move_pct=move, split="dev", exec_price=100.0,
                path=[float(x) for x in path], position_usd=100.0, book=book, alert={"id": aid})


def score(c, f):
    return metric.score(cases.row_for(c, SETTINGS, "m", "SELL" if f >= 1 else ("HOLD" if f == 0 else "TRIM"), f))


def test_big_drop_scores_the_share_sold():
    c = case([95, 85, 80, 90])                       # 20% below the alert price at worst
    assert score(c, 0.0)[0] == 0.0
    assert score(c, 1.0)[0] == 1.0
    assert score(c, 0.5)[0] == 0.5
    assert "big drop" in score(c, 0.0)[1]


def test_false_alarm_costs_at_most_half_and_noise_sale_costs_extra():
    up = case([101, 103, 112])                       # never below the alert price, ends +12%
    assert score(up, 0.0)[0] == 1.0
    s, fb = score(up, 1.0)
    assert s == pytest.approx(1 - metric.FALSE_ALARM_MAX - metric.NOISE_SALE)
    assert "false alarm" in fb and "noise" in fb


def test_moderate_dip_held_costs_a_little():
    dip = case([96, 90, 101])                        # 10% below, recovers
    s, _ = score(dip, 0.0)
    assert s == pytest.approx(1 - metric.DIP_MAX * 0.5)
    assert score(dip, 1.0)[0] > s - 0.01             # selling avoids the dip cost but pays the false-alarm cost


def test_cap_miss_only_when_selling_this_holding_would_fix_it():
    heavy = {"vals": {"AAA": 150.0, "BBB": 50.0}, "total": 200.0, "sector": {"AAA": "XLK", "BBB": "XLF"}}
    c = case([100, 100, 100], book=heavy)            # AAA is 75% of the portfolio: over the 35% holding cap
    assert score(c, 0.0)[0] == pytest.approx(1 - metric.CAP_MISS)
    assert "limit" in score(c, 0.0)[1]
    assert score(c, 1.0)[0] == pytest.approx(1 - metric.NOISE_SALE)
    sector = {"vals": {"AAA": 100.0, "BBB": 100.0, "CCC": 800.0}, "total": 1000.0,
              "sector": {"AAA": "XLK", "BBB": "XLF", "CCC": "XLK"}}
    assert score(case([100, 100], book=sector), 0.0)[0] == 1.0   # sector over its cap, but AAA can't fix it


def test_rows_feed_the_backtest_scorecard():
    rows = [cases.row_for(case([95, 80], aid=1), SETTINGS, "m", "SELL", 1.0),
            cases.row_for(case([101, 110], aid=2), SETTINGS, "m", "HOLD", 0.0)]
    card = metric.set_scorecard(rows, ["m"])[0]
    assert card["n"] == 2 and card["actions_per_alert"] == 0.5


def test_splits_by_date_and_keeps_same_day_alerts_together():
    cs = [case([100], aid=i, date=d) for i, d in enumerate(
        ["2026-05-01", "2026-05-02", "2026-05-03", "2026-05-03", "2026-05-04"])]
    cs = cases.assign_splits(list(reversed(cs)), dev_share=0.6)
    assert [c.split for c in cs] == ["dev", "dev", "test", "test", "test"]
    assert max(c.date for c in cs if c.split == "dev") < min(c.date for c in cs if c.split == "test")


def test_use_db_refuses_the_live_database():
    from retire.config import DB_PATH
    with pytest.raises(ValueError):
        with cases.use_db(DB_PATH):
            pass


# ---- needs gepa (.venv-dspy) -----------------------------------------------------------------------------

def test_lint_rejects_learnt_cases():
    aa = pytest.importorskip("research.dspy_neon.agent_adapter")
    seed = "You are the risk manager. Most alerts need no action."
    assert aa.lint(seed + " Be careful.", seed, ["AAA"]) is None
    assert "AAA" in aa.lint(seed + " Sell AAA on drops.", seed, ["AAA"])
    assert "date" in aa.lint(seed + " As on 2026-06-01.", seed, ["AAA"])
    assert "grew" in aa.lint(seed * 2, seed, ["AAA"])


def test_adapter_swaps_the_prompt_only_while_running_and_scores_outcomes():
    pytest.importorskip("gepa")
    from retire import agent
    from research.dspy_neon import agent_adapter as aa

    live = agent.base_prompt
    seen = []

    def runner(settings, c, closes, client, tag):
        seen.append(agent.base_prompt())
        return aa.Outcome(alert_id=c.alert_id, decision="SELL", sell_fraction=1.0, p_lower=0.7,
                          reasoning="r", brief="b", cost_usd=0.01)

    seed = "Risk manager prompt."
    ad = aa.NeonAgentAdapter(SETTINGS, None, seed, budget_usd=1.0, use_batch=False, runner=runner)
    batch = [case([95, 80], aid=1), case([101, 112], aid=2)]
    res = ad.evaluate(batch, {aa.COMPONENT: "Candidate prompt."}, capture_traces=True)
    assert seen == ["Candidate prompt.", "Candidate prompt."]
    assert agent.base_prompt is live
    assert res.scores[0] == 1.0 and res.scores[1] < 1.0
    assert ad.spent == pytest.approx(0.02)
    refl = ad.make_reflective_dataset({aa.COMPONENT: "x"}, res, [aa.COMPONENT])
    assert set(refl) == {aa.COMPONENT} and "Feedback" in refl[aa.COMPONENT][0]

    seen.clear()   # a candidate that names a holding is not run at all
    res = ad.evaluate(batch, {aa.COMPONENT: "Always sell AAA."}, capture_traces=False)
    assert seen == [] and res.scores == [0.0, 0.0]

    ad.spent = ad.budget   # nothing runs once the budget is spent
    res = ad.evaluate(batch, {aa.COMPONENT: "Candidate prompt."})
    assert seen == [] and res.scores == [0.0, 0.0]


def test_oneshot_metric_with_a_dummy_model():
    dspy = pytest.importorskip("dspy")
    from dspy.utils import DummyLM
    from research.dspy_neon import oneshot

    dspy.configure(lm=DummyLM([{"decision": "SELL", "p_sell": "0.8", "reasoning": "falling"}]))
    prog = oneshot.program()
    assert "risk manager" in prog.signature.instructions
    ex = dspy.Example(alert="AAA fell 6%", case=case([95, 80])).with_inputs("alert")
    out = oneshot.make_metric(SETTINGS)(ex, prog(alert=ex.alert))
    assert out.score == 1.0 and "big drop" in out.feedback
