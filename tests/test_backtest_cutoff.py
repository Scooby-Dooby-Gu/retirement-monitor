"""Look-ahead split in backtests: results before / grey / after each model's training cutoff."""
from retire import backtest

CUT = {"neon": "2026-03-31", "opus": "2026-06-30", "gemini": "2026-03-31"}


def test_cutoff_for_by_longest_prefix():
    assert backtest.cutoff_for("neon_agent_new", CUT) == "2026-03-31"
    assert backtest.cutoff_for("opus_v2", CUT) == "2026-06-30"
    assert backtest.cutoff_for("momentum", CUT) is None
    assert backtest.cutoff_for("x", {"o": "2025-01-01", "opus": "2026-06-30"}) is None
    assert backtest.cutoff_for("opus", {"o": "2025-01-01", "opus": "2026-06-30"}) == "2026-06-30"


def test_grey_and_clean_dates():
    assert backtest.clean_from("2026-03-31") == ("2026-04-01", "2026-05-01")
    assert backtest.clean_from("2026-05-18") == ("2026-06-01", "2026-07-01")
    assert backtest.clean_from("2026-06-30", grey_months=2) == ("2026-07-01", "2026-09-01")
    assert [backtest.period(d, "2026-03-31") for d in ("2026-03-31", "2026-04-15", "2026-05-01")] == \
        ["before", "grey", "after"]


def row(aid, date, model, correct, va=0.0):
    return {"alert_id": aid, "date": date, "model": model, "horizon": 20, "complete": True, "mode": "x",
            "decision": "SELL" if va else "HOLD", "correct": correct, "value_added_usd": va, "brier": 0.2,
            "correct_rel": correct, "value_added_rel_usd": va, "brier_rel": 0.2}


def test_split_puts_model_and_baselines_on_the_same_alerts():
    rows = []
    for i, d in enumerate(["2026-01-05", "2026-02-05", "2026-04-10", "2026-06-01", "2026-07-01"]):
        before = d < "2026-04-01"
        rows += [row(i, d, "neon_agent", before, 100.0 if before else -50.0),
                 row(i, d, "always HOLD", not before), row(i, d, "always SELL", before, 10.0),
                 row(i, d, "momentum", True)]
    out = {x["period"]: x for x in backtest.cutoff_split(rows, 20, CUT) if x["model"] == "neon_agent"}
    assert (out["before"]["n"], out["grey"]["n"], out["after"]["n"]) == (2, 1, 2)
    assert out["before"]["hit_rate_pct"] == 100 and out["after"]["hit_rate_pct"] == 0
    assert out["before"]["value_added_usd"] == 200 and out["after"]["value_added_usd"] == -100
    assert out["after"]["baselines"]["always HOLD"]["hit_rate_pct"] == 100
    assert all(x["model"] != "momentum" for x in backtest.cutoff_split(rows, 20, CUT))   # rules have no cutoff


def test_horizons_from_config():
    from retire.config import Settings
    assert backtest.horizons_for(Settings(raw={"backtest": {"horizons": [120, 20, 60, 20]}}, positions=[], cash={})) \
        == [20, 60, 120]
    assert backtest.horizons_for(Settings(raw={}, positions=[], cash={})) == [1, 5, 20, 60, 120]


def test_rule_models_sit_with_the_baselines_and_longer_horizons_count_only_completed():
    rows = []
    for i, d in enumerate(["2026-06-01", "2026-07-01", "2026-08-01"]):
        rows += [row(i, d, "neon_agent", True), row(i, d, "always HOLD", True), row(i, d, "always SELL", False),
                 row(i, d, "momentum", i == 0)]
    long = [r | {"horizon": 120, "complete": r["alert_id"] == 0} for r in rows]
    after20 = [x for x in backtest.cutoff_split(rows, 20, CUT) if x["period"] == "after"][0]
    assert after20["n"] == 3 and round(after20["baselines"]["momentum"]["hit_rate_pct"]) == 33
    after120 = [x for x in backtest.cutoff_split(long, 120, CUT) if x["period"] == "after"][0]
    assert after120["n"] == 1                                         # alerts without 120 days of history left out


def test_max_drawdown():
    assert backtest.max_drawdown([100, 110, 88, 120, 90]) == 0.25
    assert backtest.max_drawdown([100, 101, 102]) == 0.0


def risk_row(aid, model, f, dd, ddw, ret, pos=1000.0, **kw):
    return {"alert_id": aid, "model": model, "horizon": 60, "complete": True, "sell_fraction": f, "repeat_sell": False,
            "position_usd": pos, "dd_hold_pct": dd, "dd_with_pct": ddw, "fwd_return_pct": ret, **kw}


def test_risk_scorecard_protection_and_false_alarms():
    rows = [risk_row(1, "m", 1.0, 30, 0, -25), risk_row(2, "m", 0.0, 20, 20, -18),   # big drops: one protected
            risk_row(3, "m", 0.5, 5, 2.5, 10), risk_row(4, "m", 0.0, 3, 3, 4)]       # one false alarm (half sold)
    c = backtest.risk_scorecard(rows, 60, ["m"])[0]
    assert (c["n"], c["big_drops"], c["big_drops_acted"]) == (4, 2, 1)
    assert round(c["big_drop_avoided_pct"]) == 60                    # 30 of 50 points of drawdown, equal sizes
    assert c["false_alarms"] == 1 and c["false_alarm_upside_pct"] == 5.0 and c["false_alarm_usd"] == 50.0
    assert c["actions_per_alert"] == 0.5
    assert c["tail_hold_usd"] == -290.0 and c["tail_with_usd"] == -180.0 + 50.0 + 40.0
