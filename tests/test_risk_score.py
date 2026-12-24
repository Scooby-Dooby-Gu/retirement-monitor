"""retire/risk_score.py: one email when all 3 signals turn on, one when the score drops back below 3."""
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from retire import breadth, config, notify, risk_score, scheduler

WED = date(2026, 12, 16)


@pytest.fixture
def world(tmpdb, monkeypatch):
    """Set w["level"], w["stale"], w["day"] to choose what the signals say; w["sent"] collects subjects."""
    w = {"level": 1, "stale": False, "day": str(WED), "sent": []}

    def regime(data, lookback, today, refreshed):
        ind = {k: {"state": "risk_on" if i < w["level"] else "risk_off", "data_as_of": w["day"], "meaning": "m"}
               for i, k in enumerate(breadth.CHECKS)}
        return {"risk_appetite_composite": {"level": w["level"], "indicators": ind},
                "data_freshness": {"data_stale": w["stale"], "trading_days_behind_by_source": {}}}

    monkeypatch.setattr(breadth, "refresh", lambda s: {})
    monkeypatch.setattr(breadth, "load", lambda s: {})
    monkeypatch.setattr(breadth, "market_regime", regime)
    monkeypatch.setattr(notify, "deliver", lambda subject, html, **k: w["sent"].append(subject) or "emailed")
    return w


def _settings():
    return config.Settings(raw={"schedule": {"timezone": "America/New_York"}}, positions=[], cash={})


def _run(w, level):
    w["level"] = level
    return risk_score.run(_settings(), today=WED)


def test_emails_once_per_change(world):
    for level in (1, 2, 3, 3, 3, 2, 1, 3):
        assert _run(world, level)["status"] == "ok"
    assert world["sent"] == ["All 3 market signals are on", "Market signals dropped back to 2 of 3",
                             "All 3 market signals are on"]


def test_stale_data_is_reported_and_keeps_the_last_state(world):
    _run(world, 3)
    world["stale"] = True
    out = _run(world, 0)
    assert out["errors"] and out["status"] == "ok" and len(world["sent"]) == 1
    world["stale"] = False
    _run(world, 3)
    assert len(world["sent"]) == 1


def test_waits_for_todays_breadth_but_not_on_a_holiday(world):
    world["day"] = "2026-12-15"
    assert _run(world, 1)["status"] == "partial"
    world["day"] = "2026-12-24"
    assert risk_score.run(_settings(), today=date(2026, 12, 25))["status"] == "ok"


def test_due_after_the_breadth_build():
    job = next(j for j in scheduler.JOBS if j.kind == "risk_score")
    s, et = _settings(), ZoneInfo("America/New_York")
    assert job.due(s, datetime(2026, 12, 16, 17, 0, tzinfo=et)) == []
    assert job.due(s, datetime(2026, 12, 16, 17, 30, tzinfo=et)) == ["2026-12-16"]
    s.raw["breadth"] = {"alert": False}
    assert job.due(s, datetime(2026, 12, 16, 17, 30, tzinfo=et)) == []
    kinds = [j.kind for j in scheduler.JOBS]
    assert kinds.index("risk_score") == kinds.index("breadth") + 1
