"""scheduler.py: which jobs a tick runs, and the run-status state machine."""
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from retire import config, db, jobs, scheduler

ET = ZoneInfo("America/New_York")


@pytest.fixture
def tmpdb(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(jobs, "send_failure", lambda *a, **k: None)
    monkeypatch.setattr(scheduler.notify, "flush_outbox", lambda: {"sent": [], "gave_up": []})
    return tmp_path


def _settings(**raw):
    base = {"schedule": {"timezone": "America/New_York", "check_times": ["09:45", "15:45"], "recap_day": 1,
                         "recap_time": "08:00"},
            "weekly_review": {"day": "fri", "time": "17:00"}, "learning": {"time": "16:45"},
            "regime": {"enabled": False}}
    return config.Settings(raw=base | raw, positions=[], cash={})


def _kinds(s, now):
    return {j.kind: slots for j, slots in scheduler.pending(s, now) if j.kind != "leadwatch"}


def test_due_slots_by_time(tmpdb):
    s = _settings()
    assert _kinds(s, datetime(2026, 12, 16, 9, 0, tzinfo=ET)) == {"recap": ["2026-11"]}   # until it is sent
    with db.connect() as conn:
        db.record_run(conn, "recap", "2026-11", "ok")
    wed_10 = datetime(2026, 12, 16, 10, 0, tzinfo=ET)
    assert _kinds(s, wed_10) == {"check": ["2026-12-16T09:45"]}
    wed_17 = datetime(2026, 12, 16, 17, 0, tzinfo=ET)        # 09:45 is past its 4-hour window
    assert _kinds(s, wed_17) == {"check": ["2026-12-16T15:45"], "learn": ["2026-12-16"]}
    sat = datetime(2026, 12, 19, 9, 0, tzinfo=ET)            # weekend: no checks; the week's review is overdue
    assert _kinds(s, sat) == {"weekly": ["2026-W51"]}
    first = datetime(2027, 1, 1, 9, 0, tzinfo=ET)            # a Friday: recap for December
    assert _kinds(s, first)["recap"] == ["2026-12"]


def test_only_ok_and_market_closed_finish_a_slot(tmpdb):
    s = _settings()
    now = datetime(2026, 12, 16, 10, 0, tzinfo=ET)
    for status, retried in [("partial", True), ("error", True), ("market_closed", False)]:
        with db.connect() as conn:
            conn.execute("DELETE FROM runs")
            db.record_run(conn, "check", "2026-12-16T09:45", status)
        assert ("check" in _kinds(s, now)) is retried, status


def test_guarded_records_each_slot_and_never_raises(tmpdb):
    s = _settings()

    def boom():
        raise RuntimeError("no prices")

    assert scheduler.guarded(s, "check", ["a", "b"], boom) is scheduler.RunStatus.ERROR
    assert scheduler.guarded(s, "check", ["c"], lambda: {"status": "weird"}) is scheduler.RunStatus.PARTIAL
    assert scheduler.guarded(s, "check", ["d"], lambda: {"status": "market_closed"}) is scheduler.RunStatus.MARKET_CLOSED
    with db.connect() as conn:
        rows = {r["slot"]: r["status"] for r in conn.execute("SELECT slot, status FROM runs")}
    assert rows == {"a": "error", "b": "error", "c": "partial", "d": "market_closed"}


def test_tick_runs_due_jobs_once(tmpdb, monkeypatch):
    s = _settings()
    ran = []
    monkeypatch.setattr(scheduler, "JOBS", [scheduler.Job("check", scheduler._check_due,
                                                          lambda st, now: ran.append(now) or {"status": "ok"})])
    now = datetime(2026, 12, 16, 16, 0, tzinfo=ET)
    scheduler.tick(s, now)
    scheduler.tick(s, now)
    assert len(ran) == 1
    with db.connect() as conn:
        assert db.run_done(conn, "check", "2026-12-16T15:45")
