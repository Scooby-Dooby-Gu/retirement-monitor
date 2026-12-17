"""states.py: stored statuses change only along their allowed transitions."""
import pytest

from retire import db, states


def test_check_allows_and_refuses():
    assert states.check(states.PlanStatus, "pending", "approved") is states.PlanStatus.APPROVED
    assert states.check(states.PlanStatus, "rejected", "approved") is states.PlanStatus.APPROVED   # changed mind
    with pytest.raises(states.InvalidTransition):
        states.check(states.PlanStatus, "approved", "pending")
    with pytest.raises(states.InvalidTransition):
        states.check(states.EmailStatus, "sent", "pending")      # a sent email is never resent
    with pytest.raises(states.InvalidTransition):
        states.check(states.LeadPost, 1, 2)                       # emailed can't become held back
    with pytest.raises(states.InvalidTransition):
        states.check(states.PlanStatus, "pending", "done")        # not a status at all


def test_db_writes_go_through_the_checks():
    with db.connect() as conn:
        eid = db.queue_email(conn, "alert", "s", "<p>", "timeout")
        db.update_email(conn, eid, "sent")
        with pytest.raises(states.InvalidTransition):
            db.update_email(conn, eid, "gave_up")
        pid = db.save_plan(conn, "alert", 1, "AAA", "TRIM", 0.6, {"plan": {"steps": []}}, [])
        db.set_plan_status(conn, pid, "rejected")
        with pytest.raises(states.InvalidTransition):
            db.set_plan_status(conn, pid, "pending")
        with pytest.raises(ValueError):
            db.save_escalation(conn, "alert", 1, [], "maybe")
        with pytest.raises(ValueError):
            db.record_run(conn, "check", "x", "done")
