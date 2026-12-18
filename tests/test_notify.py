"""Email delivery: retries, the outbox, and keeping one failure from stopping the check."""
import smtplib
from datetime import datetime, timedelta, timezone

import pytest

from retire import db, notify


@pytest.fixture
def smtp(monkeypatch, tmp_path):
    """Fake SMTP settings, a temp database, no sleeping. `fails` is a list of exceptions to raise, in order."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    settings = {"SMTP_HOST": "smtp.example.com", "SMTP_USER": "u", "SMTP_PASSWORD": "p",
                "EMAIL_TO": "a@example.com", "SMTP_PORT": "587"}
    monkeypatch.setattr(notify, "env", lambda k, default="": settings.get(k, default))
    monkeypatch.setattr(notify, "RETRY_WAITS", (0, 0))

    state = {"fails": [], "sent": []}

    def fake_send(msg):
        if state["fails"]:
            raise state["fails"].pop(0)
        state["sent"].append(msg["Subject"])

    monkeypatch.setattr(notify, "_smtp_send", fake_send)
    return state


def _timeout():
    return smtplib.SMTPServerDisconnected("Connection unexpectedly closed: The read operation timed out")


def test_transient_failure_is_retried(smtp):
    smtp["fails"] = [_timeout(), TimeoutError("timed out")]
    assert notify.send("Hi", "<p>x</p>", "test").startswith("emailed")
    assert smtp["sent"] == ["Hi"]


def test_wrong_password_is_not_retried(smtp):
    smtp["fails"] = [smtplib.SMTPAuthenticationError(535, b"bad credentials"), None]
    with pytest.raises(smtplib.SMTPAuthenticationError):
        notify.send("Hi", "<p>x</p>", "test")
    assert smtp["fails"] == [None]  # only one attempt was made


def test_deliver_queues_and_flush_resends_with_delayed_prefix(smtp):
    smtp["fails"] = [_timeout()] * 3
    where = notify.deliver("CRM -4.9% today", "<p>x</p>", "alert-CRM")
    assert where.startswith("queued")
    with db.connect() as conn:
        assert len(db.pending_emails(conn)) == 1

    assert notify.flush_outbox()["sent"] == ["CRM -4.9% today"]
    assert smtp["sent"][0].startswith("(Delayed from ") and smtp["sent"][0].endswith("CRM -4.9% today")
    with db.connect() as conn:
        assert db.pending_emails(conn) == []
    assert notify.flush_outbox()["sent"] == []  # nothing sent twice


def test_flush_stops_at_first_failure_and_keeps_email(smtp):
    with db.connect() as conn:
        db.queue_email(conn, "alert-A", "A", "<p>a</p>", "x")
        db.queue_email(conn, "alert-B", "B", "<p>b</p>", "x")
    smtp["fails"] = [_timeout()]
    result = notify.flush_outbox()
    assert result == {"sent": [], "gave_up": [], "pending": 2}
    assert notify.flush_outbox()["sent"] == ["A", "B"]


def test_flush_gives_up_on_old_emails(smtp):
    with db.connect() as conn:
        db.queue_email(conn, "alert-A", "A", "<p>a</p>", "x")
        old = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat(timespec="seconds")
        conn.execute("UPDATE outbox SET created_at = ?", (old,))
    assert notify.flush_outbox() == {"sent": [], "gave_up": ["A"], "pending": 0}
    assert smtp["sent"] == []


def test_dry_run_still_writes_file_and_never_queues(smtp, monkeypatch, tmp_path):
    monkeypatch.setattr(notify, "OUT_DIR", tmp_path)
    assert notify.deliver("Hi", "<p>x</p>", "test", dry_run=True).startswith("written to")
    with db.connect() as conn:
        assert db.pending_emails(conn) == []


def test_one_failing_ticker_does_not_stop_the_check(monkeypatch):
    import types

    import pandas as pd

    from retire import jobs, market, portfolio

    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    monkeypatch.setattr(market, "fetch_closes", lambda *a, **k: pd.DataFrame({"X": [1.0]}, index=[today]))
    monkeypatch.setattr(portfolio, "snapshot", lambda *a: {"as_of": "today", "holdings": []})
    seen = []

    def fake_one(settings, ticker, *args):
        seen.append(ticker)
        if ticker == "AAA":
            raise RuntimeError("boom")

    monkeypatch.setattr(jobs, "_check_one", fake_one)
    from zoneinfo import ZoneInfo
    settings = types.SimpleNamespace(all_symbols=[], tickers=["AAA", "BBB"], tz=ZoneInfo("America/New_York"))
    summary = jobs.run_check(settings)
    assert seen == ["AAA", "BBB"]
    assert summary["status"] == "partial" and summary["errors"] == ["AAA: RuntimeError: boom"]


def test_check_warns_once_when_a_symbol_has_only_old_saved_prices(monkeypatch):
    import types
    from zoneinfo import ZoneInfo

    import pandas as pd

    from retire import jobs, market, portfolio

    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    closes = pd.DataFrame({"X": [1.0]}, index=[today])
    closes.attrs["from_cache"] = ["IGV"]
    monkeypatch.setattr(market, "fetch_closes", lambda *a, **k: closes)
    monkeypatch.setattr(portfolio, "snapshot", lambda *a: {"as_of": "today", "holdings": []})
    sent = []
    monkeypatch.setattr(jobs, "send_failure", lambda s, kind, msg: sent.append((kind, msg)))
    settings = types.SimpleNamespace(all_symbols=[], tickers=[], tz=ZoneInfo("America/New_York"))
    summary = jobs.run_check(settings)
    assert summary["stale_prices"] == ["IGV"] and summary["status"] == "ok"
    assert sent and sent[0][0] == "prices" and "IGV" in sent[0][1]
    sent.clear()
    jobs.run_check(settings, dry_run=True)       # a dry run sends nothing
    assert sent == []
