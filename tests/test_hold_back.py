"""Which alerts are held back as sector news: only rises under detector.big_move_pct (8% here)."""
import re

import pytest
from test_agent import _closes, _move, _settings

from retire import db, decide, detector, jobs, notify, portfolio, triage

SECTOR = {"llm": {"headline": "Software shares slide", "summary": "The whole group moved.", "catalyst_type": "macro_or_sector",
                  "company_specific": False, "confidence": "high", "event_tags": ["sector_or_macro"], "explains_move": True},
          "sources": [], "items": [], "error": None}


@pytest.fixture
def check(tmpdb, monkeypatch):
    """check(raw move, ...) runs one live check on a move the reader calls sector news; returns (emails, Neon reviews)."""
    s, closes = _settings(every_alert=True), _closes()
    snap = portfolio.snapshot(s, closes)
    emails, reviews = [], []
    monkeypatch.setattr(triage, "triage", lambda *a, **k: SECTOR)
    monkeypatch.setattr(decide, "enabled", lambda s: False)
    monkeypatch.setattr(notify, "deliver", lambda subject, html, **k: emails.append(html) or "sent")
    monkeypatch.setattr(jobs, "escalate_alert", lambda settings, alert_id, reasons, closes: reviews.append(reasons))

    def run(raw, force=(), big_move_pct=8.0):
        s.raw["detector"]["big_move_pct"] = big_move_pct
        monkeypatch.setattr(detector, "analyze", lambda *a, **k: _move(raw))
        summary = {"moves": [], "alerts": [], "errors": []}
        jobs._check_one(s, "AAA", closes, {h["ticker"]: h for h in snap["holdings"]}, snap, summary, list(force), False)
        return emails, reviews, summary
    return run


def _sent():
    with db.connect() as conn:
        return [r["sent"] for r in conn.execute("SELECT sent FROM alerts ORDER BY id")]


def test_a_fall_called_sector_news_is_emailed_and_reviewed(check):
    emails, reviews, summary = check(-7.5)
    assert len(emails) == len(reviews) == 1 and _sent() == [1]
    assert summary["news_reads"][0]["held_back"] is False
    text = re.sub(r"\s+", " ", notify._plain(emails[0]))
    assert "The news reader called this sector news, not news about Aaa Corp." in text
    assert "AAA moved -7.5%; its sector fund, IGV, moved -1.0%." in text and "every alert on a fall" in text


def test_a_rise_called_sector_news_is_held_back(check):
    emails, reviews, summary = check(7.5)
    assert not emails and not reviews and _sent() == [0] and summary["news_reads"][0]["held_back"] is True


@pytest.mark.parametrize("raw", [8.0, 10.3])
def test_a_big_rise_called_sector_news_is_emailed_and_reviewed(check, raw):
    emails, reviews, summary = check(raw)            # unusual against its sector too (z -5 in _move)
    assert len(emails) == len(reviews) == 1 and _sent() == [1] and summary["news_reads"][0]["held_back"] is False
    text = re.sub(r"\s+", " ", notify._plain(emails[0]))
    assert "called this sector news" in text and "You get every move of 8% or more" in text


def test_with_the_big_move_rule_off_any_rise_can_be_held_back(check):
    emails, _, _ = check(12.0, big_move_pct=0)
    check(14.0, big_move_pct=0)
    assert not emails and _sent() == [0]


def test_company_news_carries_no_sector_note(check, monkeypatch):
    company = SECTOR | {"llm": SECTOR["llm"] | {"catalyst_type": "earnings", "company_specific": True}}
    monkeypatch.setattr(triage, "triage", lambda *a, **k: company)
    emails, _, _ = check(-7.5)
    assert "called this sector news" not in emails[0]


# ---- several moves in one stock in a day: one alert on a fall and one on a rise

@pytest.mark.parametrize("moves, sent", [
    ([-7.5, -14.0], [1]),                    # a deeper fall later that day
    ([9.0, 14.0], [1]),                      # a bigger rise later that day
    ([9.0, -7.5], [1, 1]),                   # a rise that was emailed, then a fall
    ([6.0, -7.5], [0, 1]),                   # a rise that was held back, then a fall
    ([6.0, 7.5, 6.5], [0]),                  # a held-back rise isn't read again while it stays under 8%
    ([6.0, 8.5, 6.0, 12.0], [0, 1]),         # ... but is emailed, once, when it reaches 8%
    ([-7.5, 9.0, -14.0, 12.0], [1, 1]),      # swinging both ways
])
def test_one_alert_per_direction_per_day(check, moves, sent):
    for raw in moves:
        emails, reviews, _ = check(raw)
    assert _sent() == sent and len(emails) == len(reviews) == sum(sent)


def test_a_forced_check_alerts_again(check):
    check(-7.5)
    emails, _, _ = check(-7.5, force=["AAA"])
    assert len(emails) == 2 and _sent() == [1, 1]
