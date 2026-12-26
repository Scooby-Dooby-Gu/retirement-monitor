"""The running view of a stock (running_view.py): fixed rules over the dated events in its alerts."""
import json
import sqlite3

import pytest

from retire import running_view as rv


def ev(points_to="industry_worse", day="2026-12-18", event="Micron warned about weak NAND demand", basis="full", **kw):
    return {"event": event, "event_date": day, "points_to": points_to, "basis": basis, "kind": "headline"} | kw


def test_no_news_leaves_it_unclear():
    v = rv.view([], "2026-12-18")
    assert v["shares"]["unclear"] == 0.4 and sum(v["shares"].values()) == pytest.approx(1) and rv.text(v) is None


def test_an_article_moves_it_and_the_effect_fades():
    now, later = rv.view([ev()], "2026-12-18"), rv.view([ev()], "2027-01-15")     # 20 weekdays on
    assert now["shares"]["industry_worse"] == 0.25 and later["clues"][0]["points"] == pytest.approx(1.0)
    assert rv.view([ev()], "2027-06-01")["clues"] == [] and rv.view([ev(day="2026-12-21")], "2026-12-18")["clues"] == []


def test_stronger_sources_count_more():
    p = [rv.clues([ev(basis=b, kind=k)], "2026-12-18")[0]["points"]
         for b, k in (("full", "filing"), ("full", "headline"), ("partial", "headline"), ("headline only", "filing"))]
    assert p == [3.0, 2.0, 1.0, 0.5]


def test_one_event_counts_once_and_a_pile_of_stories_counts_less():
    again = ev(event="Micron warned that NAND demand is weak", day="2026-12-17")
    assert len(rv.clues([ev(), again], "2026-12-18")) == 1
    other = ev(event="Dell reported falling consumer sales")
    assert sorted(c["points"] for c in rv.clues([ev(), other], "2026-12-18")) == [1.0, 2.0]


def test_opposing_news_keeps_both_readings_open():
    v = rv.view([ev("company_better", event="SanDisk raised its guidance"), ev()], "2026-12-18")
    assert v["shares"]["company_better"] == v["shares"]["industry_worse"] and "more than one" in rv.text(v)
    assert "unclear" in rv.text(v)


def test_reads_only_earlier_alerts_of_the_stock():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE alerts (id INTEGER, ticker TEXT, date TEXT, triage TEXT)")
    tri = lambda *c: json.dumps({"llm": {"causes": list(c)}})     # noqa: E731
    con.executemany("INSERT INTO alerts VALUES (?,?,?,?)", [
        (1, "SNDK", "2026-12-10", tri(ev(day="2026-12-10"))), (2, "SNDK", "2026-12-11", None), (3, "MU", "2026-12-11", tri(ev())),
        (4, "SNDK", "2026-12-18", tri(ev())), (5, "SNDK", "2026-12-22", tri(ev())),
        (6, "SNDK", "2026-12-12", json.dumps({"llm": {"summary": "an old alert"}}))])
    assert [c["event_date"] for c in rv.saved_causes(con, "SNDK", "2026-12-18", before_id=4)] == ["2026-12-10"]
