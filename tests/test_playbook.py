"""The research brief, the paper library and how they reach the prompts."""
import re

import pytest

from retire import agent, decide, papers, playbook


def test_every_brief_line_has_a_source_and_every_paper_id_exists():
    ids = set(papers.index())
    for text in (playbook.for_agent(), playbook.for_decisions()):
        for bullet in re.split(r"\n- ", text)[1:]:
            assert "[" in bullet, f"no source: {bullet[:80]}"
        cited = {c.strip() for group in re.findall(r"\[([^\]]+)\]", text) for c in re.split(r"[,;]", group)}
        cited = {c.split(":")[0].split(" on ")[0].strip() for c in cited}
        unknown = cited - ids - {"backtest", "code", "brackets"}
        assert not unknown, f"cited ids missing from papers.yaml: {unknown}"


def test_index_entries_are_complete():
    for pid, p in papers.index().items():
        assert {"cite", "url", "finding"} <= set(p), pid


def test_read_paper_outline_section_and_paging(tmp_path, monkeypatch):
    monkeypatch.setattr(papers, "PAPER_DIR", tmp_path)
    monkeypatch.setattr(papers, "MAX_CHARS", 100)
    body = "x " * 300
    (tmp_path / "daniel_moskowitz_2016.txt").write_text(
        f"Momentum Crashes\n{body}\n1 Introduction\n{body}\n2 Data\n{body}\nReferences\n{body}")
    out = papers.read_paper("daniel_moskowitz_2016")
    assert out["full_text"] and "Introduction" in [s["title"].split(" ", 1)[1] for s in out["sections"][1:2]]
    part = papers.read_paper("daniel_moskowitz_2016", "introduction")
    assert len(part["text"]) == 100 and part["next_offset"] == 100
    more = papers.read_paper("daniel_moskowitz_2016", "introduction", part["next_offset"])
    assert more["offset"] == 100 and more["text"] != part["text"]
    with pytest.raises(ValueError):
        papers.read_paper("daniel_moskowitz_2016", "no such section")


def test_read_paper_without_text_and_unknown_id(tmp_path, monkeypatch):
    monkeypatch.setattr(papers, "PAPER_DIR", tmp_path)
    out = papers.read_paper("jegadeesh_titman_1993")
    assert out["full_text"] is False and out["finding"]
    assert any(p["id"] == "chan_2003" for p in papers.read_paper("list")["papers"])
    with pytest.raises(ValueError):
        papers.read_paper("not_a_paper")


def test_agent_gets_the_full_brief_and_the_tool():
    assert playbook.SIZING in agent.SYSTEM and playbook.TRENDS in agent.SYSTEM
    assert "read_paper" in [t["name"] for t in agent.TOOLS]


def _ctx():
    return {"stats": {}, "market": {}}


def test_decision_prompts_get_the_trend_brief_and_a_new_version(monkeypatch):
    monkeypatch.setattr(decide, "_build_request", lambda c, v: {
        "version": v, "system": "SYS", "user": "U", "jev_state": "SYS\n\nU" if v == "v1" else {"price_now": 1}})
    plain = decide.build_request(_ctx(), "v1")
    assert plain["system"] == "SYS" and plain["version"] == "v1"
    r1 = decide.build_request(_ctx(), "v1", brief=True)
    assert r1["version"] == f"v1+{playbook.BRIEF_VERSION}" and r1["base_version"] == "v1"
    assert playbook.TRENDS in r1["system"] and playbook.SIZING not in r1["system"]
    assert playbook.TRENDS in r1["jev_state"]
    r2 = decide.build_request(_ctx(), "v2", brief=True)
    assert r2["jev_state"]["research_brief"] == playbook.for_decisions()


def test_agent_brief_parts():
    from retire import agent
    full, sizing, none = (agent.system_prompt({"brief": b}) for b in ("full", "sizing", "none"))
    assert playbook.TRENDS in full and playbook.SIZING in full
    assert playbook.TRENDS not in sizing and playbook.SIZING in sizing
    assert none == agent.SYSTEM_BASE and agent.system_prompt({}) == full
