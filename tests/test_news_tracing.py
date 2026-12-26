"""News reads as Phoenix traces (tracing.export_news). Spans are kept in memory; nothing is sent to a real Phoenix."""
import dataclasses
import json
import socket
from types import SimpleNamespace as NS

import pytest
from test_newsagent import CLOSES, GOOD, HOSTED, HTTP, ITEMS, MOVE, OPEN, PAGES

from retire import articles, detector, escalate, jobs, llm, news, portfolio, providers, tracing, triage

CFG = {"news_lookback_days": 3, "max_headlines": 12, "hosted": HOSTED, "agent": {"enabled": True}}
BAD = GOOD | {"summary": "Down 9%."}


@pytest.fixture
def sent(monkeypatch):
    """The span batches that would have gone to Phoenix."""
    out = []
    monkeypatch.setattr(news, "gather", lambda *a, **k: list(ITEMS))
    monkeypatch.setattr(providers, "has_key", lambda p: True)
    monkeypatch.setattr(articles, "read", lambda url, **k: PAGES[url])
    monkeypatch.setattr(tracing, "_up", lambda *a, **k: True)
    monkeypatch.setattr(tracing, "_send", lambda c, spans: out.append(spans) or True)
    return out


def _read(monkeypatch, *turns):
    monkeypatch.setattr(providers, "httpx", HTTP(*turns))
    return triage.triage(MOVE, "SanDisk", {"model": "gemma", "base_url": "x"}, CFG, closes=CLOSES)


def _kind(s):
    return s.attributes["openinference.span.kind"]


def test_a_news_read_becomes_one_trace(sent, monkeypatch):
    r = _read(monkeypatch, OPEN + [("price_on_day", {"day": "2026-12-17"})], [("submit_news", BAD)], [("submit_news", GOOD)])
    assert tracing.export_news(None, move=MOVE, name="SanDisk", result=r, alert_id=7, held_back=True)
    (spans,) = sent
    root = next(s for s in spans if s.parent is None)
    assert root.name == "News read (qwen4-35b-a3b): SNDK -8.9% [held back]" and _kind(root) == "AGENT"
    assert "Chip stocks mixed" in root.attributes["input.value"] and "Micron warned" in root.attributes["output.value"]
    meta = json.loads(root.attributes["metadata"])
    assert meta["alert_id"] == 7 and meta["run_ref"] == r["run_ref"] and meta["sent_back"] == 1
    assert meta["cost_usd"] == pytest.approx(0.0006) and root.status.is_ok
    kids = [s for s in spans if s.parent]
    assert len({s.context.trace_id for s in spans}) == 1 and all(s.parent.span_id == root.context.span_id for s in kids)
    assert sorted(_kind(s) for s in kids) == ["GUARDRAIL", "LLM", "LLM", "LLM", "TOOL", "TOOL", "TOOL"]
    back = next(s for s in kids if _kind(s) == "GUARDRAIL")
    assert back.name == "answer sent back" and "must not contain prices" in back.attributes["output.value"]
    article = next(s for s in kids if s.name == "read_article")
    assert "Wells Fargo cut" in article.attributes["output.value"] and article.attributes["input.value"] == '{"item": 0}'
    last = next(s for s in kids if s.name == "turn 3")
    assert last.attributes["llm.token_count.total"] == 20 and last.attributes["llm.cost.total"] == 0.0002
    assert last.attributes["llm.input_messages.0.message.role"] == "system"
    assert last.attributes["llm.output_messages.0.message.tool_calls.0.tool_call.function.name"] == "submit_news"


def test_a_failed_agent_shows_the_error_and_the_fallback(sent, monkeypatch):
    simple = {k: v for k, v in GOOD.items() if k != "causes"} | {"source_ids": [1]}
    text = {"model": "q", "choices": [{"message": {"content": json.dumps(simple)}}], "usage": {"cost": 0.0001}}
    http = HTTP(TimeoutError("slow"))
    post = http.post
    http.post = lambda url, **kw: post(url, **kw) if http.turns else NS(status_code=200, text="", json=lambda: text,
                                                                        raise_for_status=lambda: None)
    monkeypatch.setattr(providers, "httpx", http)
    r = triage.triage(MOVE, "SanDisk", {"model": "gemma", "base_url": "x"}, CFG)
    assert r["llm"]["basis"] == "headlines" and "slow" in r["agent_error"]
    assert tracing.export_news(None, move=MOVE, name="SanDisk", result=r, label="test")
    spans = sent[0]
    root = next(s for s in spans if s.parent is None)
    assert root.name.endswith("[test, agent failed, headlines only]") and not root.status.is_ok
    chain = next(s for s in spans if _kind(s) == "CHAIN")
    assert chain.name == "fallback: headlines only" and "slow" in chain.attributes["input.value"]
    turn, plain = (next(s for s in spans if s.name == n) for n in ("turn 1", "qwen4-35b-a3b"))
    assert not turn.status.is_ok and plain.parent.span_id == chain.context.span_id


def test_steps_survive_a_failure_after_lookups(sent, monkeypatch):
    monkeypatch.setattr(llm, "hosted", lambda *a, **k: (_ for _ in ()).throw(llm.LLMError("no")))
    monkeypatch.setattr(llm, "structured", lambda *a, **k: (_ for _ in ()).throw(llm.LLMError("no local model")))
    r = _read(monkeypatch, OPEN, TimeoutError("slow"))
    assert r["llm"] is None and [s["name"] for s in r["steps"]] == ["read_article", "read_article"]
    assert tracing.export_news(None, move=MOVE, name="SanDisk", result=r)
    assert "[agent failed, no reading]" in sent[0][-1].name


def test_two_reads_in_the_same_second_have_their_own_ids(sent, monkeypatch):
    a, b = (_read(monkeypatch, OPEN, [("submit_news", GOOD)]) for _ in range(2))
    assert a["run_ref"] != b["run_ref"] and len(tracing._news_calls(a["run_ref"])[0]) == 2


def test_phoenix_unreachable_or_broken_costs_nothing(monkeypatch, sent):
    r = _read(monkeypatch, OPEN, [("submit_news", GOOD)])
    monkeypatch.setattr(tracing, "_send", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    assert tracing.export_news(None, move=MOVE, name="SanDisk", result=r) is False
    monkeypatch.undo()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    settings = NS(raw={"tracing": {"endpoint": f"http://127.0.0.1:{port}"}})
    assert tracing.export_news(settings, move=MOVE, name="SanDisk", result=r) is False


@pytest.mark.parametrize("held_back", [False, True])
def test_a_check_traces_after_the_emails_with_the_alert_id(tmpdb, sent, monkeypatch, held_back):
    order, reads = [], []
    s = NS(raw={}, tickers=["SNDK"], all_symbols=["SNDK", "SMH"], detector={"z_threshold": 1, "min_abs_move_pct": 1,
           "beta_lookback_days": 1, "vol_lookback_days": 1}, llm={}, triage={
           "suppress_macro_with_confidence": ["high"] if held_back else []}, name=lambda t: "SanDisk", benchmark=lambda t: "SMH")
    s.tz = __import__("zoneinfo").ZoneInfo("America/New_York")
    monkeypatch.setattr(jobs.market, "fetch_closes", lambda *a, **k: CLOSES.copy())
    monkeypatch.setattr(portfolio, "snapshot", lambda *a: {"holdings": [{"ticker": "SNDK", "weight": 1, "value": 1, "day_change": 0}],
                                                           "as_of": "2026-12-18", "total_value": 1, "day_change": 0})
    move = dataclasses.replace(MOVE, raw_pct=6.5) if held_back else MOVE      # only rises under 8% are held back
    monkeypatch.setattr(detector, "analyze", lambda *a, **k: move)
    monkeypatch.setattr(triage, "triage", lambda *a, **k: {"llm": GOOD, "items": [], "run_ref": "news:x", "error": None})
    monkeypatch.setattr(escalate, "alert_reasons", lambda *a: [])
    monkeypatch.setattr(jobs.notify, "render", lambda *a, **k: "")
    monkeypatch.setattr(jobs.notify, "deliver", lambda *a, **k: order.append("email") or "sent")
    monkeypatch.setattr(jobs, "escalate_alert", lambda *a, **k: order.append("neon"))
    monkeypatch.setattr(tracing, "export_news", lambda settings, **k: order.append("trace") or reads.append(k))
    out = jobs.run_check(s, force=["SNDK"])
    assert out["status"] == "ok" and "news_reads" not in out
    assert order == (["trace"] if held_back else ["email", "neon", "trace"])
    assert reads[0]["held_back"] is held_back
    with jobs.db.connect() as conn:
        row = conn.execute("SELECT id, triage FROM alerts").fetchone()
    assert reads[0]["alert_id"] == row["id"] and json.loads(row["triage"])["run_ref"] == "news:x"
