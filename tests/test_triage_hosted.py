"""The hosted news reader (triage.hosted in config.yaml) and its fallback to the local model."""
import json
from types import SimpleNamespace as NS

import pytest

from retire import llm, llmlog, news, providers, triage

HOSTED = {"model": "qwen/qwen4-35b-a3b", "effort": "low", "max_tokens": 8000, "timeout_seconds": 60}
CFG = {"news_lookback_days": 3, "max_headlines": 12, "hosted": HOSTED}
MOVE = NS(ticker="ADBE", raw_pct=-6.0, benchmark="IGV", benchmark_pct=0.5, abnormal_pct=-6.4, z=3.0)
GOOD = {"catalyst_type": "earnings", "company_specific": True, "confidence": "high", "headline": "Adobe results disappoint",
        "summary": "Adobe reported results that disappointed investors.", "source_ids": [0],
        "event_tags": ["earnings_miss"], "explains_move": True}


class HTTP:
    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def post(self, url, json=None, **kw):
        self.sent.append(json)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        data = {"model": HOSTED["model"], "choices": [{"finish_reason": "stop", "message": {"content": a}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 200, "cost": 0.0002}}
        return NS(status_code=200, text="", json=lambda: data, raise_for_status=lambda: None)


@pytest.fixture
def one_item(monkeypatch):
    item = news.Item(kind="headline", title="Adobe results disappoint", source="Yahoo",
                     published="2026-12-24T15:00:00+00:00", url="https://example.com")
    monkeypatch.setattr(news, "gather", lambda *a, **k: [item])
    monkeypatch.setattr(providers, "has_key", lambda p: True)


def _local(monkeypatch):
    calls = []

    def structured(cfg, system, user, schema, **kw):
        calls.append(cfg)
        return triage.Triage(**GOOD), {"model": cfg["model"]}

    monkeypatch.setattr(llm, "structured", structured)
    return calls


def test_hosted_model_reads_the_news(one_item, monkeypatch):
    local, http = _local(monkeypatch), HTTP(json.dumps(GOOD))
    monkeypatch.setattr(providers, "httpx", http)
    r = triage.triage(MOVE, "Adobe", {"model": "gemma"}, CFG)
    assert r["llm"]["meta"]["model"] == HOSTED["model"] and not local and r["error"] is None
    [body] = http.sent
    assert body["reasoning"] == {"effort": "low"} and body["provider"] == {"data_collection": "deny"}
    assert "an investor" in body["messages"][0]["content"] and "couple" not in json.dumps(body)
    [row] = llmlog.recent(5)
    assert row["purpose"] == "triage" and row["ticker"] == "ADBE" and row["cost_usd"] == 0.0002


def test_a_bad_answer_goes_back_once(one_item, monkeypatch):
    local = _local(monkeypatch)
    http = HTTP(json.dumps(GOOD | {"source_ids": [7]}), json.dumps(GOOD))
    monkeypatch.setattr(providers, "httpx", http)
    r = triage.triage(MOVE, "Adobe", {"model": "gemma"}, CFG)
    assert r["llm"]["meta"]["attempt"] == 2 and not local
    assert "do not exist" in http.sent[1]["messages"][-1]["content"]


@pytest.mark.parametrize("answers", [[TimeoutError("slow")], ["", ""], ["not json", "still not json"]])
def test_the_local_model_takes_over(one_item, monkeypatch, answers):
    local = _local(monkeypatch)
    monkeypatch.setattr(providers, "httpx", HTTP(*answers))
    r = triage.triage(MOVE, "Adobe", {"model": "gemma"}, CFG)
    assert len(local) == 1 and r["llm"]["meta"]["model"] == "gemma" and r["error"] is None


def test_no_key_or_no_hosted_block_uses_the_local_model(one_item, monkeypatch):
    local, http = _local(monkeypatch), HTTP()
    monkeypatch.setattr(providers, "httpx", http)
    monkeypatch.setattr(providers, "has_key", lambda p: False)
    triage.triage(MOVE, "Adobe", {"model": "gemma"}, CFG)
    triage.triage(MOVE, "Adobe", {"model": "gemma"}, CFG | {"hosted": None})
    assert len(local) == 2 and not http.sent
