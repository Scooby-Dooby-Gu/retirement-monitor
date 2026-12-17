"""providers.py: one place for keys, endpoints and the logged call for each provider."""
from types import SimpleNamespace as NS

import pytest

from retire import llmlog, providers


class FakeHTTP:
    def __init__(self, status, data):
        self.status, self.data, self.sent = status, data, []

    def post(self, url, **kw):
        self.sent.append((url, kw))
        return NS(status_code=self.status, text="", json=lambda: self.data, raise_for_status=lambda: None)


def test_missing_key_names_the_env_var(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(providers, "env", lambda k: None)
    assert not providers.has_key("gemini")
    with pytest.raises(providers.MissingKey, match="GEMINI_API_KEY"):
        providers.require_key("gemini")


def test_openrouter_decision_logs_the_provider_cost():
    http = FakeHTTP(200, {"model": "typesafe/jev-1.14", "answers": {"action": {"choice": "SELL"}},
                          "usage": {"prompt_tokens": 10, "completion_tokens": 1, "cost": 0.003}})
    data, cost = providers.openrouter_decision("typesafe/jev-1.14", "state", {"action": {}}, purpose="decision",
                                               http=http)
    assert cost == 0.003 and data["answers"]["action"]["choice"] == "SELL"
    assert http.sent[0][0] == providers.OPENROUTER_DECISIONS_URL
    [row] = llmlog.recent(5)
    assert row["provider"] == "openrouter_decisions" and row["cost_usd"] == 0.003 and row["ok"] == 1


def test_anthropic_refusal_raises_and_is_logged_as_failed():
    resp = NS(model="claude-opus-5-5", stop_reason="refusal", content=[], usage={"input_tokens": 5, "output_tokens": 0})
    client = NS(messages=NS(create=lambda **kw: resp))
    with pytest.raises(RuntimeError, match="declined"):
        providers.anthropic_message(model="claude-opus-5-5", system="s", content="u", purpose="decision", client=client)
    [row] = llmlog.recent(5)
    assert row["ok"] == 0 and "declined" in row["error"]


def test_gemini_retries_server_errors(monkeypatch):
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    calls = []

    class Flaky:
        def post(self, url, **kw):
            calls.append(url)
            ok = len(calls) > 1
            return NS(status_code=200 if ok else 503, text="busy",
                      json=lambda: {"modelVersion": "gemini-4-neon", "candidates": [], "usageMetadata": {}},
                      raise_for_status=lambda: None)

    data, _ = providers.gemini_generate("google/gemini-4-neon", {}, purpose="agent", timeout=1, http=Flaky(), attempts=3)
    assert len(calls) == 2 and calls[0].endswith("/models/gemini-4-neon:generateContent")
    assert [r["ok"] for r in llmlog.recent(5)] == [0, 1]
