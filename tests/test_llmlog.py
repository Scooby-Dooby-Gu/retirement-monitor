"""The model-call log: every call recorded with tokens and cost, failures too, never a key."""
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest

from retire import decide, llm, llmlog

OPENROUTER_RESPONSE = {
    "id": "gen-123", "model": "openai/gpt-6.3-astra", "provider": "OpenAI",
    "choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": '{"decision": "HOLD", "p_sell": 0.3, "reasoning": "Fine."}',
        "reasoning": "Thinking about base rates.",
        "reasoning_details": [{"type": "reasoning.encrypted", "data": "xyz"}]}}],
    "usage": {"prompt_tokens": 548, "completion_tokens": 178, "cost": 0.011504,
              "prompt_tokens_details": {"cached_tokens": 48}, "completion_tokens_details": {"reasoning_tokens": 37}},
}


def rows():
    with llmlog.connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM llm_calls ORDER BY id")]


def jsonl():
    return [json.loads(line) for p in llmlog.LOG_DIR.glob("calls-*.jsonl") for line in p.read_text().splitlines()]


def test_openrouter_call_logged_with_provider_cost_and_reasoning(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-supersecretkeyvalue1234567890")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(200, json=OPENROUTER_RESPONSE,
                                                                      request=httpx.Request("POST", a[0])))
    cfg = {"provider": "openrouter_chat", "model": "openai/gpt-6.3-astra", "effort": "high"}
    llmlog.set_run("decide --models astra", db_name="eval_alt.db")
    with llmlog.context(alert_id=7, ticker="META", mode="backfill", purpose="decision"):
        row = decide.ask_one("astra", cfg, "the facts")
    assert row["decision"] == "HOLD"
    [r] = rows()
    assert r["provider"] == "openrouter_chat" and r["ref"] == "astra" and r["alert_id"] == 7 and r["ticker"] == "META"
    assert r["db"] == "eval_alt.db" and r["run_id"].startswith("decide-") and r["mode"] == "backfill"
    assert r["cost_usd"] == pytest.approx(0.011504) and r["cost_source"] == "provider"
    assert (r["input_tokens"], r["cached_tokens"], r["output_tokens"], r["reasoning_tokens"]) == (500, 48, 178, 37)
    assert r["reasoning_text"] == "Thinking about base rates." and r["generation_id"] == "gen-123"
    assert "the facts" in r["prompt_text"] and json.loads(r["settings"])["effort"] == "high"
    assert r["ok"] == 1 and r["latency_s"] is not None
    assert jsonl()[0]["uid"] == r["uid"]  # the same record in the JSONL file


def test_failed_call_is_logged_and_the_error_still_raised():
    with pytest.raises(ValueError):
        with llmlog.call("gemini", "gemini-4-neon", "decision", prompt="p"):
            raise ValueError("boom")
    [r] = rows()
    assert r["ok"] == 0 and "boom" in r["error"]


def test_http_error_body_kept(monkeypatch):
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(402, text='{"error": "no credits"}', request=req))
    monkeypatch.setenv("OPENROUTER_API_KEY", "x" * 20)
    row = decide.ask_one("astra", {"provider": "openrouter_chat", "model": "m"}, "facts")
    assert row["error"]
    [r] = rows()
    assert r["http_status"] == 402 and "no credits" in r["response_json"] and r["ok"] == 0


def test_keys_and_images_never_written(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-secret-value-0123456789")
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "key anthropic-secret-value-0123456789 and sk-ant-abcdefghijklmnopqrstuvwx"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A" * 5000}}]}],
        "headers": "Bearer abcdefghijklmnopqrstu"}
    with llmlog.call("anthropic", "claude-opus-5-5", "leadwatch", request=body, prompt=body["messages"][0]["content"]):
        pass
    raw = (llmlog.LOG_DIR / "llm_log.db").read_bytes().decode("latin-1") + json.dumps(jsonl())
    assert "anthropic-secret-value" not in raw and "sk-ant-abc" not in raw and "abcdefghijklmnopqrstu" not in raw
    assert "A" * 100 not in raw and "5000 base64 chars omitted" in raw


def test_anthropic_cost_and_thinking():
    resp = {"id": "msg_1", "model": "claude-opus-5-5", "stop_reason": "end_turn",
            "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "{}"}],
            "usage": {"input_tokens": 1000, "output_tokens": 500, "cache_read_input_tokens": 2000}}
    with llmlog.call("anthropic", "claude-opus-5-5", "decision") as c:
        c.anthropic(resp)
    [r] = rows()
    assert r["reasoning_text"] == "hmm" and r["cost_source"] == "computed"
    assert r["cost_usd"] == pytest.approx((1000 * 4 + 500 * 20 + 2000 * 0.2) / 1e6)


def test_unpriced_gemini_then_priced():
    data = {"modelVersion": "gemini-4-neon", "candidates": [{"content": {"parts": [
        {"text": "thought", "thought": True}, {"text": "{}"}]}}],
        "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10, "thoughtsTokenCount": 3000}}
    with llmlog.call("gemini", "gemini-4-neon", "decision") as c:
        c.gemini(data)
    llmlog.configure({"llm_pricing": {"gemini-4-neon": {"input": 1.0, "output": 10.0}}})
    try:
        with llmlog.call("gemini", "gemini-4-neon", "decision") as c:
            c.gemini(data)
    finally:
        llmlog.configure({})
    a, b = rows()
    assert a["cost_source"] == "unpriced" and a["cost_usd"] is None and a["reasoning_tokens"] == 3000
    assert b["cost_usd"] == pytest.approx((100 * 1 + 3010 * 10) / 1e6) and b["reasoning_text"] == "thought"


def test_labels_reach_worker_threads():
    with llmlog.context(alert_id=42, purpose="decision"):
        snaps = [llmlog.snapshot() for _ in range(3)]

    def one(i):
        with llmlog.call("local", "gemma", ref=f"w{i}"):
            pass

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda i, s: s.run(one, i), range(3), snaps))
    assert {r["alert_id"] for r in rows()} == {42} and len(rows()) == 3


def test_local_model_attempts_each_logged(monkeypatch):
    class Fake:
        n = 0

        def __init__(self, **kw):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kw):
            Fake.n += 1
            content = "not json" if Fake.n == 1 else '{"x": 1}'
            return {"model": kw["model"], "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    class Resp(dict):
        @property
        def choices(self):
            return [SimpleNamespace(message=SimpleNamespace(content=self["choices"][0]["message"]["content"]))]

    def make(**kw):
        f = Fake(**kw)
        orig = f.create
        f.chat.completions.create = lambda **k: Resp(orig(**k))
        return f

    from pydantic import BaseModel

    class X(BaseModel):
        x: int

    monkeypatch.setattr(llm, "OpenAI", make)
    out, _ = llm.structured({"base_url": "http://localhost:1", "model": "gemma"}, "sys", "user", X, purpose="triage",
                            ticker="ADBE")
    assert out.x == 1
    a, b = rows()
    assert a["ok"] == 0 and "invalid JSON" in a["error"] and b["ok"] == 1
    assert b["purpose"] == "triage" and b["ticker"] == "ADBE" and b["cost_source"] == "local" and b["cost_usd"] == 0


def test_summary_groups_and_backfill(tmp_path):
    import sqlite3

    src = tmp_path / "eval_alt.db"
    conn = sqlite3.connect(src)
    conn.executescript("CREATE TABLE alerts(id INTEGER PRIMARY KEY, ticker TEXT);"
                       "CREATE TABLE decisions(id INTEGER PRIMARY KEY, alert_id INT, model TEXT, model_id TEXT,"
                       " prompt TEXT, raw TEXT, error TEXT, mode TEXT, seconds REAL, created_at TEXT);"
                       "INSERT INTO alerts VALUES (1, 'META');")
    conn.execute("INSERT INTO decisions VALUES (1, 1, 'astra', 'openai/gpt-6.3-astra', 'p', ?, NULL, 'backfill', 3.0,"
                 " '2026-12-12T01:33:04+00:00')", (json.dumps(OPENROUTER_RESPONSE),))
    conn.commit()
    conn.close()
    cfgs = {"astra": {"provider": "openrouter_chat", "model": "openai/gpt-6.3-astra", "effort": "high"}}
    assert llmlog.backfill_decisions([src], cfgs) == 1
    assert llmlog.backfill_decisions([src], cfgs) == 0  # idempotent
    [s] = llmlog.summary("model")
    assert s["calls"] == 1 and s["cost_usd"] == pytest.approx(0.011504) and s["reasoning_tokens"] == 37
    assert llmlog.summary("purpose")[0]["k"] == "decision" and llmlog.recent(5)[0]["ticker"] == "META"


def test_tool_calls_and_gemini_thoughts_are_readable_in_the_log():
    from retire import llmlog
    gemini = {"modelVersion": "gemini-4-neon", "candidates": [{"finishReason": "STOP", "content": {"parts": [
        {"text": "Check the risk first.", "thought": True},
        {"functionCall": {"name": "portfolio_risk", "args": {}}, "thoughtSignature": "SIG"},
        {"functionCall": {"name": "sizing", "args": {"ticker": "ORCL"}}}]}}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 7}}
    with llmlog.call("gemini", "gemini-4-neon", "agent", ref="agent:9-1:turn1") as lc:
        lc.gemini(gemini)
    chat = {"model": "x", "choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
        {"function": {"name": "news", "arguments": '{"ticker": "ORCL", "days": 7}'}}]}}], "usage": {}}
    with llmlog.call("openrouter_chat", "x", "agent", ref="agent:9-1:turn2") as lc:
        lc.openai_chat(chat)
    rows = {r["ref"]: r for r in (llmlog.get(i["id"]) for i in llmlog.recent(2))}
    g, o = rows["agent:9-1:turn1"], rows["agent:9-1:turn2"]
    assert g["reasoning_text"] == "Check the risk first."
    assert g["response_text"].splitlines() == ['{"tool_use": "portfolio_risk", "input": {}}',
                                               '{"tool_use": "sizing", "input": {"ticker": "ORCL"}}']
    assert o["response_text"] == '{"tool_use": "news", "input": {"ticker": "ORCL", "days": 7}}'
