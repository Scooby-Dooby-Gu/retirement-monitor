"""Agent runs as traces in Arize Phoenix (optional; a local viewer at http://localhost:6006).

The model-call log (data/llm_log) and the plans table stay the record. This module only reads them and
sends one trace per agent run: a root AGENT span (the brief in, the decision and plan out), an LLM span per
turn (what was new in its prompt, the thinking, the tools it asked for, tokens and cost), and a TOOL span per
lookup with its arguments and output. Each tool output is taken from the conversation the model was sent on
its last turn, so past runs can be sent too (`retire traces --backfill`).

Phoenix being off never slows or fails a run: export() checks the port first and swallows every error.
Config `tracing`: enabled (default true), endpoint (default http://localhost:6006), project (default retire).
"""
from __future__ import annotations

import contextlib
import json
import logging
import socket
from datetime import datetime, timedelta
from urllib.parse import urlparse

from . import db, llmlog
from .config import Settings

log = logging.getLogger(__name__)

DEFAULTS = {"enabled": True, "endpoint": "http://localhost:6006", "project": "retire"}


def cfg(settings: Settings | None) -> dict:
    return DEFAULTS | (((settings.raw if settings else {}) or {}).get("tracing") or {})


def _up(endpoint: str, timeout: float = 0.3) -> bool:
    u = urlparse(endpoint)
    try:
        with socket.create_connection((u.hostname or "localhost", u.port or 80), timeout=timeout):
            return True
    except OSError:
        return False


# --------------------------------------------------------------------------------------------
# Reading a run back from the logs
# --------------------------------------------------------------------------------------------

def _turns(plan: dict, plan_row) -> list[dict]:
    """The run's logged model turns, oldest first. New plans carry run_ref; older ones are matched on the alert
    and the time (the last run for that alert that ended before the plan was saved)."""
    with contextlib.closing(llmlog.connect()) as conn:
        if plan.get("run_ref"):
            rows = conn.execute("SELECT * FROM llm_calls WHERE purpose = 'agent' AND ref LIKE ? ORDER BY id",
                                (plan["run_ref"] + ":turn%",)).fetchall()
        else:
            key = f"agent:{plan_row['alert_id']}-%" if plan_row["alert_id"] is not None else "agent:weekly-%"
            rows = conn.execute("SELECT * FROM llm_calls WHERE purpose = 'agent' AND ref LIKE ? AND created_at <= ?"
                                " AND (db IS NULL OR db LIKE '%' || ?) ORDER BY id",
                                (key, plan_row["created_at"], db.DB_PATH.name)).fetchall()
            runs: dict[str, list] = {}
            for r in rows:
                runs.setdefault(r["ref"].rsplit(":turn", 1)[0], []).append(r)
            rows = list(runs.values())[-1] if runs else []
    out = [dict(r) for r in rows]
    return [r for r in out if r.get("ok", 1)] or out


def _tool_outputs(last_turn: dict | None) -> list[tuple[str, str]]:
    """Every (tool name, result), in order, from the conversation sent on the last turn, any provider's format.
    submit_answer's feedback is left out: it isn't a lookup."""
    if not last_turn or not last_turn.get("request_json"):
        return []
    try:
        req = json.loads(last_turn["request_json"])
    except ValueError:
        return []
    names, out = {}, []
    for m in req.get("messages") or []:                        # Anthropic and OpenAI-style
        for tc in m.get("tool_calls") or []:
            names[tc.get("id")] = (tc.get("function") or {}).get("name")
        if m.get("role") == "tool":
            c = m.get("content")
            out.append((names.get(m.get("tool_call_id")), c if isinstance(c, str) else json.dumps(c)))
        elif isinstance(m.get("content"), list):
            for b in m["content"]:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_use":
                    names[b.get("id")] = b.get("name")
                elif b.get("type") == "tool_result":
                    c = b.get("content")
                    out.append((names.get(b.get("tool_use_id")),
                                c if isinstance(c, str) else "".join(x.get("text", "") for x in c or [])))
    for m in req.get("contents") or []:                        # Gemini
        for p in m.get("parts") or []:
            fr = p.get("functionResponse")
            if fr:
                r = fr.get("response") or {}
                out.append((fr.get("name"), r.get("result") or r.get("error") or json.dumps(r)))
    return [(n, o) for n, o in out if n != "submit_answer"]


def _take(pending: list[tuple[str, str]], name: str) -> str:
    """The first logged output from tool `name` not used yet (outputs come in call order)."""
    for i, (n, o) in enumerate(pending):
        if n == name or n is None:
            pending.pop(i)
            return o
    return "(output not in the log)"


def _time(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _ns(t: datetime) -> int:
    return int(t.timestamp() * 1e9)


# --------------------------------------------------------------------------------------------
# Sending
# --------------------------------------------------------------------------------------------

def _tracer(c: dict):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": "retire",
                                                        "openinference.project.name": c["project"]}))
    provider.add_span_processor(SimpleSpanProcessor(
        OTLPSpanExporter(endpoint=c["endpoint"].rstrip("/") + "/v1/traces", timeout=5)))
    return provider, provider.get_tracer("retire.agent")


def _plan_row(plan_id: int):
    with db.connect() as conn:
        return db.get_plan(conn, plan_id)


def export(settings: Settings | None, plan_id: int, *, force: bool = False) -> bool:
    """Send one agent run (by plan id) to Phoenix. Never raises; False when skipped or it failed."""
    c = cfg(settings)
    if not (c["enabled"] or force) or not _up(c["endpoint"]):
        return False
    try:
        return _export(c, _plan_row(plan_id))
    except Exception:  # noqa: BLE001  (tracing must never cost a run)
        log.exception("could not send plan %s to Phoenix", plan_id)
        return False


def _export(c: dict, row) -> bool:
    from openinference.semconv.trace import OpenInferenceSpanKindValues as Kind
    from openinference.semconv.trace import SpanAttributes as A
    from opentelemetry import trace

    if row is None:
        return False
    plan = json.loads(row["plan"])
    tools = json.loads(row["tool_log"] or "[]")
    turns = _turns(plan, row)
    if not turns:
        log.info("plan %s: no logged turns to trace", row["id"])
        return False
    outputs = _tool_outputs(turns[-1])
    provider, tracer = _tracer(c)

    start = _time(turns[0]["created_at"])
    end = max(_time(t["created_at"]) + timedelta(seconds=t["latency_s"] or 0) for t in turns)
    answer = {k: plan.get(k) for k in ("decision", "p_lower", "reasoning", "key_facts", "plan")}
    root = tracer.start_span(
        f"{plan.get('agent') or 'agent'}: {row['ticker'] or 'weekly review'} {row['decision']}",
        start_time=_ns(start), attributes={
            A.OPENINFERENCE_SPAN_KIND: Kind.AGENT.value,
            A.INPUT_VALUE: turns[0].get("prompt_text") or "", A.INPUT_MIME_TYPE: "text/plain",
            A.OUTPUT_VALUE: json.dumps(answer, indent=1, default=str), A.OUTPUT_MIME_TYPE: "application/json",
            A.METADATA: json.dumps({"plan_id": row["id"], "alert_id": row["alert_id"], "kind": row["kind"],
                                    "status": row["status"], "reasons": plan.get("reasons"),
                                    "cost_usd": plan.get("cost_usd"), "turns": plan.get("turns"),
                                    "model": plan.get("agent_model"), "run_ref": plan.get("run_ref")}, default=str),
            "plan.id": row["id"], "decision": row["decision"]})
    ctx = trace.set_span_in_context(root)
    pending = list(outputs)
    k = 0   # tool spans sent
    for n, t in enumerate(turns):
        t0 = _time(t["created_at"])
        t1 = t0 + timedelta(seconds=t["latency_s"] or 0)
        out = "\n\n".join(x for x in (
            f"Thinking:\n{t['reasoning_text']}" if t.get("reasoning_text") else "",
            f"Answer / tool calls:\n{t['response_text']}" if t.get("response_text") else "") if x)
        s = tracer.start_span(f"turn {n + 1}", context=ctx, start_time=_ns(t0), attributes={
            A.OPENINFERENCE_SPAN_KIND: Kind.LLM.value,
            A.LLM_MODEL_NAME: t.get("model") or t.get("model_requested") or "", A.LLM_PROVIDER: t["provider"],
            A.INPUT_VALUE: t.get("prompt_text") or "", A.OUTPUT_VALUE: out or "(no text)",
            A.LLM_TOKEN_COUNT_PROMPT: (t.get("input_tokens") or 0) + (t.get("cached_tokens") or 0),
            A.LLM_TOKEN_COUNT_COMPLETION: t.get("output_tokens") or 0,
            A.LLM_TOKEN_COUNT_TOTAL: (t.get("input_tokens") or 0) + (t.get("cached_tokens") or 0)
            + (t.get("output_tokens") or 0),
            "llm.token_count.completion_details.reasoning": t.get("reasoning_tokens") or 0,
            "llm.token_count.prompt_details.cache_read": t.get("cached_tokens") or 0,
            "llm.cost.total": t.get("cost_usd") or 0.0, "llm_log.id": t["id"]})
        if not t.get("ok", 1):
            s.set_status(trace.Status(trace.StatusCode.ERROR, t.get("error") or "failed"))
        s.end(end_time=_ns(t1))
        # The tools this turn asked for are logged with the next turn (settings.tool_calls); they ran after it.
        nxt = json.loads(turns[n + 1]["settings"] or "{}").get("tool_calls") if n + 1 < len(turns) else None
        tt = t1
        for call in nxt or []:
            dur = timedelta(seconds=call.get("seconds") or 0)
            ts = tracer.start_span(call["tool"], context=ctx, start_time=_ns(tt), attributes={
                A.OPENINFERENCE_SPAN_KIND: Kind.TOOL.value, A.TOOL_NAME: call["tool"],
                A.TOOL_PARAMETERS: json.dumps(call.get("args") or {}),
                A.INPUT_VALUE: json.dumps(call.get("args") or {}), A.INPUT_MIME_TYPE: "application/json",
                A.OUTPUT_VALUE: _take(pending, call["tool"]),
                A.OUTPUT_MIME_TYPE: "application/json"})
            if call.get("error"):
                ts.set_status(trace.Status(trace.StatusCode.ERROR, "tool error"))
            ts.end(end_time=_ns(tt + dur))
            tt += dur
            k += 1
    root.end(end_time=_ns(end))
    provider.shutdown()   # flushes
    if len(tools) != k:
        log.info("plan %s: %s tool calls logged on the plan, %s traced", row["id"], len(tools), k)
    return True


def backfill(settings: Settings | None) -> list[int]:
    """Send every saved plan. Phoenix keeps each send as a new trace, so run this once."""
    if not _up(cfg(settings)["endpoint"]):
        raise RuntimeError(f"Phoenix is not running at {cfg(settings)['endpoint']}")
    with db.connect() as conn:
        ids = [r["id"] for r in conn.execute("SELECT id FROM plans ORDER BY id").fetchall()]
    return [i for i in ids if export(settings, i, force=True)]
