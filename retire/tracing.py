"""Agent runs as traces in Arize Phoenix (optional; a local viewer at http://localhost:6006).

The model-call log (data/llm_log) and the plans table stay the record. This module only reads them and
sends one trace per agent run: a root AGENT span (the brief in, the decision and plan out), an LLM span per
turn (what was new in its prompt, the thinking, the tools it asked for, tokens and cost), and a TOOL span per
lookup with its arguments and output. Each tool output is taken from the conversation the model was sent on
its last turn, so past runs can be sent too (`retire traces --backfill`).

News reads (newsagent.py) get a trace each too, "News read (qwen4-35b-a3b): SNDK -7.5%": the headlines in, the dated events
out, an LLM span per turn, a TOOL span per article or price lookup, a GUARDRAIL span for each answer the code sent
back, and a CHAIN span when the agent failed and the headlines were read instead (the trace is then marked as an error).
They are sent after all of a check's emails, in one request.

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


def _ended(t: dict) -> datetime:
    return _time(t["created_at"]) + timedelta(seconds=t["latency_s"] or 0)


def _llm_span(tracer, ctx, name: str, t: dict, extra: dict | None = None) -> None:
    """One logged model call as an LLM span."""
    from openinference.semconv.trace import OpenInferenceSpanKindValues as Kind
    from openinference.semconv.trace import SpanAttributes as A
    from opentelemetry import trace

    out = "\n\n".join(x for x in (
        f"Thinking:\n{t['reasoning_text']}" if t.get("reasoning_text") else "",
        f"Answer / tool calls:\n{t['response_text']}" if t.get("response_text") else "") if x)
    prompt = (t.get("input_tokens") or 0) + (t.get("cached_tokens") or 0)
    s = tracer.start_span(name, context=ctx, start_time=_ns(_time(t["created_at"])), attributes={
        A.OPENINFERENCE_SPAN_KIND: Kind.LLM.value,
        A.LLM_MODEL_NAME: t.get("model") or t.get("model_requested") or "", A.LLM_PROVIDER: t["provider"],
        A.INPUT_VALUE: t.get("prompt_text") or "", A.OUTPUT_VALUE: out or "(no text)",
        A.LLM_TOKEN_COUNT_PROMPT: prompt,
        A.LLM_TOKEN_COUNT_COMPLETION: t.get("output_tokens") or 0,
        A.LLM_TOKEN_COUNT_TOTAL: prompt + (t.get("output_tokens") or 0),
        "llm.token_count.completion_details.reasoning": t.get("reasoning_tokens") or 0,
        "llm.token_count.prompt_details.cache_read": t.get("cached_tokens") or 0,
        "llm.cost.total": t.get("cost_usd") or 0.0, "llm_log.id": t["id"]} | (extra or {}))
    if not t.get("ok", 1):
        s.set_status(trace.Status(trace.StatusCode.ERROR, t.get("error") or "failed"))
    s.end(end_time=_ns(_ended(t)))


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
        t1 = _ended(t)
        _llm_span(tracer, ctx, f"turn {n + 1}", t)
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


# --------------------------------------------------------------------------------------------
# News reads
# --------------------------------------------------------------------------------------------

def _send(c: dict, spans) -> bool:
    """All spans of a trace in one request, 5 seconds at most, so a stuck Phoenix can't hold up a check for long."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import SpanExportResult

    ex = OTLPSpanExporter(endpoint=c["endpoint"].rstrip("/") + "/v1/traces", timeout=5)
    try:
        return ex.export(spans) == SpanExportResult.SUCCESS
    finally:
        ex.shutdown()


def _news_calls(ref: str) -> tuple[list[dict], list[dict]]:
    """A news read's logged calls: (the agent's turns, the headlines-only calls), oldest first."""
    with contextlib.closing(llmlog.connect()) as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM llm_calls WHERE substr(ref, 1, ?) = ? ORDER BY created_at, id", (len(ref) + 1, ref + ":"))]
    return [r for r in rows if ":turn" in r["ref"]], [r for r in rows if r["ref"].endswith(":headlines")]


def _messages(t: dict) -> dict:
    """The conversation sent and the answer, in the form Phoenix shows as chat messages."""
    try:
        sent = json.loads(t.get("request_json") or "{}").get("messages") or []
        got = [c["message"] for c in (json.loads(t.get("response_json") or "{}").get("choices") or [])[:1]]
    except (ValueError, KeyError, TypeError, AttributeError):
        return {}
    out = {}
    for side, msgs in (("llm.input_messages", sent), ("llm.output_messages", got)):
        for i, m in enumerate(msgs):
            p = f"{side}.{i}.message"
            out[f"{p}.role"] = m.get("role") or "assistant"
            if m.get("content"):
                out[f"{p}.content"] = m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])
            for k, tc in enumerate(m.get("tool_calls") or []):
                fn = tc.get("function") or {}
                out[f"{p}.tool_calls.{k}.tool_call.function.name"] = fn.get("name") or ""
                out[f"{p}.tool_calls.{k}.tool_call.function.arguments"] = str(fn.get("arguments") or "")
    return out


def export_news(settings: Settings | None, *, move, name: str, result: dict, alert_id: int | None = None,
                held_back: bool | None = None, label: str | None = None) -> bool:
    """Send one news read (triage.triage's result) to Phoenix. Never raises; False when skipped or it failed.
    `label` marks reads that aren't live alerts ("dry run", "test")."""
    try:
        c = cfg(settings)
        if not c["enabled"] or not _up(c["endpoint"]):
            return False
        return _send(c, _news_spans(c, move, name, result, alert_id, held_back, label))
    except Exception:  # noqa: BLE001  (tracing must never cost an alert)
        log.exception("could not send the news read for %s to Phoenix", getattr(move, "ticker", "?"))
        return False


def _news_spans(c: dict, move, name: str, result: dict, alert_id, held_back, label) -> tuple:
    from openinference.semconv.trace import OpenInferenceSpanKindValues as Kind
    from openinference.semconv.trace import SpanAttributes as A
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import SpanLimits, TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    done = InMemorySpanExporter()
    provider = TracerProvider(                                # the default limit of 128 attributes would cut long chats
        resource=Resource.create({"service.name": "retire", "openinference.project.name": c["project"]}),
        span_limits=SpanLimits(max_span_attributes=2000))
    provider.add_span_processor(SimpleSpanProcessor(done))
    tracer = provider.get_tracer("retire.news")

    ref, steps, error = result.get("run_ref") or "", result.get("steps") or [], result.get("agent_error")
    turns, plain = _news_calls(ref) if ref else ([], [])
    t = result.get("llm")
    times = [_time(x["created_at"]) for x in turns + plain] + [_time(s["start"]) for s in steps]
    ends = [_ended(x) for x in turns + plain] + [_time(s["start"]) + timedelta(seconds=s["seconds"]) for s in steps]
    now = datetime.now().astimezone()
    start, end = min(times, default=now), max(ends, default=now)

    model = next((x["model_requested"] for x in turns + plain), None) or ((t or {}).get("meta") or {}).get("model") or "?"
    notes = [n for n in (label, "agent failed" if error else None, "no reading" if t is None else
                         "headlines only" if not t.get("causes") and plain else None,
                         "held back" if held_back else None) if n]
    title = f"News read ({model.rsplit('/', 1)[-1]}): {move.ticker} {move.raw_pct:+.1f}%" + (f" [{', '.join(notes)}]" if notes else "")
    headlines = "\n".join(f"[{i}] ({x.get('kind')}, {x.get('source')}, {x.get('published')}) {x.get('title')}"
                          for i, x in enumerate(result.get("items") or [])) or "(no news items found)"
    root = tracer.start_span(title, start_time=_ns(start), attributes={
        A.OPENINFERENCE_SPAN_KIND: Kind.AGENT.value,
        A.INPUT_VALUE: f"{name} ({move.ticker}) {move.raw_pct:+.1f}% on {move.date}; {move.benchmark} "
                       f"{move.benchmark_pct:+.1f}%\n\nHeadlines:\n{headlines}", A.INPUT_MIME_TYPE: "text/plain",
        A.OUTPUT_VALUE: json.dumps({k: v for k, v in (t or {"error": result.get("error")}).items() if k != "meta"},
                                   indent=1, default=str), A.OUTPUT_MIME_TYPE: "application/json",
        A.METADATA: json.dumps({"alert_id": alert_id, "ticker": move.ticker, "date": move.date, "held_back": held_back,
                                "label": label, "run_ref": ref, "agent_error": error, "turns": len(turns),
                                "sent_back": sum(s["name"] == "answer sent back" for s in steps),
                                "cost_usd": sum(x["cost_usd"] or 0 for x in turns + plain)}, default=str)})
    ctx = trace.set_span_in_context(root)
    for n, x in enumerate(turns, 1):
        _llm_span(tracer, ctx, f"turn {n}", x, _messages(x))
    for s in steps:
        back = s["name"] == "answer sent back"
        out = s["output"] if isinstance(s["output"], str) else json.dumps(s["output"], ensure_ascii=False)
        args, t0 = json.dumps(s["args"], default=str), _time(s["start"])
        if back:       # call times are cut to the millisecond: keep this ahead of the turn it led to
            t0 -= timedelta(milliseconds=2)
        sp = tracer.start_span(s["name"] + (" (opened by the code)" if s["by"] == "code" and not back else ""),
                               context=ctx, start_time=_ns(t0), attributes={
            A.OPENINFERENCE_SPAN_KIND: (Kind.GUARDRAIL if back else Kind.TOOL).value,
            A.INPUT_VALUE: args, A.INPUT_MIME_TYPE: "application/json", A.OUTPUT_VALUE: out,
            A.OUTPUT_MIME_TYPE: "text/plain" if back else "application/json", "turn": s["turn"]}
            | ({} if back else {A.TOOL_NAME: s["name"], A.TOOL_PARAMETERS: args}))
        sp.end(end_time=_ns(t0 + timedelta(seconds=s["seconds"])))
    if plain or error:
        a, b = (_time(plain[0]["created_at"]), max(map(_ended, plain))) if plain else (end, end)
        fb = tracer.start_span("fallback: headlines only" if error else "headlines only", context=ctx, start_time=_ns(a),
                               attributes={A.OPENINFERENCE_SPAN_KIND: Kind.CHAIN.value,
                                           A.INPUT_VALUE: f"The news agent failed: {error}" if error else "The news agent is off",
                                           A.OUTPUT_VALUE: (t or {}).get("headline") or result.get("error") or ""})
        for x in plain:
            _llm_span(tracer, trace.set_span_in_context(fb),
                      f"{(x['model_requested'] or '?').rsplit('/', 1)[-1]}{' (local)' if x['provider'] == 'local' else ''}",
                      x, _messages(x))
        if t is None:
            fb.set_status(trace.Status(trace.StatusCode.ERROR, result.get("error") or "failed"))
        fb.end(end_time=_ns(b))
    if error or t is None:
        root.set_status(trace.Status(trace.StatusCode.ERROR, error or result.get("error") or "failed"))
    root.end(end_time=_ns(end))
    spans = done.get_finished_spans()
    provider.shutdown()
    return spans


def backfill(settings: Settings | None) -> list[int]:
    """Send every saved plan. Phoenix keeps each send as a new trace, so run this once."""
    if not _up(cfg(settings)["endpoint"]):
        raise RuntimeError(f"Phoenix is not running at {cfg(settings)['endpoint']}")
    with db.connect() as conn:
        ids = [r["id"] for r in conn.execute("SELECT id FROM plans ORDER BY id").fetchall()]
    return [i for i in ids if export(settings, i, force=True)]
