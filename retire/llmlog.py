"""A durable log of every model call: what was asked, what came back, what it cost.

Every call to every model (local Gemma, Anthropic, Gemini, OpenRouter) goes through `call(...)`, which
writes one record, whether the call worked or not:

  data/llm_log/calls-YYYY-MM.jsonl   the raw record, appended first (survives anything that breaks SQLite)
  data/llm_log/llm_log.db            the same record in the `llm_calls` table, for `retire llm-log`

Both live in data/, which git ignores (the repo is public). The log does not follow `--db`: a backtest
against data/eval.db logs here too, so a rebuilt or deleted eval database can't take its call history with
it. API keys are never written: headers aren't logged, and known key values and key-shaped strings are
scrubbed from everything that is. Inline images are replaced by their size.

Cost: OpenRouter reports the charge per call (usage accounting), and that figure is used as is. Anthropic
cost is computed from the token counts and `anthropic_pricing` (defaults below). Other models use
`llm_pricing` in config.yaml (USD per million tokens) if set; otherwise the call is logged as "unpriced".
Local models cost 0. This log is the only cost record: usage.py reads its totals and the monthly budget
from here.

Logging never raises into the caller, and never hides the caller's own exception.

Context (which run, which alert) is carried in context variables: the CLI sets the run, and
`with llmlog.context(purpose=..., alert_id=..., ticker=...)` labels the calls made inside it.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import os
import re
import sqlite3
import sys
import threading
import time
import types
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import DATA_DIR

log = logging.getLogger(__name__)

LOG_DIR = DATA_DIR / "llm_log"
PRICING: dict[str, dict] = {}   # non-Anthropic prices, USD per million tokens (config.yaml llm_pricing)

# Anthropic list prices, USD per million tokens (pricing page, checked 2026-12-11). Override in config.yaml
# `anthropic_pricing`. Cache writes: 1.25x input for the 5-minute cache, 2x for the 1-hour cache.
DEFAULT_ANTHROPIC_PRICING = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_write_5m": 5.00, "cache_write_1h": 8.00,
                        "cache_read": 0.20},
}
ANTHROPIC_PRICING: dict[str, dict] = dict(DEFAULT_ANTHROPIC_PRICING)

_ctx: contextvars.ContextVar[dict] = contextvars.ContextVar("llmlog_ctx", default={})
_lock = threading.Lock()

COLUMNS = [
    "created_at", "run_id", "command", "db", "purpose", "caller", "mode", "alert_id", "ticker", "ref",
    "provider", "model_requested", "model", "settings", "system_text", "prompt_text", "request_json",
    "response_text", "reasoning_text", "response_json", "stop_reason", "generation_id", "http_status",
    "input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "cache_write_tokens",
    "cost_usd", "cost_source", "latency_s", "ok", "error",
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_calls (
    id               INTEGER PRIMARY KEY,
    uid              TEXT UNIQUE,         -- same id as the JSONL record
    created_at       TEXT NOT NULL,       -- UTC, when the call started
    run_id           TEXT,                -- one CLI invocation, e.g. decide-20261212T013300-ab12
    command          TEXT,                -- the command line that made the call
    db               TEXT,                -- the alert database in use (retire.db, eval.db, ...)
    purpose          TEXT,                -- triage | decision | agent | lesson | leadwatch | review | recap | bench
    caller           TEXT,                -- module.function that made the call
    mode             TEXT,                -- decisions: live | backfill
    alert_id         INTEGER,
    ticker           TEXT,
    ref              TEXT,                -- e.g. model label (astra), agent:3:turn2
    provider         TEXT NOT NULL,       -- local | anthropic | gemini | openrouter_chat | openrouter_decisions
    model_requested  TEXT,
    model            TEXT,                -- what the provider says it ran
    settings         TEXT,                -- JSON: effort, max_tokens, temperature, thinking
    system_text      TEXT,
    prompt_text      TEXT,
    request_json     TEXT,                -- the full request body (no headers, so no keys)
    response_text    TEXT,                -- the answer as text (tool calls as JSON)
    reasoning_text   TEXT,                -- readable thinking, if the provider returns it
    response_json    TEXT,                -- the full raw response
    stop_reason      TEXT,
    generation_id    TEXT,                -- provider's id, e.g. OpenRouter gen-..., Anthropic msg_...
    http_status      INTEGER,
    input_tokens     INTEGER,             -- uncached input
    output_tokens    INTEGER,             -- includes reasoning
    reasoning_tokens INTEGER,             -- hidden thinking, where reported
    cached_tokens    INTEGER,             -- input read from cache
    cache_write_tokens INTEGER,
    cost_usd         REAL,
    cost_source      TEXT,                -- provider | computed | local | unpriced
    latency_s        REAL,
    ok               INTEGER NOT NULL,
    error            TEXT
);
CREATE INDEX IF NOT EXISTS llm_calls_created ON llm_calls(created_at);
CREATE INDEX IF NOT EXISTS llm_calls_run ON llm_calls(run_id);
CREATE INDEX IF NOT EXISTS llm_calls_alert ON llm_calls(alert_id);
"""


def configure(raw_config: dict) -> None:
    PRICING.clear()
    PRICING.update((raw_config or {}).get("llm_pricing") or {})
    ANTHROPIC_PRICING.clear()
    ANTHROPIC_PRICING.update(DEFAULT_ANTHROPIC_PRICING)
    ANTHROPIC_PRICING.update((raw_config or {}).get("anthropic_pricing") or {})


# ------------------------------------------------------------------------------------------------ Anthropic cost

def _anthropic_price(model_id: str) -> dict:
    if model_id in ANTHROPIC_PRICING:
        return ANTHROPIC_PRICING[model_id]
    # Provider ids can carry a suffix; match on prefix, else fall back to Opus 5.5 rates (and say so).
    for k, v in ANTHROPIC_PRICING.items():
        if model_id and model_id.startswith(k):
            return v
    log.warning("no price for %s; using claude-opus-5-5 rates. Add it to anthropic_pricing in config.yaml", model_id)
    return ANTHROPIC_PRICING.get("claude-opus-5-5") or DEFAULT_ANTHROPIC_PRICING["claude-opus-5-5"]


def _get(u, key, default=0):
    v = u.get(key) if isinstance(u, dict) else getattr(u, key, None)
    return default if v is None else v


def anthropic_tokens(u) -> dict:
    """Normalise an Anthropic `usage` object (SDK model or dict) into our four billing buckets."""
    if hasattr(u, "model_dump"):
        u = u.model_dump()
    cc = _get(u, "cache_creation", None) or {}
    w1h = int(_get(cc, "ephemeral_1h_input_tokens", 0))
    w5m = int(_get(cc, "ephemeral_5m_input_tokens", 0))
    total_w = int(_get(u, "cache_creation_input_tokens", 0))
    if w1h + w5m != total_w:  # older responses only give the total: treat it as 5-minute writes
        w5m = max(total_w - w1h, 0)
    return {"input_tokens": int(_get(u, "input_tokens", 0)), "output_tokens": int(_get(u, "output_tokens", 0)),
            "cache_write_5m": w5m, "cache_write_1h": w1h, "cache_read_tokens": int(_get(u, "cache_read_input_tokens", 0))}


def anthropic_cost(model_id: str, t: dict) -> float:
    """USD for one call's tokens (from anthropic_tokens). Thinking is billed as output and is in output_tokens."""
    p = _anthropic_price(model_id)
    return (t["input_tokens"] * p["input"] + t["output_tokens"] * p["output"]
            + t["cache_write_5m"] * p.get("cache_write_5m", p["input"] * 1.25)
            + t["cache_write_1h"] * p.get("cache_write_1h", p["input"] * 2)
            + t["cache_read_tokens"] * p.get("cache_read", p["input"] * 0.1)) / 1_000_000


# ------------------------------------------------------------------------------------------------ context

def set_run(command: str, *, db_name: str | None = None) -> str:
    """Start a run (one CLI invocation). Returns its id."""
    name = (command.split() or ["run"])[0]
    run_id = f"{name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:4]}"
    _ctx.set(dict(_ctx.get()) | {"run_id": run_id, "command": command, "db": db_name})
    return run_id


@contextlib.contextmanager
def context(**labels):
    """Label every call made inside the block (purpose, alert_id, ticker, mode, ...)."""
    token = _ctx.set(dict(_ctx.get()) | {k: v for k, v in labels.items() if v is not None})
    try:
        yield
    finally:
        _ctx.reset(token)


def snapshot() -> contextvars.Context:
    """A copy of the current context, for running work in another thread with the same labels."""
    return contextvars.copy_context()


# ------------------------------------------------------------------------------------------------ scrubbing

_KEY_PATTERNS = [re.compile(p) for p in (r"sk-[A-Za-z0-9_\-]{16,}", r"AIza[0-9A-Za-z_\-]{30,}",
                                         r"(?i)bearer\s+[A-Za-z0-9._\-]{12,}")]


def _secret_values() -> list[str]:
    return [v for k, v in os.environ.items()
            if re.search(r"KEY|TOKEN|SECRET|PASSWORD", k, re.I) and v and len(v) >= 12]


def _json_or_text(x):
    """Tool-call arguments arrive as a JSON string from OpenAI-style APIs; keep them readable either way."""
    try:
        return json.loads(x) if isinstance(x, str) else x
    except ValueError:
        return x


def scrub(text: str | None) -> str | None:
    if not text:
        return text
    for v in _secret_values():
        text = text.replace(v, "[REDACTED]")
    for p in _KEY_PATTERNS:
        text = p.sub("[REDACTED]", text)
    return text


def _plain(obj):
    """JSON-safe copy: SDK objects dumped, inline images replaced by their size."""
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(mode="json", exclude_none=True)
    elif isinstance(obj, types.SimpleNamespace):   # test doubles shaped like SDK objects
        obj = vars(obj)
    if isinstance(obj, dict):
        if obj.get("type") == "base64" and isinstance(obj.get("data"), str):
            return {k: (f"<{len(v)} base64 chars omitted>" if k == "data" else v) for k, v in obj.items()}
        if "inline_data" in obj or "inlineData" in obj:
            return {k: ("<inline data omitted>" if k in ("inline_data", "inlineData") else _plain(v))
                    for k, v in obj.items()}
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _dumps(obj) -> str | None:
    if obj is None:
        return None
    if isinstance(obj, (str, bytes)):
        obj = obj.decode(errors="replace") if isinstance(obj, bytes) else obj
        return scrub(obj)
    return scrub(json.dumps(_plain(obj), ensure_ascii=False, default=str))


def _caller() -> str:
    f = sys._getframe(1)
    while f is not None:
        mod = f.f_globals.get("__name__", "")
        if mod != __name__ and not mod.startswith("contextlib"):
            return f"{mod}.{f.f_code.co_name}"
        f = f.f_back
    return ""


# ------------------------------------------------------------------------------------------------ one call

class Call:
    """Collects one call's details; written on exit, whatever happened."""

    def __init__(self, provider: str, model: str, purpose: str | None = None, *, system=None, prompt=None,
                 request=None, settings: dict | None = None, ref=None, alert_id=None, ticker=None):
        ctx = _ctx.get()
        self.rec: dict = {
            "uid": uuid.uuid4().hex, "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "run_id": ctx.get("run_id"), "command": ctx.get("command"), "db": ctx.get("db"),
            "purpose": purpose or ctx.get("purpose") or "unlabelled", "caller": _caller(), "mode": ctx.get("mode"),
            "alert_id": alert_id if alert_id is not None else ctx.get("alert_id"),
            "ticker": ticker or ctx.get("ticker"), "ref": ref or ctx.get("ref"),
            "provider": provider, "model_requested": model, "model": None,
            "settings": _dumps({k: v for k, v in (settings or {}).items() if v is not None}),
            "system_text": system if isinstance(system, str) or system is None else _dumps(system),
            "prompt_text": prompt if isinstance(prompt, str) or prompt is None else _dumps(prompt),
            "request_json": _dumps(request), "ok": 0,
        }
        self._t0 = 0.0

    def __enter__(self):
        self._t0 = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.rec["latency_s"] = round(time.monotonic() - self._t0, 3)
        if exc is not None:
            msg = f"{exc_type.__name__}: {exc}"
            resp = getattr(exc, "response", None)
            if resp is not None and hasattr(resp, "text"):
                with contextlib.suppress(Exception):
                    self.rec.setdefault("http_status", resp.status_code)
                    self.rec["response_json"] = self.rec.get("response_json") or _dumps(resp.text)
                    msg += f" | {resp.text[:500]}"
            self.rec["error"] = self.rec.get("error") or scrub(msg)[:4000]
        self.rec["ok"] = int(exc is None and not self.rec.get("error"))
        write(self.rec)
        return False  # never swallow the caller's exception

    # ---- fill-ins --------------------------------------------------------------------------------------

    def fail(self, message: str) -> None:
        """Mark the call failed without an exception (e.g. the answer didn't validate)."""
        self.rec["error"] = scrub(message)[:4000]

    def http(self, r) -> None:
        """Record an httpx response's status (and its body, if it isn't JSON we'll parse later)."""
        self.rec["http_status"] = r.status_code
        if r.status_code >= 400:
            self.rec["response_json"] = _dumps(r.text)

    def anthropic(self, resp) -> None:
        d = _plain(resp)
        self.rec["response_json"] = _dumps(d)
        self.rec["model"] = d.get("model")
        self.rec["generation_id"] = d.get("id")
        self.rec["stop_reason"] = d.get("stop_reason")
        texts, thinking = [], []
        for b in d.get("content") or []:
            if b.get("type") == "text":
                texts.append(b.get("text", ""))
            elif b.get("type") == "thinking":
                thinking.append(b.get("thinking", ""))
            elif b.get("type") == "redacted_thinking":
                thinking.append("[redacted thinking]")
            elif b.get("type") == "tool_use":
                texts.append(json.dumps({"tool_use": b.get("name"), "input": b.get("input")}, default=str))
        self.rec["response_text"] = scrub("\n".join(texts))
        self.rec["reasoning_text"] = scrub("\n".join(t for t in thinking if t)) or None
        t = anthropic_tokens(d.get("usage") or {})
        self.rec |= {"input_tokens": t["input_tokens"], "output_tokens": t["output_tokens"],
                     "cached_tokens": t["cache_read_tokens"], "cache_write_tokens": t["cache_write_5m"] + t["cache_write_1h"],
                     "cost_usd": anthropic_cost(self.rec["model"] or self.rec["model_requested"], t),
                     "cost_source": "computed"}

    def openai_chat(self, data, *, local: bool = False) -> None:
        """OpenAI-style chat completion: OpenRouter, or a local server (Ollama, LM Studio)."""
        d = _plain(data)
        self.rec["response_json"] = _dumps(d)
        self.rec["model"] = d.get("model")
        self.rec["generation_id"] = d.get("id")
        ch = (d.get("choices") or [{}])[0]
        m = ch.get("message") or {}
        self.rec["stop_reason"] = ch.get("finish_reason")
        calls = [json.dumps({"tool_use": (t.get("function") or {}).get("name"),
                             "input": _json_or_text((t.get("function") or {}).get("arguments"))}, default=str)
                 for t in m.get("tool_calls") or []]
        self.rec["response_text"] = scrub("\n".join([m.get("content") or ""] + calls).strip())
        reasoning = m.get("reasoning") or m.get("reasoning_content")
        if not reasoning:  # readable parts of reasoning_details (encrypted parts are useless to read)
            reasoning = "\n".join(x.get("text") or x.get("summary") or "" for x in m.get("reasoning_details") or []
                                  if x.get("type") in ("reasoning.text", "reasoning.summary"))
        self.rec["reasoning_text"] = scrub(reasoning) or None
        u = d.get("usage") or {}
        cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
        self.rec |= {"input_tokens": (u.get("prompt_tokens") or 0) - cached, "output_tokens": u.get("completion_tokens"),
                     "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                     "cached_tokens": cached,
                     "cache_write_tokens": (u.get("prompt_tokens_details") or {}).get("cache_write_tokens")}
        if local:
            self.rec |= {"cost_usd": 0.0, "cost_source": "local"}
        elif u.get("cost") is not None:
            self.rec |= {"cost_usd": float(u["cost"]), "cost_source": "provider"}
        else:
            self._price()

    def gemini(self, data) -> None:
        d = _plain(data)
        self.rec["response_json"] = _dumps(d)
        self.rec["model"] = d.get("modelVersion")
        self.rec["generation_id"] = d.get("responseId")
        cand = (d.get("candidates") or [{}])[0]
        self.rec["stop_reason"] = cand.get("finishReason")
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        calls = [json.dumps({"tool_use": p["functionCall"].get("name"), "input": p["functionCall"].get("args")},
                            default=str) for p in parts if p.get("functionCall")]
        self.rec["response_text"] = scrub("\n".join([text] + calls).strip())
        self.rec["reasoning_text"] = scrub("".join(p.get("text", "") for p in parts if p.get("thought"))) or None
        u = d.get("usageMetadata") or {}
        cached = u.get("cachedContentTokenCount") or 0
        thoughts = u.get("thoughtsTokenCount") or 0
        self.rec |= {"input_tokens": (u.get("promptTokenCount") or 0) - cached, "cached_tokens": cached,
                     "output_tokens": (u.get("candidatesTokenCount") or 0) + thoughts, "reasoning_tokens": thoughts}
        self._price()

    def openrouter_decisions(self, data) -> None:
        d = _plain(data)
        self.rec["response_json"] = _dumps(d)
        self.rec["model"] = d.get("model")
        self.rec["generation_id"] = d.get("id")
        self.rec["response_text"] = _dumps(d.get("answers", d))
        u = d.get("usage") or {}
        self.rec |= {"input_tokens": u.get("prompt_tokens") or u.get("input_tokens"),
                     "output_tokens": u.get("completion_tokens") or u.get("output_tokens")}
        if u.get("cost") is not None:
            self.rec |= {"cost_usd": float(u["cost"]), "cost_source": "provider"}
        else:
            self._price()

    def _price(self) -> None:
        model = self.rec.get("model_requested") or ""
        p = PRICING.get(model) or PRICING.get(self.rec.get("model") or "")
        if not p:
            self.rec |= {"cost_usd": None, "cost_source": "unpriced"}
            return
        r = self.rec
        usd = ((r.get("input_tokens") or 0) * p["input"] + (r.get("output_tokens") or 0) * p["output"]
               + (r.get("cached_tokens") or 0) * p.get("cache_read", p["input"] * 0.25)) / 1_000_000
        self.rec |= {"cost_usd": usd, "cost_source": "computed"}


def call(provider: str, model: str, purpose: str | None = None, **kw) -> Call:
    """`with llmlog.call("openrouter_chat", model, request=body, prompt=user) as c: ... c.openai_chat(data)`"""
    return Call(provider, model, purpose, **kw)


# ------------------------------------------------------------------------------------------------ storage

def _db_path() -> Path:
    return LOG_DIR / "llm_log.db"


def connect() -> sqlite3.Connection:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(_db_path(), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def write(rec: dict) -> None:
    """Append to the JSONL file, then insert into SQLite. Never raises."""
    try:
        with _lock:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = LOG_DIR / f"calls-{rec['created_at'][:7]}.jsonl"
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())
    except Exception:  # noqa: BLE001
        log.exception("could not append the LLM call to the JSONL log")
    try:
        with _lock, contextlib.closing(connect()) as conn, conn:
            cols = ["uid"] + COLUMNS
            conn.execute(f"INSERT OR IGNORE INTO llm_calls({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                         [rec.get(c) for c in cols])
    except Exception:  # noqa: BLE001
        log.exception("could not save the LLM call to %s (it is in the JSONL file)", _db_path())


# ------------------------------------------------------------------------------------------------ reading

def window(days: int | None = None, month: str | None = None) -> tuple[str, str]:
    if month:
        y, m = map(int, month.split("-"))
        return f"{y:04d}-{m:02d}", f"{y + (m == 12):04d}-{m % 12 + 1:02d}"
    if days:
        return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds"), "9999"
    return "0000", "9999"


def summary(group: str, *, days: int | None = None, month: str | None = None, run: str | None = None) -> list[dict]:
    """Calls, errors, tokens and cost grouped by `group` (model, purpose, provider, run_id, day)."""
    col = {"model": "provider || '  ' || COALESCE(model_requested, model)", "purpose": "purpose",
           "provider": "provider", "run": "run_id", "day": "substr(created_at, 1, 10)", "db": "db"}[group]
    start, end = window(days, month)
    where, args = "created_at >= ? AND created_at < ?", [start, end]
    if run:
        where += " AND run_id = ?"
        args.append(run)
    with contextlib.closing(connect()) as conn:
        rows = conn.execute(
            f"SELECT {col} AS k, COUNT(*) calls, SUM(1 - ok) errors, SUM(COALESCE(input_tokens, 0)) input_tokens,"
            " SUM(COALESCE(cached_tokens, 0)) cached_tokens, SUM(COALESCE(output_tokens, 0)) output_tokens,"
            " SUM(COALESCE(reasoning_tokens, 0)) reasoning_tokens, SUM(COALESCE(cost_usd, 0)) cost_usd,"
            " SUM(cost_source = 'unpriced') unpriced, AVG(latency_s) latency_s, MIN(created_at) first,"
            " MAX(created_at) last, MAX(command) command"
            f" FROM llm_calls WHERE {where} GROUP BY k ORDER BY cost_usd DESC, calls DESC", args).fetchall()
    return [dict(r) for r in rows]


def recent(n: int = 20, *, run: str | None = None) -> list[dict]:
    with contextlib.closing(connect()) as conn:
        q = ("SELECT id, created_at, run_id, purpose, provider, COALESCE(model, model_requested) model, ticker,"
             " alert_id, input_tokens, cached_tokens, output_tokens, reasoning_tokens, cost_usd, cost_source,"
             " latency_s, ok, error FROM llm_calls")
        rows = (conn.execute(q + " WHERE run_id = ? ORDER BY id DESC LIMIT ?", (run, n)) if run
                else conn.execute(q + " ORDER BY id DESC LIMIT ?", (n,))).fetchall()
    return [dict(r) for r in rows][::-1]


def get(call_id: int) -> dict | None:
    with contextlib.closing(connect()) as conn:
        r = conn.execute("SELECT * FROM llm_calls WHERE id = ?", (call_id,)).fetchone()
    return dict(r) if r else None


# ------------------------------------------------------------------------------------------------ backfill

PROVIDER_FOR_RAW = {"claude-": "anthropic", "gemini-": "gemini"}


def backfill_decisions(db_paths: list[Path], model_cfgs: dict[str, dict]) -> int:
    """Import past SELL/HOLD calls from decisions tables (their saved prompt and raw response).

    Only rows with a saved response are imported; each is marked purpose=decision, cost from the response.
    Safe to run twice, and over copies of the same database (the uid is a hash of the saved response).
    """
    n = 0
    for path in db_paths:
        try:
            src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            src.row_factory = sqlite3.Row
            rows = src.execute("SELECT d.*, a.ticker FROM decisions d LEFT JOIN alerts a ON a.id = d.alert_id"
                               " WHERE d.raw IS NOT NULL").fetchall()
            src.close()
        except sqlite3.Error as exc:
            log.warning("skipping %s: %s", path, exc)
            continue
        for r in rows:
            cfg = model_cfgs.get(r["model"]) or {}
            provider = cfg.get("provider") or next((p for k, p in PROVIDER_FOR_RAW.items()
                                                    if (r["model_id"] or "").startswith(k)), "unknown")
            c = Call(provider, cfg.get("model") or r["model_id"], "decision", prompt=r["prompt"],
                     settings={k: cfg.get(k) for k in ("effort", "prompt")}, ref=r["model"],
                     alert_id=r["alert_id"], ticker=r["ticker"])
            # Keyed on the response itself, so copies of a database (trend_*.db) aren't counted twice.
            c.rec |= {"uid": "backfill:" + hashlib.sha1(r["raw"].encode()).hexdigest(), "created_at": r["created_at"], "run_id": None,
                      "command": "backfill from decisions table", "db": path.name, "caller": "backfill",
                      "mode": r["mode"], "latency_s": r["seconds"]}
            try:
                data = json.loads(r["raw"])
                {"anthropic": c.anthropic, "gemini": c.gemini, "openrouter_chat": c.openai_chat,
                 "openrouter_decisions": c.openrouter_decisions}.get(provider, lambda d: None)(data)
            except Exception as exc:  # noqa: BLE001
                c.rec["error"] = f"backfill parse: {exc}"
            if r["error"]:
                c.rec["error"] = r["error"]
            c.rec["ok"] = int(not c.rec.get("error"))
            with contextlib.closing(connect()) as conn, conn:
                before = conn.total_changes
                cols = ["uid"] + COLUMNS
                conn.execute(f"INSERT OR IGNORE INTO llm_calls({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                             [c.rec.get(k) for k in cols])
                n += conn.total_changes - before
    return n


def backfill_api_usage(db_paths: list[Path]) -> int:
    """Import Anthropic calls recorded only in the old `api_usage` table (before this log existed).

    Rows from the day this log's first call was written onward are skipped (both trackers counted those), and so
    are decision rows (backfill_decisions imports those with their prompts). Safe to run twice.
    """
    with contextlib.closing(connect()) as conn:
        first = conn.execute("SELECT MIN(created_at) FROM llm_calls WHERE caller NOT IN ('backfill', 'api_usage')"
                             ).fetchone()[0] or "9999"
    n = 0
    for path in db_paths:
        try:
            src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            src.row_factory = sqlite3.Row
            rows = src.execute("SELECT * FROM api_usage WHERE purpose != 'decision' AND created_at < ?",
                               (first[:10],)).fetchall()
            src.close()
        except sqlite3.Error as exc:
            log.info("no api_usage in %s: %s", path, exc)
            continue
        for r in rows:
            rec = {"uid": "api_usage:" + hashlib.sha1(f"{r['created_at']}|{r['ref']}|{r['model_id']}".encode()).hexdigest(),
                   "created_at": r["created_at"], "command": "backfill from api_usage", "db": path.name,
                   "caller": "api_usage", "purpose": r["purpose"], "alert_id": r["alert_id"], "ref": r["ref"],
                   "provider": "gemini" if (r["model_id"] or "").startswith("gemini") else
                               "anthropic" if (r["model_id"] or "").startswith("claude") else "openrouter_chat",
                   "model_requested": r["model_id"], "model": r["model_id"], "input_tokens": r["input_tokens"],
                   "output_tokens": r["output_tokens"], "cached_tokens": r["cache_read_tokens"],
                   "cache_write_tokens": r["cache_write_tokens"], "cost_usd": r["cost_usd"],
                   "cost_source": "computed", "latency_s": r["seconds"], "ok": 1}
            with contextlib.closing(connect()) as conn, conn:
                before = conn.total_changes
                cols = ["uid"] + COLUMNS
                conn.execute(f"INSERT OR IGNORE INTO llm_calls({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                             [rec.get(k) for k in cols])
                n += conn.total_changes - before
    return n
