"""Every paid model provider in one place: API keys, endpoints, and one function per kind of call.

  anthropic             Claude (Messages API, SDK)            ANTHROPIC_API_KEY
  gemini                Google's Gemini API (generateContent)  GEMINI_API_KEY
  openrouter_chat       any chat model on OpenRouter            OPENROUTER_API_KEY
  openrouter_decisions  OpenRouter's Decisions API (Jev)        OPENROUTER_API_KEY

Each function sends one request, logs it with llmlog (which also prices it), and returns the provider's
answer with its cost. They raise on HTTP errors, refusals and missing keys; callers decide what a failure
means (an alert never waits on one). The local Gemma server is in llm.py: it is free, and it speaks the
OpenAI format through the openai package.

`http` / `client` arguments take a test double (anything with httpx's post(), or the Anthropic client's
messages.create()).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx

from . import llmlog
from .config import env

KEYS = {"anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY",
        "openrouter_chat": "OPENROUTER_API_KEY", "openrouter_decisions": "OPENROUTER_API_KEY"}
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
GEMINI_RETRY_STATUS = (429, 500, 502, 503, 504)


class MissingKey(RuntimeError):
    pass


def has_key(provider: str) -> bool:
    return bool(env(KEYS[provider]))


def require_key(provider: str) -> str:
    """The provider's API key, or MissingKey naming the .env variable to set."""
    value = env(KEYS[provider])
    if not value:
        raise MissingKey(f"{KEYS[provider]} is not set in .env")
    return value


def headers(provider: str) -> dict:
    """Request headers with the key. A missing key isn't checked here: callers check has_key/require_key first
    (and a test double needs none)."""
    key = env(KEYS[provider]) or ""
    if provider == "gemini":
        return {"x-goog-api-key": key, "Content-Type": "application/json"}
    return {"Authorization": f"Bearer {key}"}


def _cost(lc: llmlog.Call) -> float:
    return float(lc.rec.get("cost_usd") or 0.0)


# ------------------------------------------------------------------------------------------------ Anthropic

def anthropic_client(timeout: float, client=None):
    """An Anthropic SDK client (imported lazily, so the rest of the app runs without the package)."""
    if client is not None:
        return client
    import anthropic

    return anthropic.Anthropic(api_key=require_key("anthropic"), timeout=timeout)


@dataclass
class Reply:
    text: str          # the answer's text (JSON when a schema was given)
    model: str         # what the provider says it ran
    resp: Any          # the SDK response
    cost_usd: float


def anthropic_message(*, model: str, system: str, content, purpose: str, effort: str = "high",
                      max_tokens: int = 16000, schema: dict | None = None, timeout: float = 120, client=None,
                      require_end_turn: bool = False, **log) -> Reply:
    """One Messages API call with adaptive thinking; `schema` asks for JSON output. `log` goes to llmlog.call
    (ref, alert_id, ticker, settings)."""
    client = anthropic_client(timeout, client)
    output = {"effort": effort} | ({"format": {"type": "json_schema", "schema": schema}} if schema else {})
    body = dict(model=model, max_tokens=max_tokens, system=system, thinking={"type": "adaptive"},
                output_config=output, messages=[{"role": "user", "content": content}])
    settings = {"effort": effort, "max_tokens": max_tokens, "thinking": "adaptive"} | (log.pop("settings", None) or {})
    with llmlog.call("anthropic", model, purpose, system=system, prompt=content, request=body, settings=settings,
                     **log) as lc:
        resp = client.messages.create(**body)
        lc.anthropic(resp)
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"model declined: {getattr(resp, 'stop_details', None)}")
        if require_end_turn and resp.stop_reason != "end_turn":
            raise RuntimeError(f"stop_reason {resp.stop_reason}")
    text = next((b.text for b in resp.content if b.type == "text"), "")
    return Reply(text, resp.model, resp, _cost(lc))


# ------------------------------------------------------------------------------------------------ Gemini

def gemini_generate(model: str, body: dict, *, purpose: str, timeout: float, http=None, attempts: int = 1,
                    log_request: dict | None = None, **log) -> tuple[dict, float]:
    """generateContent. Retries 429/5xx up to `attempts` times with a growing pause. Returns (data, cost)."""
    http = http or httpx
    model = model.split("/")[-1]          # accept google/gemini-4-neon too
    url = f"{GEMINI_URL}/models/{model}:generateContent"
    settings = log.pop("settings", None) or {}
    for attempt in range(1, attempts + 1):
        with llmlog.call("gemini", model, purpose, request=log_request or body,
                         settings=settings | ({"attempt": attempt} if attempts > 1 else {}), **log) as lc:
            r = http.post(url, json=body, headers=headers("gemini"), timeout=timeout)
            lc.http(r)
            if r.status_code in GEMINI_RETRY_STATUS and attempt < attempts:
                lc.fail(f"HTTP {r.status_code}; retrying")
            else:
                r.raise_for_status()
                data = r.json()
                lc.gemini(data)
                factor = getattr(http, "price_factor", None)   # batch.BatchClient: Batch API price
                if factor and lc.rec.get("cost_usd") is not None:
                    lc.rec |= {"cost_usd": lc.rec["cost_usd"] * factor, "cost_source": "computed_batch"}
                return data, _cost(lc)
        time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def gemini_cache(model: str, body: dict, *, timeout: float, http=None, log_request: dict | None = None,
                 settings: dict | None = None) -> dict:
    """Create an explicit cachedContents entry. Returns Google's answer (its `name` is the cache id)."""
    http = http or httpx
    with llmlog.call("gemini", model, "agent_cache", request=log_request or body, settings=settings) as lc:
        r = http.post(f"{GEMINI_URL}/cachedContents", json=body, headers=headers("gemini"), timeout=timeout)
        lc.http(r)
        r.raise_for_status()
        data = r.json()
        lc.rec["response_json"] = llmlog._dumps(data)
        lc.rec["cache_write_tokens"] = (data.get("usageMetadata") or {}).get("totalTokenCount")
    return data


# ------------------------------------------------------------------------------------------------ OpenRouter

def openrouter_chat(body: dict, *, purpose: str, timeout: float, http=None, log_request: dict | None = None,
                    **log) -> tuple[dict, float]:
    """Chat completions (OpenAI format). Returns (data, cost as OpenRouter reported it)."""
    http = http or httpx
    with llmlog.call("openrouter_chat", body["model"], purpose, request=log_request or body, **log) as lc:
        r = http.post(OPENROUTER_CHAT_URL, json=body, timeout=timeout, headers=headers("openrouter_chat"))
        lc.http(r)
        r.raise_for_status()
        data = r.json()
        lc.openai_chat(data)
    return data, _cost(lc)


def openrouter_decision(model: str, state, questions: dict, *, purpose: str, timeout: float = 120, http=None,
                        **log) -> tuple[dict, float]:
    """The Decisions API (typed choices with probabilities, no prose). Returns (data, cost)."""
    http = http or httpx
    body = {"model": model, "state": state, "questions": questions}
    with llmlog.call("openrouter_decisions", model, purpose, prompt=state, request=body, **log) as lc:
        r = http.post(OPENROUTER_DECISIONS_URL, json=body, timeout=timeout, headers=headers("openrouter_decisions"))
        lc.http(r)
        r.raise_for_status()
        data = r.json()
        lc.openrouter_decisions(data)
    return data, _cost(lc)
