"""Local LLM access over the OpenAI-compatible API (Ollama, LM Studio, mlx_lm.server)."""
from __future__ import annotations

import json
import logging
import time
from typing import Callable, TypeVar

from openai import APIStatusError, OpenAI
from pydantic import BaseModel, ValidationError

from . import llmlog

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


def structured(llm_cfg: dict, system: str, user: str, schema: type[T],
               check: Callable[[T], str | None] | None = None, attempts: int = 2,
               purpose: str | None = None, ticker: str | None = None) -> tuple[T, dict]:
    """Ask for JSON matching `schema`. `check` returns an error message to retry with, or None if the result is OK.

    Tries the primary model `attempts` times, then the fallback model. Returns (result, metadata).
    """
    # max_retries=0: retries happen here, with feedback, not blindly in the SDK.
    client = OpenAI(base_url=llm_cfg["base_url"], api_key="local", max_retries=0,
                    timeout=llm_cfg.get("timeout_seconds", 180))
    models = [llm_cfg["model"]] + ([llm_cfg["fallback_model"]] if llm_cfg.get("fallback_model") else [])
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema(), "strict": True},
    }
    errors: list[str] = []

    schema_hint = (
        "\n\nRespond with ONLY a JSON object (no prose, no code fences) matching this JSON Schema:\n"
        + json.dumps(schema.model_json_schema())
    )

    for model in models:
        # Some backends (e.g. Ollama's MLX engine) don't support constrained JSON; then the schema
        # goes in the prompt instead, and validation below still enforces it.
        native = True
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        attempt = 0
        while attempt < attempts:
            attempt += 1
            t0 = time.monotonic()
            try:
                kwargs = {"response_format": response_format} if native else {}
                if llm_cfg.get("reasoning_effort"):  # Gemma 4 "thinks" by default; "none" is far faster
                    kwargs["reasoning_effort"] = llm_cfg["reasoning_effort"]
                body = dict(model=model, messages=list(messages), temperature=llm_cfg.get("temperature", 0.2),
                            max_tokens=llm_cfg.get("max_tokens", 1200), **kwargs)
                with llmlog.call("local", model, purpose, ticker=ticker, system=system, prompt=messages[-1]["content"],
                                 request=body | {"base_url": llm_cfg["base_url"], "attempt": attempt},
                                 settings={"temperature": body["temperature"], "max_tokens": body["max_tokens"],
                                           "reasoning_effort": kwargs.get("reasoning_effort"),
                                           "native_json": native}) as lc:
                    resp = client.chat.completions.create(**body)
                    lc.openai_chat(resp, local=True)
                    try:
                        content = _extract_json(resp.choices[0].message.content or "")
                        result = schema.model_validate_json(content)
                        problem = check(result) if check else None
                    except (ValidationError, json.JSONDecodeError) as exc:
                        lc.fail(f"invalid JSON: {str(exc)[:500]}")
                        raise
                    if problem:
                        lc.fail(f"check failed: {problem}")
                if problem is None:
                    meta = {"model": model, "attempt": attempt, "seconds": round(time.monotonic() - t0, 1)}
                    log.info("LLM ok: %s", meta)
                    return result, meta
                errors.append(f"{model}#{attempt}: {problem}")
                messages += [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": f"That response has a problem: {problem} Return corrected JSON."},
                ]
            except (ValidationError, json.JSONDecodeError) as exc:
                errors.append(f"{model}#{attempt}: invalid JSON: {str(exc)[:200]}")
            except APIStatusError as exc:
                if native and exc.status_code in (400, 422, 501) and "structured output" in str(exc).lower():
                    log.info("%s has no native structured output; using prompt-based JSON", model)
                    native = False
                    messages[-1] = {"role": "user", "content": user + schema_hint}
                    attempt -= 1  # capability probe doesn't count as an attempt
                    continue
                errors.append(f"{model}#{attempt}: {type(exc).__name__}: {str(exc)[:200]}")
                break
            except Exception as exc:  # noqa: BLE001  (connection refused, model missing, timeout)
                errors.append(f"{model}#{attempt}: {type(exc).__name__}: {str(exc)[:200]}")
                break  # no point retrying the same model on transport errors
    raise LLMError("; ".join(errors))


def _extract_json(text: str) -> str:
    """Tolerate code fences or stray prose around the JSON object."""
    text = text.strip()
    if text.startswith("{"):
        return text
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text
