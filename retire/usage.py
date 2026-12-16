"""What the paid model calls cost: tokens and dollars for every Anthropic (Opus) call.

Every call records one row in `api_usage` (purpose: decision = the one-shot SELL/HOLD call in the alert
email, agent = an escalated Opus investigation, one row per turn, lesson = the learning-loop notes).
Cost is computed from the response's token counts and the prices in config.yaml `anthropic_pricing`
(USD per million tokens). Thinking tokens are billed as output and are included in output_tokens.

Recording never raises: a bookkeeping problem must not break an alert.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone

from . import db

log = logging.getLogger(__name__)

# Anthropic list prices, USD per million tokens (pricing page, checked 2026-12-11). Override in config.yaml.
# Cache writes: 1.25x input for the 5-minute cache, 2x for the 1-hour cache.
DEFAULT_PRICING = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_write_5m": 5.00, "cache_write_1h": 8.00,
                        "cache_read": 0.20},
}
PRICING: dict[str, dict] = dict(DEFAULT_PRICING)


def configure(raw_config: dict) -> None:
    PRICING.clear()
    PRICING.update(DEFAULT_PRICING)
    PRICING.update((raw_config or {}).get("anthropic_pricing") or {})


def _price(model_id: str) -> dict:
    if model_id in PRICING:
        return PRICING[model_id]
    # Provider ids can carry a suffix; match on prefix, else fall back to Opus 5.5 rates (and say so).
    for k, v in PRICING.items():
        if model_id and model_id.startswith(k):
            return v
    log.warning("no price for %s; using claude-opus-5-5 rates. Add it to anthropic_pricing in config.yaml", model_id)
    return PRICING.get("claude-opus-5-5") or DEFAULT_PRICING["claude-opus-5-5"]


def _get(u, key, default=0):
    v = u.get(key) if isinstance(u, dict) else getattr(u, key, None)
    return default if v is None else v


def tokens(u) -> dict:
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


def cost(model_id: str, t: dict) -> float:
    p = _price(model_id)
    return (t["input_tokens"] * p["input"] + t["output_tokens"] * p["output"]
            + t["cache_write_5m"] * p.get("cache_write_5m", p["input"] * 1.25)
            + t["cache_write_1h"] * p.get("cache_write_1h", p["input"] * 2)
            + t["cache_read_tokens"] * p.get("cache_read", p["input"] * 0.1)) / 1_000_000


def record_usd(model_id: str, u: dict, purpose: str, *, ref: str | None = None, alert_id=None,
               seconds: float | None = None) -> float:
    """Log one OpenAI-format call (OpenRouter) whose cost the provider reported. Returns the cost in USD."""
    try:
        cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
        usd = float(u.get("cost") or 0.0)
        with db.connect() as conn:
            db.save_usage(conn, {"model_id": model_id, "purpose": purpose, "ref": ref, "alert_id": alert_id,
                                 "input_tokens": (u.get("prompt_tokens") or 0) - cached,
                                 "output_tokens": u.get("completion_tokens") or 0, "cache_write_tokens": 0,
                                 "cache_read_tokens": cached, "cost_usd": usd, "seconds": seconds})
        return usd
    except Exception:  # noqa: BLE001
        log.exception("could not record usage")
        return 0.0


def record_tokens(model_id: str, purpose: str, *, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0,
                  cost_usd: float = 0.0, ref: str | None = None, alert_id=None, seconds: float | None = None) -> float:
    """Log one call whose tokens and cost were worked out by the caller (e.g. Gemini direct). Returns the cost."""
    try:
        with db.connect() as conn:
            db.save_usage(conn, {"model_id": model_id, "purpose": purpose, "ref": ref, "alert_id": alert_id,
                                 "input_tokens": input_tokens, "output_tokens": output_tokens, "cache_write_tokens": 0,
                                 "cache_read_tokens": cache_read_tokens, "cost_usd": float(cost_usd or 0.0),
                                 "seconds": seconds})
        return float(cost_usd or 0.0)
    except Exception:  # noqa: BLE001
        log.exception("could not record usage")
        return 0.0


def record(model_id: str, usage_obj, purpose: str, *, ref: str | None = None, alert_id=None,
           seconds: float | None = None) -> float:
    """Log one call. Returns its cost in USD (0.0 if it couldn't be recorded)."""
    try:
        t = tokens(usage_obj)
        usd = cost(model_id, t)
        with db.connect() as conn:
            db.save_usage(conn, {"model_id": model_id, "purpose": purpose, "ref": ref, "alert_id": alert_id,
                                 "input_tokens": t["input_tokens"], "output_tokens": t["output_tokens"],
                                 "cache_write_tokens": t["cache_write_5m"] + t["cache_write_1h"],
                                 "cache_read_tokens": t["cache_read_tokens"], "cost_usd": usd, "seconds": seconds})
        return usd
    except Exception:  # noqa: BLE001
        log.exception("could not record API usage for %s", purpose)
        return 0.0


def sync_decisions() -> int:
    """Add a usage row for every logged Opus decision not yet counted, from its saved response.

    Called after decisions are saved, and by `retire usage` (which also picks up calls made before tracking).
    """
    n = 0
    with db.connect() as conn:
        rows = conn.execute("SELECT d.id, d.alert_id, d.model_id, d.raw, d.seconds, d.created_at FROM decisions d"
                            " WHERE d.raw IS NOT NULL AND d.model_id LIKE 'claude-%'").fetchall()
        for r in rows:
            try:
                u = json.loads(r["raw"]).get("usage")
            except (ValueError, AttributeError):
                continue
            if not u:
                continue
            t = tokens(u)
            n += db.save_usage(conn, {"created_at": r["created_at"], "model_id": r["model_id"], "purpose": "decision",
                                      "ref": f"decision:{r['id']}", "alert_id": r["alert_id"],
                                      "input_tokens": t["input_tokens"], "output_tokens": t["output_tokens"],
                                      "cache_write_tokens": t["cache_write_5m"] + t["cache_write_1h"],
                                      "cache_read_tokens": t["cache_read_tokens"], "cost_usd": cost(r["model_id"], t),
                                      "seconds": r["seconds"]})
    return n


def _since(days: int | None = None, month: str | None = None) -> tuple[str, str | None]:
    if month:
        y, m = map(int, month.split("-"))
        start = datetime(y, m, 1, tzinfo=timezone.utc)
        end = datetime(y + (m == 12), m % 12 + 1, 1, tzinfo=timezone.utc)
        return start.isoformat(timespec="seconds"), end.isoformat(timespec="seconds")
    if days:
        return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds"), None
    return "0000", None


def totals(days: int | None = None, month: str | None = None) -> dict:
    """Totals overall and by purpose for a window (default: everything)."""
    start, end = _since(days, month)
    with db.connect() as conn:
        rows = [dict(r) for r in db.usage_since(conn, start) if end is None or r["created_at"] < end]
    out = {"calls": len(rows), "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "cache_write_tokens": 0,
           "cache_read_tokens": 0, "by_purpose": {}, "agent_runs": len({r["ref"].split(":")[1] for r in rows
                                                                       if r["purpose"] == "agent" and r["ref"]})}
    for r in rows:
        for k in ("cost_usd", "input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens"):
            out[k] += r[k]
        p = out["by_purpose"].setdefault(r["purpose"], {"calls": 0, "cost_usd": 0.0, "input_tokens": 0,
                                                         "output_tokens": 0})
        p["calls"] += 1
        p["cost_usd"] += r["cost_usd"]
        p["input_tokens"] += r["input_tokens"] + r["cache_write_tokens"] + r["cache_read_tokens"]
        p["output_tokens"] += r["output_tokens"]
    return out


def month_to_date_usd(now: datetime | None = None) -> float:
    now = now or datetime.now(timezone.utc)
    return totals(month=f"{now:%Y-%m}")["cost_usd"]


def summary_line(days: int | None = 7, month: str | None = None) -> str:
    """One plain sentence for the weekly review / monthly recap."""
    t = totals(days=days, month=month)
    mtd = month_to_date_usd()
    window = f"in {month}" if month else f"in the last {days} days"
    if not t["calls"]:
        return f"Paid AI use {window}: none. Month to date: ${mtd:,.2f}."
    agent = t["by_purpose"].get("agent", {})
    extra = f", including {t['agent_runs']} deeper review{'s' if t['agent_runs'] != 1 else ''} (${agent['cost_usd']:,.2f})" \
        if agent else ""
    return (f"Paid AI use {window}: {t['calls']} call{'s' if t['calls'] != 1 else ''}, "
            f"{(t['input_tokens'] + t['cache_write_tokens'] + t['cache_read_tokens']) / 1000:,.0f}K tokens in, "
            f"{t['output_tokens'] / 1000:,.0f}K out, ${t['cost_usd']:,.2f}{extra}. Month to date: ${mtd:,.2f}.")
