"""What the paid model calls cost, for the monthly budget and the one-line summaries in emails.

A read-only view of the model-call log (llmlog.py, data/llm_log), which records and prices every call to every
provider. Paid calls are everything except the local model. Purposes: decision = the one-shot SELL/HOLD calls,
agent = an escalated investigation (one call per turn), lesson = the learning-loop notes, leadwatch* = the
Discord watcher, and so on.
"""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone

from . import llmlog

PAID = "provider != 'local'"


def totals(days: int | None = None, month: str | None = None) -> dict:
    """Totals overall and by purpose for a window (default: everything)."""
    start, end = llmlog.window(days, month)
    with contextlib.closing(llmlog.connect()) as conn:
        rows = conn.execute(
            "SELECT purpose, ref, COALESCE(cost_usd, 0) cost_usd, COALESCE(input_tokens, 0) input_tokens,"
            " COALESCE(output_tokens, 0) output_tokens, COALESCE(cache_write_tokens, 0) cache_write_tokens,"
            f" COALESCE(cached_tokens, 0) cache_read_tokens FROM llm_calls WHERE {PAID}"
            " AND created_at >= ? AND created_at < ?", (start, end)).fetchall()
    out = {"calls": len(rows), "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "cache_write_tokens": 0,
           "cache_read_tokens": 0, "by_purpose": {},
           "agent_runs": len({r["ref"].split(":turn")[0] for r in rows if r["purpose"] == "agent" and r["ref"]})}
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


def by_month() -> list[dict]:
    with contextlib.closing(llmlog.connect()) as conn:
        rows = conn.execute(f"SELECT substr(created_at, 1, 7) m, COUNT(*) n, SUM(COALESCE(cost_usd, 0)) c"
                            f" FROM llm_calls WHERE {PAID} GROUP BY m ORDER BY m").fetchall()
    return [dict(r) for r in rows]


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
