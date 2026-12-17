"""Monthly recap agent: code computes the facts, Gemma writes the plain-English narrative."""
from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from . import fmt, llm, owners

log = logging.getLogger(__name__)


class Narrative(BaseModel):
    paragraphs: list[str] = Field(description="2-3 short paragraphs, plain English")
    watch_items: list[str] = Field(description="0-3 short bullet points worth keeping an eye on")


def system_prompt(p: dict | None = None) -> str:
    return f"""You write a short monthly letter to {owners.who(p)} about {owners.portfolio(p, whose="their")}. {owners.stage(p)} \
They are smart \
but not finance professionals, and they do not want to log in to their broker.

Write 2-3 short paragraphs (under 250 words total):
1. How the month went overall and versus the market benchmarks.
2. What drove it: the biggest winners and losers, and any news alerts that happened during the month.
3. Something worth noticing about the portfolio's shape (for example concentration, or positions far from cost).

Then 0-3 "watch items": factual, short things to keep an eye on.

Hard rules:
- Use ONLY numbers that appear in the FACTS, written exactly as shown. Do not calculate new numbers.
- Describe; never recommend buying, selling, or rebalancing. You are not a financial advisor.
- Calm, warm, and direct. No hype, no jargon, no emojis."""


def facts_text(stats: dict, alerts: list[dict]) -> str:
    lines = [
        f"Month: {stats['month_name']} {stats['year']} (through {stats['end_date']})",
        f"Portfolio value: {fmt.money(stats['total_start'])} -> {fmt.money(stats['total_end'])} "
        f"({fmt.signed_money(stats['month_change'])}, {fmt.pct(stats['month_pct'])} for the month)",
        f"Portfolio year to date: {fmt.pct(stats['ytd_pct'])}",
        f"Total gain/loss vs. what was paid: {fmt.signed_money(stats['unrealized'])} ({fmt.pct(stats['unrealized_pct'])})",
    ]
    for b, v in stats["benchmarks"].items():
        lines.append(f"Benchmark {b}: {fmt.pct(v['month_pct'])} for the month, {fmt.pct(v['ytd_pct'])} year to date")
    for a in stats["accounts"].values():
        lines.append(f"{a['owner']}'s account: {fmt.money(a['value_end'])} ({fmt.pct(a['month_pct'])} for the month)")
    lines.append(f"Largest two positions ({' and '.join(stats['top2'])}) are {stats['top2_weight']:.0f}% of the portfolio")
    lines.append("Holdings (sorted best to worst this month):")
    for h in stats["holdings"]:
        lines.append(
            f"- {h['name']} ({h['ticker']}): {fmt.pct(h['month_pct'])} month, {fmt.pct(h['ytd_pct'])} YTD, "
            f"{h['weight']:.0f}% of portfolio, {fmt.pct(h['unrealized_pct'])} vs. cost"
        )
    if alerts:
        lines.append("News alerts during the month:")
        for a in alerts:
            lines.append(f"- {a['date']} {a['ticker']} {fmt.pct(a['raw_pct'])}: {a.get('headline') or 'no clear news found'}")
    else:
        lines.append("News alerts during the month: none")
    return "\n".join(lines)


def _number_check(facts: str):
    allowed = fmt.numbers_in(facts)

    def check(n: Narrative) -> str | None:
        text = " ".join(n.paragraphs + n.watch_items)
        invented = sorted(
            x for x in fmt.numbers_in(text) - allowed
            if not (x.isdigit() and (int(x) <= 31 or 1990 <= int(x) <= 2100))  # days, counts, years
        )
        if invented:
            return f"these numbers are not in the FACTS: {', '.join(invented)}. Use only numbers from the FACTS."
        if not 1 <= len(n.paragraphs) <= 4:
            return "write 2-3 paragraphs."
        return None
    return check


def write_narrative(stats: dict, alerts: list[dict], llm_cfg: dict) -> tuple[Narrative | None, str | None]:
    facts = facts_text(stats, alerts)
    try:
        n, meta = llm.structured(llm_cfg, system_prompt(), f"FACTS:\n{facts}", Narrative, check=_number_check(facts), purpose="recap")
        log.info("recap narrative written by %s", meta)
        return n, None
    except llm.LLMError as exc:
        log.error("recap narrative failed: %s", exc)
        return None, str(exc)


def subject(stats: dict) -> str:
    spy = stats["benchmarks"].get("SPY")
    vs = f" vs S&P 500 {fmt.pct(spy['month_pct'])}" if spy else ""
    return f"{stats['month_name']} recap: portfolio {fmt.pct(stats['month_pct'])}{vs}"
