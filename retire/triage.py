"""News triage: given a flagged move and the recent news, decide what (if anything) explains it.

Three readers, best first: the news agent, which opens articles (newsagent.py, config triage.agent), the hosted model on
headlines only (triage.hosted), and the local model on headlines only. Each takes over if the one before it fails."""
from __future__ import annotations

import json
import logging
import re
from typing import Literal

from pydantic import BaseModel, Field

from . import llm, llmlog, news, newsagent, owners
from .detector import Move, is_big

log = logging.getLogger(__name__)
FIGURE_RE = re.compile(r"[$%]|\d+\.\d+|\d+\s*percent", re.I)

Catalyst = Literal[
    "earnings", "guidance", "analyst_rating", "m_and_a", "legal_regulatory", "product",
    "management_change", "capital_markets", "macro_or_sector", "no_clear_news", "other",
]

# Event tags (tier 2). Tags in config escalation.escalate_on_tags send the alert to Opus.
EventTag = Literal[
    "earnings_beat", "earnings_miss", "guidance_raise", "guidance_cut", "upgrade", "downgrade",
    "lawsuit_or_regulator", "accounting_problem", "deal_or_merger", "exec_change", "layoffs_or_restructuring",
    "stock_offering_or_buyback", "product_news", "sector_or_macro", "rumor_or_speculation", "no_news",
]


class Triage(BaseModel):
    catalyst_type: Catalyst
    company_specific: bool = Field(description="True if the move is driven by news about this company itself")
    confidence: Literal["low", "medium", "high"]
    headline: str = Field(description="What happened, max 12 words, no numbers")
    summary: str = Field(description="2-3 plain-English sentences for a non-expert. No price or percentage figures.")
    source_ids: list[int] = Field(description="ids of the news items that support the summary (max 3)")
    event_tags: list[EventTag] = Field(default_factory=list,
                                       description="1-3 tags for what happened, from the allowed list")
    explains_move: bool = Field(default=True, description="True if the news plausibly explains a move this size")


def system_prompt(p: dict | None = None) -> str:
    return f"""You are a careful financial news analyst helping {owners.who(p)} understand why one of their \
stocks moved sharply today. You are given the move (already computed) and a numbered list of recent \
headlines and SEC filings.

Decide what most likely caused the move:
- company_specific = true when the news is about this company (earnings, guidance, deal, lawsuit, product, \
executive change, analyst up/downgrade, stock offering).
- Use catalyst_type "macro_or_sector" only if the news shows the move is about the economy or the whole \
industry rather than this company.
- Use "no_clear_news" when nothing in the list plausibly explains a move this size. Never invent a cause.

Also tag the event (event_tags, 1-3 from the allowed list; "no_news" if nothing fits) and say whether the \
news really explains a move this size (explains_move). Tag what the items say, e.g. "earnings_miss" only if \
results or outlook fell short of expectations; when in doubt, prefer the milder tag.

Rules:
- Only use facts present in the provided items. Cite them with source_ids.
- Do not include any numbers (prices, percentages, dollar amounts) in headline or summary; the email adds \
verified figures separately.
- Plain, calm language. No advice about buying or selling."""


def _prompt(move: Move, name: str, items: list[news.Item]) -> str:
    direction = "up" if move.raw_pct > 0 else "down"
    listing = "\n".join(
        f"[{i}] ({it.kind}, {it.source}, {it.published[:16]}) {it.title}" + (f" | {it.summary}" if it.summary else "")
        for i, it in enumerate(items)
    ) or "(no news items found)"
    return (
        f"Company: {name} ({move.ticker})\n"
        f"Today the stock is {direction} {abs(move.raw_pct):.1f}%. Its sector benchmark {move.benchmark} "
        f"moved {move.benchmark_pct:+.1f}%, so roughly {move.abnormal_pct:+.1f}% of the move is not explained "
        f"by the sector ({abs(move.z):.1f}x its typical daily variation).\n\n"
        f"Recent items:\n{listing}"
    )


def _check(items: list[news.Item]):
    def check(t: Triage) -> str | None:
        bad = [i for i in t.source_ids if i < 0 or i >= len(items)]
        if bad:
            return f"source_ids {bad} do not exist; valid ids are 0..{len(items) - 1}."
        if FIGURE_RE.search(t.headline + " " + t.summary):
            return "headline/summary must not contain prices, percentages or dollar amounts."
        if re.search(r"\[\s*\d", t.summary):
            return "do not put [n] citations in the summary text; use source_ids for citations."
        if t.catalyst_type == "macro_or_sector" and t.company_specific:
            return "catalyst_type macro_or_sector contradicts company_specific=true; pick the one the news supports."
        if t.catalyst_type not in ("macro_or_sector", "no_clear_news", "other") and not t.company_specific:
            return f"catalyst_type {t.catalyst_type} is company news, so company_specific should be true."
        if len(t.event_tags) > 3:
            return "use at most 3 event_tags."
        if t.catalyst_type != "no_clear_news" and not t.source_ids:
            return "cite at least one source_id supporting the cause, or use no_clear_news."
        return None
    return check


def triage(move: Move, name: str, llm_cfg: dict, triage_cfg: dict, as_of=None, closes=None) -> dict:
    """Returns a dict ready for the email template and the alert log. Never raises.
    With triage_cfg["agent"] and ["hosted"] set, the news agent opens articles first. If it fails, the hosted model reads
    the headlines, and if that fails (or isn't set), the local one does. `closes` lets the agent look up past moves.
    `run_ref` in the result labels this read's calls in the model-call log; `steps` and `agent_error` are for tracing.py.
    `as_of` (a past datetime) triages with only the news that was out by then (evalset.add_news)."""
    agent_cfg = triage_cfg.get("agent") if triage_cfg.get("hosted") else None
    ref, steps, agent_error = newsagent.new_ref(move.ticker), [], None
    use_agent = bool(agent_cfg and agent_cfg.get("enabled", True))
    if use_agent:
        limit = agent_cfg.get("max_headlines", newsagent.DEFAULTS["max_headlines"])
        items = news.gather(move.ticker, name, triage_cfg["news_lookback_days"], limit, as_of=as_of)[:limit]
        try:
            t, desk = newsagent.run(move, name, items, triage_cfg["hosted"], agent_cfg, closes=closes, now=as_of,
                                    ref=ref, steps=steps)
            return {"items": [it.to_dict() for it in items], "llm": t, "error": None,
                    "sources": [items[i].to_dict() for i in t["source_ids"]],
                    "articles": {str(i): a.to_dict() for i, a in desk.read.items()}, "run_ref": ref, "steps": steps,
                    "agent_error": None}
        except Exception as exc:  # noqa: BLE001  (an alert never waits on the agent)
            log.warning("news agent failed for %s, reading headlines only: %s", move.ticker, exc)
            agent_error = f"{type(exc).__name__}: {exc}"[:1000]
        items = items[: triage_cfg["max_headlines"]]
    else:
        items = news.gather(move.ticker, name, triage_cfg["news_lookback_days"], triage_cfg["max_headlines"], as_of=as_of)
    result: dict = {"items": [it.to_dict() for it in items], "llm": None, "error": None, "run_ref": ref, "steps": steps,
                    "agent_error": agent_error}
    try:
        with llmlog.context(ref=f"{ref}:headlines"):
            t, meta = _read(move, name, items, llm_cfg, triage_cfg.get("hosted"))
        result["llm"] = t.model_dump() | {"meta": meta} | ({"basis": "headlines"} if use_agent else {})
        result["sources"] = [items[i].to_dict() for i in t.source_ids[:3]]
    except llm.LLMError as exc:
        log.error("triage failed for %s: %s", move.ticker, exc)
        result["error"] = str(exc)
        result["sources"] = [it.to_dict() for it in items[:5]]
    return result


def _read(move: Move, name: str, items: list[news.Item], llm_cfg: dict, hosted_cfg: dict | None) -> tuple[Triage, dict]:
    prompt, check = _prompt(move, name, items), _check(items)
    if hosted_cfg:
        try:   # the hosted prompt says "an investor": nothing about the owners leaves the Mac in this step
            return llm.hosted(hosted_cfg, system_prompt({"who": "an investor"}), prompt, Triage, check=check,
                              purpose="triage", ticker=move.ticker)
        except llm.LLMError as exc:
            log.warning("hosted news reader failed for %s, using the local model: %s", move.ticker, exc)
    return llm.structured(llm_cfg, system_prompt(), prompt, Triage, check=check, purpose="triage", ticker=move.ticker)


def called_sector_news(result: dict, triage_cfg: dict) -> bool:
    """The news reader is confident that the move is sector or market news, not news about the company."""
    t = result.get("llm")
    return bool(
        t and t["catalyst_type"] == "macro_or_sector" and not t["company_specific"]
        and t["confidence"] in triage_cfg.get("suppress_macro_with_confidence", [])
    )


def should_suppress(result: dict, settings, move: Move) -> bool:
    """Hold the alert back: only a rise under detector.big_move_pct that the reader calls sector news. Falls and big moves
    are always emailed, so a wrong label can't hide them."""
    small_rise = move.raw_pct > 0 and not is_big(move.raw_pct, settings.detector.get("big_move_pct"))
    return small_rise and called_sector_news(result, settings.triage)


if __name__ == "__main__":  # quick manual test: python -m retire.triage
    print(json.dumps(Triage.model_json_schema(), indent=2))
