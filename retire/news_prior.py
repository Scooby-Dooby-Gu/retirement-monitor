"""News vs no-news base rate: a simple starting lean for the 20-day SELL/HOLD call, computed in code.

Research on large one-day moves finds that, over the following month, moves that come with real company news
tend to keep going (drift), while moves with no identifiable news tend to partly reverse:
  - Chan (2003), "Stock price reaction to news and no-news", Journal of Financial Economics 70(2)
  - Savor (2012), "Stock returns after major price shocks: the impact of information", JFE 106(3)
  - related: post-earnings-announcement drift, Bernard & Thomas (1989)
The effects are small and noisy for single stocks, so the lean is deliberately weak (p_lower 0.55 or 0.45).

Gemma's triage already says whether the news explains the move, so the rule is:
  drop  + company news  -> SELL lean (p_lower 0.55)     drop  + no news -> HOLD lean (0.45)
  jump  + company news  -> HOLD lean (0.45)             jump  + no news -> SELL lean (0.55)
  sector/macro news, low-confidence triage or no triage -> no lean (not logged)

It is shown to Opus in the escalation brief as a weak prior, and logged in the decisions table as model
`news_prior` so the learning loop scores it at 5 and 20 days next to Opus and Jev (`retire learn --show`).
"""
from __future__ import annotations

import json
import logging

from . import db

log = logging.getLogger(__name__)

MODEL = "news_prior"
LEAN = 0.05            # distance from 0.5: a weak prior, not a forecast


def classify(t: dict | None) -> str | None:
    """'news', 'no_news', or None (macro/sector, unsure, or no triage) from Gemma's triage result."""
    if not t:
        return None
    cat = t.get("catalyst_type")
    if cat == "no_clear_news" or t.get("explains_move") is False:
        return "no_news"
    if cat in (None, "macro_or_sector") or t.get("confidence") == "low" or t.get("company_specific") is False:
        return None
    return "news"


def prior(raw_pct: float, t: dict | None) -> dict | None:
    """{kind, decision, p_sell, reasoning} for one alert, or None when the rule has no lean."""
    kind = classify(t)
    if kind is None or not raw_pct:
        return None
    drop = raw_pct < 0
    continues = kind == "news"                      # news: drift on; no news: partial reversal
    p_lower = 0.5 + LEAN if (drop == continues) else 0.5 - LEAN
    move = "drop" if drop else "jump"
    if continues:
        why = (f"A {move} with real company news has tended to keep going over the next month (Chan 2003; "
               f"Savor 2012), so the lean is {'lower' if drop else 'higher'}.")
    else:
        why = (f"A {move} with no clear news has tended to partly reverse over the next month (Chan 2003; "
               f"Savor 2012), so the lean is {'higher' if drop else 'lower'}.")
    return {"kind": kind, "decision": "SELL" if p_lower >= 0.5 else "HOLD", "p_sell": p_lower, "reasoning": why}


def brief_line(p: dict | None) -> str:
    """One paragraph for Opus's escalation brief."""
    if p is None:
        return ("News base rate (computed in code): no lean. The news is sector/macro, unclear, or the "
                "triage was unsure.")
    label = "company news explains it" if p["kind"] == "news" else "no clear news explains it"
    return (f"News base rate (computed in code; a weak prior from research, not a verdict): {label}. "
            f"{p['reasoning']} Rule's probability the stock is lower in 20 trading days: {p['p_sell']:.2f}. "
            "Depart from it when the evidence is specific.")


def _triage_llm(triage_json) -> dict | None:
    if not triage_json:
        return None
    tri = json.loads(triage_json) if isinstance(triage_json, str) else triage_json
    return (tri or {}).get("llm")


def record(conn, alert_id: int, raw_pct: float, triage_json, mode: str = "live") -> dict | None:
    """Log the rule's call for one alert as a decisions row (model `news_prior`). Returns the prior or None."""
    p = prior(raw_pct, _triage_llm(triage_json))
    if p is not None:
        db.save_decision(conn, {"alert_id": alert_id, "model": MODEL, "model_id": "rule", "decision": p["decision"],
                                "p_sell": p["p_sell"], "reasoning": p["reasoning"], "mode": mode,
                                "prompt": f"[rule] {p['kind']}", "seconds": 0.0})
    return p


def backfill() -> int:
    """Add the rule's call to every past alert that has triage but no news_prior row yet. Returns rows added."""
    n = 0
    with db.connect() as conn:
        rows = conn.execute("SELECT id, raw_pct, triage FROM alerts WHERE triage IS NOT NULL AND id NOT IN"
                            " (SELECT alert_id FROM decisions WHERE model = ?)", (MODEL,)).fetchall()
        for r in rows:
            try:
                if record(conn, r["id"], r["raw_pct"], r["triage"], mode="backfill"):
                    n += 1
            except Exception:  # noqa: BLE001
                log.exception("news_prior backfill for alert %s failed", r["id"])
    return n
