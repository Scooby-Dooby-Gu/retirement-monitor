"""Weekly whole-portfolio review (tier 1 + 2, escalating to tier 3 when a limit is crossed).

Code computes the risk numbers for this week and the week before: volatility, beta, 1-day VaR and expected
shortfall, drawdown, each holding's weight and share of portfolio risk, sector weights. Gemma writes a short
plain-English note about what changed (it may only quote numbers from the facts). Fixed limits in config.yaml
decide whether Opus is asked to review the portfolio and draft a plan. The email also carries a line on Opus
API usage and cost.
"""
from __future__ import annotations

import logging

import pandas as pd
from pydantic import BaseModel, Field

from . import analytics, escalate, fmt, llm, usage

log = logging.getLogger(__name__)


class WeeklyNote(BaseModel):
    summary: str = Field(description="2 to 4 plain sentences on how risk changed this week and why")
    flags: list[str] = Field(description="0 to 3 short things worth watching")


SYSTEM = """You write a short weekly risk note for a couple about their long-term growth portfolio of stocks, held in IRAs. \
They are about 30 years from retirement. They are smart \
but not finance professionals. The numbers were computed for you; explain what changed this week and what \
stands out (concentration, a holding whose risk grew, a sector that dominates).

Rules:
- Use ONLY numbers that appear in the FACTS, written exactly as shown. Do not calculate new numbers.
- Explain terms simply (VaR: a bad-day loss that is only exceeded about one day in twenty).
- Describe; never recommend buying or selling. Calm and direct, under 120 words."""


def _pct(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.1f}%"


def compute(settings, closes: pd.DataFrame) -> dict:
    """This week's and last week's risk numbers, plus the limits. All math, no AI."""
    closes = closes.sort_index()
    now = analytics.risk_report(settings, closes)
    idx = closes.index[closes.index <= pd.Timestamp(now["as_of"])]
    prev = analytics.risk_report(settings, closes, as_of=idx[-6].strftime("%Y-%m-%d")) if len(idx) > 6 else None
    reasons, flags = escalate.portfolio_reasons(settings, now, prev)
    p, pp = now["portfolio"], (prev or {}).get("portfolio") or {}
    last, wk = closes.ffill().iloc[-1], closes.ffill().loc[:idx[-6]].iloc[-1] if len(idx) > 6 else None
    prev_h = {h["ticker"]: h for h in (prev or {}).get("holdings", [])}
    holdings = []
    for h in now["holdings"]:
        ph = prev_h.get(h["ticker"], {})
        holdings.append({
            "ticker": h["ticker"], "name": settings.name(h["ticker"]), "value": h["value"], "weight": h["weight"],
            "week_pct": (last[h["ticker"]] / wk[h["ticker"]] - 1) * 100 if wk is not None else None,
            "vol_60d": h["vol_60d_ann"], "beta": h["beta_spy"], "var": h["var_1d_pct"], "risk": h["risk_contrib_pct"],
            "risk_prev": ph.get("risk_contrib_pct"), "weight_prev": ph.get("weight"),
        })
    c = escalate.cfg(settings)
    facts = {
        "as_of": now["as_of"],
        "portfolio_value": fmt.money(p["value"]),
        "volatility_per_year": _pct(p["vol_ann"]), "volatility_last_week": _pct(pp.get("vol_ann")),
        "beta_to_sp500": f"{p['beta_spy']:.2f}",
        "var_1d_95": f"{_pct(p['var_1d_pct'])} ({fmt.money(p['var_1d_usd'])})",
        "var_1d_95_last_week": _pct(pp.get("var_1d_pct")),
        "expected_shortfall_1d": f"{_pct(p['cvar_1d_pct'])} ({fmt.money(p['cvar_1d_usd'])})",
        "max_drawdown_1y": _pct(p["max_drawdown_pct"]),
        "sector_weights": {k: _pct(v) for k, v in escalate.sector_weights(settings, now).items()},
        "holdings": [{"ticker": h["ticker"], "weight": _pct(h["weight"]), "week": fmt.pct(h["week_pct"]) if h["week_pct"] is not None else "n/a",
                      "share_of_risk": _pct(h["risk"]), "share_of_risk_last_week": _pct(h["risk_prev"]),
                      "volatility_60d": _pct(h["vol_60d"])} for h in holdings],
        "limits": {"var_1d": _pct(c["max_var_1d_pct"]), "one_holding": _pct(c["max_holding_weight_pct"]),
                   "one_sector": _pct(c["max_sector_weight_pct"])},
        "limits_crossed": reasons or "none",
    }
    return {"risk": now, "prev": prev, "holdings": holdings, "facts": facts, "reasons": reasons, "flags": flags,
            "missing": escalate.missing_figures(now)}


def facts_text(facts: dict) -> str:
    lines = []
    for k, v in facts.items():
        if k == "holdings":
            lines.append("holdings:")
            lines += [f"- {h['ticker']}: weight {h['weight']}, this week {h['week']}, share of portfolio risk "
                      f"{h['share_of_risk']} (last week {h['share_of_risk_last_week']}), 60-day volatility "
                      f"{h['volatility_60d']}" for h in v]
        elif isinstance(v, dict):
            lines.append(f"{k}: " + ", ".join(f"{a} {b}" for a, b in v.items()))
        else:
            lines.append(f"{k}: {v if not isinstance(v, list) else '; '.join(v)}")
    return "\n".join(lines)


def _check(facts: str):
    allowed = fmt.numbers_in(facts)

    def check(n: WeeklyNote) -> str | None:
        text = " ".join([n.summary] + n.flags)
        invented = sorted(x for x in fmt.numbers_in(text) - allowed if not (x.isdigit() and int(x) <= 31))
        if invented:
            return f"these numbers are not in the FACTS: {', '.join(invented)}. Use only numbers from the FACTS."
        if len(n.flags) > 3:
            return "at most 3 flags."
        return None
    return check


def write_note(review: dict, llm_cfg: dict) -> tuple[WeeklyNote | None, str | None]:
    facts = facts_text(review["facts"])
    try:
        note, meta = llm.structured(llm_cfg, SYSTEM, f"FACTS:\n{facts}", WeeklyNote, check=_check(facts), purpose="review")
        log.info("weekly note written by %s", meta)
        return note, None
    except llm.LLMError as exc:
        log.error("weekly note failed: %s", exc)
        return None, str(exc)


def usage_line() -> str:
    return usage.summary_line(days=7)
