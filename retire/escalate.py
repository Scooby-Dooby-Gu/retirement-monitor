"""Tier 2 -> tier 3: decide in code whether an alert or the weekly review goes to Opus.

Code makes the call from fixed rules, so the news reader can't talk its way out of an escalation:
  - a big move: at least `big_move_multiple` x the alert threshold (default 2 x 4% = 8%)
  - a serious news event tagged by the news reader (earnings miss, guidance cut, downgrade, lawsuit, ...)
  - the news reader unsure: no summary, low confidence, no clear news, or it says the news doesn't explain the move
  - portfolio limits (weekly review): 1-day VaR, one holding's weight, one sector's weight
Budget caps (monthly dollars, runs per day) can stop an escalation; that is logged and shown in the email.
"""
from __future__ import annotations

import math

from datetime import datetime, timezone

from . import db, usage

DEFAULTS = {
    "enabled": True,
    "every_alert": False,          # True: every move alert that is emailed gets the agent, reasons or not
    "big_move_multiple": 2.0,
    "escalate_on_tags": ["earnings_miss", "guidance_cut", "downgrade", "lawsuit_or_regulator", "accounting_problem",
                         "deal_or_merger", "exec_change", "stock_offering_or_buyback"],
    "escalate_when_unsure": True,
    "max_var_1d_pct": 4.0,
    "max_holding_weight_pct": 35.0,
    "max_sector_weight_pct": 45.0,
    "var_jump_pct": 50.0,
    "monthly_budget_usd": 25.0,
    "max_agent_runs_per_day": 3,
}

SECTOR_NAMES = {"IGV": "software", "XLC": "communication services", "XLB": "materials", "XRT": "retail",
                "XLK": "technology", "XLF": "financials", "XLE": "energy", "XLV": "health care", "XLY": "consumer",
                "XLI": "industrials", "XLP": "consumer staples", "XLU": "utilities", "SPY": "broad market"}


def cfg(settings) -> dict:
    return DEFAULTS | (settings.raw.get("escalation") or {})


def alert_reasons(settings, move, triage_result: dict, position: dict | None) -> list[str]:
    """Plain-English reasons to send this alert to the agent. Empty list = the news summary is enough."""
    c = cfg(settings)
    if not c["enabled"]:
        return []
    reasons = []
    big = c["big_move_multiple"] * settings.detector["min_abs_move_pct"]
    if abs(move.raw_pct) >= big:
        reasons.append(f"big move: {move.raw_pct:+.1f}% (escalates at {big:.0f}% or more)")
    t = (triage_result or {}).get("llm")
    if t is None:
        if c["escalate_when_unsure"]:
            reasons.append("The news reader couldn't summarise the news")
    else:
        serious = [x for x in t.get("event_tags") or [] if x in c["escalate_on_tags"]]
        if serious:
            reasons.append("news event: " + ", ".join(x.replace("_", " ") for x in serious))
        if c["escalate_when_unsure"]:
            if t.get("confidence") == "low":
                reasons.append("The news reader has low confidence in the cause")
            elif t.get("catalyst_type") == "no_clear_news":
                reasons.append("no clear news explains the move")
            elif t.get("explains_move") is False:
                reasons.append("The news reader says the news doesn't explain a move this size")
    if position and position.get("weight", 0) >= c["max_holding_weight_pct"]:
        reasons.append(f"{move.ticker} is {position['weight']:.0f}% of the portfolio "
                       f"(limit {c['max_holding_weight_pct']:.0f}%)")
    if not reasons and c["every_alert"]:
        reasons.append("every move alert gets a review")
    return reasons


def sector_weights(settings, risk: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for h in risk["holdings"]:
        name = SECTOR_NAMES.get(h["sector"], h["sector"])
        out[name] = out.get(name, 0.0) + h["weight"]
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def missing_figures(risk: dict) -> list[str]:
    """Risk figures that couldn't be computed (NaN: too little price history, a missing price).
    A NaN never crosses a limit, so without this check missing data would read as "within limits"."""
    out = []
    if not _finite(risk["portfolio"].get("var_1d_pct")):
        out.append("portfolio 1-day VaR")
    out += [f"{h['ticker']} weight" for h in risk["holdings"] if not _finite(h.get("weight"))]
    return out


def portfolio_reasons(settings, risk: dict, prev: dict | None = None) -> tuple[list[str], list[str]]:
    """(reasons to escalate, softer flags for the email) from this week's risk numbers and last week's."""
    c = cfg(settings)
    p = risk["portfolio"]
    reasons, flags = [], []
    missing = missing_figures(risk)
    if missing:
        flags.append("Couldn't compute " + ", ".join(missing) + " (missing or too little price history), "
                     "so those limits were not checked")
    if p["var_1d_pct"] > c["max_var_1d_pct"]:
        reasons.append(f"1-day VaR {p['var_1d_pct']:.1f}% is above the {c['max_var_1d_pct']:.1f}% limit")
    for h in risk["holdings"]:
        if h["weight"] > c["max_holding_weight_pct"]:
            reasons.append(f"{h['ticker']} is {h['weight']:.0f}% of the portfolio "
                           f"(limit {c['max_holding_weight_pct']:.0f}%)")
    for name, w in sector_weights(settings, risk).items():
        if w > c["max_sector_weight_pct"]:
            reasons.append(f"{name} stocks are {w:.0f}% of the portfolio (limit {c['max_sector_weight_pct']:.0f}%)")
    if prev:
        pv = prev["portfolio"]["var_1d_pct"]
        if _finite(pv) and pv and _finite(p["var_1d_pct"]) and (p["var_1d_pct"] / pv - 1) * 100 >= c["var_jump_pct"]:
            flags.append(f"1-day VaR jumped from {pv:.1f}% to {p['var_1d_pct']:.1f}% in a week")
    if not c["enabled"]:
        return [], flags + reasons
    return reasons, flags


def budget_block(settings, now: datetime | None = None) -> str | None:
    """None if Opus may run now; otherwise why not (monthly budget or daily run cap reached)."""
    c = cfg(settings)
    now = now or datetime.now(timezone.utc)
    spent = usage.month_to_date_usd(now)
    if c["monthly_budget_usd"] is not None and spent >= c["monthly_budget_usd"]:
        return f"monthly AI budget reached (${spent:,.2f} of ${c['monthly_budget_usd']:,.2f})"
    with db.connect() as conn:
        runs = conn.execute("SELECT COUNT(*) FROM escalations WHERE status IN ('ran', 'failed') AND created_at >= ?",
                            (now.strftime("%Y-%m-%dT00:00:00"),)).fetchone()[0]
    if runs >= c["max_agent_runs_per_day"]:
        return f"daily cap of {c['max_agent_runs_per_day']} agent reviews reached"
    return None
