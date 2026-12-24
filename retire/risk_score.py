"""Email when all 3 risk-on/risk-off indicators (breadth.py's risk_appetite_composite) turn on, and when the score
drops back below 3. Information only: the monthly rule (regime.py) sets how much stock to hold.

Run by `retire tick` on trading days after the breadth build. Each evaluation compares the score with the last one
stored (runs kind "risk_score_state"), so each change is emailed once, also when the Mac slept through the day it
happened. Until today's S&P 500 breadth is out the job returns 'partial' and the next tick looks again. With an
indicator missing or its data stale it judges nothing, keeps the last state and reports the problem once that day.
"""
from __future__ import annotations

import json
from datetime import date, datetime

from . import breadth, db, notify
from .config import Settings
from .market import nyse_open

STATE = "risk_score_state"
NAMES = {"high_low_index": "New highs vs. new lows", "credit_spread_momentum": "Credit spreads",
         "vix_term_structure": "VIX curve"}


def _last(conn) -> dict | None:
    row = conn.execute("SELECT detail FROM runs WHERE kind = ? AND status = 'ok' ORDER BY id DESC LIMIT 1",
                       (STATE,)).fetchone()
    return json.loads(row["detail"]) if row else None


def run(settings: Settings, *, today: date | None = None, dry_run: bool = False) -> dict:
    today = today or datetime.now(settings.tz).date()
    refreshed = breadth.refresh(settings) if breadth.cfg(settings)["enabled"] else None
    data = breadth.load(settings)
    out = breadth.market_regime(data, 0, today, refreshed)
    comp, fresh = out["risk_appetite_composite"], out["data_freshness"]
    votes = comp["indicators"]
    if fresh["data_stale"] or any(v["state"] is None for v in votes.values()):
        return {"status": "ok", "errors": ["The 3-signal alert could not be checked: data is missing or too old. "
                f"Trading days behind: {fresh['trading_days_behind_by_source']}; "
                f"missing: {fresh.get('sources_missing', [])}."]}

    level = comp["level"]
    state = {"level": level, "indicators": {k: {"state": v["state"], "data_as_of": v["data_as_of"]}
                                            for k, v in votes.items()}}
    with db.connect() as conn:
        prev = _last(conn)
    summary: dict = {"status": "ok", "level": level, "previous": prev and prev["level"]}
    all_on, was_on = level == 3, bool(prev) and prev["level"] == 3
    if all_on != was_on:
        subject = ("All 3 market signals are on" if all_on else
                   f"Market signals dropped back to {level} of 3")
        html = notify.render("risk_score.html", level=level, all_on=all_on, votes=votes, names=NAMES,
                             when=datetime.now(settings.tz).strftime("%Y-%m-%d %H:%M"), settings=settings)
        summary["result"] = notify.deliver(subject, html, kind="risk-score", dry_run=dry_run)
    if state != prev and not dry_run:
        with db.connect() as conn:
            db.record_run(conn, STATE, str(today), "ok", json.dumps(state))
    if nyse_open(today) and votes["high_low_index"]["data_as_of"] != str(today):
        summary |= {"status": "partial", "waiting_for": str(today)}   # today's breadth isn't out: look again next tick
    return summary
