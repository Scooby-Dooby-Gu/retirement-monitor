"""Learning loop: score every SELL/HOLD call at 5 and 20 trading days (and, if config learning.notes, have Opus
write short notes on them: raw material only, never shown to the agent; see lessons.py for the gated lessons).

Scoring is code: the stock's return from the alert day's close to the close 5 or 20 trading days later.
SELL is right if the stock was lower, HOLD if it wasn't. The S&P 500's return is kept alongside.

With notes on, once an Opus call (one-shot `opus` or the `opus_agent` investigation) has its 20-day result, Opus
writes a one- or two-sentence note about it (low effort, a few hundred tokens), logged as purpose `lesson`. The
agent's `past_calls` tool no longer shows them: they were untested (removed 2026-12-18).
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from . import db, news_prior, owners, providers
from .config import Settings

log = logging.getLogger(__name__)

HORIZONS = (5, 20)
LESSON_MODELS = ("opus", "opus_agent")

def lesson_system(p: dict | None = None) -> str:
    return f"""You review your own past calls on {owners.whose(p)} stock alerts. You made a SELL or HOLD \
call after a big one-day move; now you can see what happened. Write one or two plain sentences: a lesson you \
want to remember for similar situations next time. If the call was right for the right reasons, say what to \
keep doing. One case proves little, so phrase it as a habit or a caution, not a rule, and don't mention the \
exact numbers."""

LESSON_SCHEMA = {"type": "object", "properties": {"lesson": {"type": "string"}}, "required": ["lesson"],
                 "additionalProperties": False}


def score_calls(closes: pd.DataFrame) -> int:
    """Score every call whose 5- or 20-day horizon has passed. Returns the number of new scores."""
    closes = closes.sort_index().ffill()
    n = 0
    with db.connect() as conn:
        rows = conn.execute("SELECT d.id, d.decision, d.p_sell, a.date, a.ticker FROM decisions d JOIN alerts a ON a.id = d.alert_id"
                            " WHERE d.decision IS NOT NULL").fetchall()
        for r in rows:
            done = db.scores_for(conn, r["id"])
            if all(h in done for h in HORIZONS) or r["ticker"] not in closes:
                continue
            px = closes[r["ticker"]].dropna()
            spy = closes["SPY"].dropna() if "SPY" in closes else None
            d = pd.Timestamp(r["date"])
            if d not in px.index:
                continue
            i = px.index.get_loc(d)
            for h in HORIZONS:
                if h in done or i + h >= len(px):
                    continue
                stock = (px.iloc[i + h] / px.iloc[i] - 1) * 100
                spy_pct = None
                if spy is not None and d in spy.index:
                    j = spy.index.get_loc(d)
                    spy_pct = (spy.iloc[j + h] / spy.iloc[j] - 1) * 100 if j + h < len(spy) else None
                # TRIM is scored on its forecast: right if the stock went the way p_sell leaned.
                bearish = r["decision"] == "SELL" or (r["decision"] == "TRIM" and (r["p_sell"] or 0) >= 0.5)
                correct = (stock < 0) if bearish else (stock >= 0)
                db.save_score(conn, r["id"], h, float(stock), None if spy_pct is None else float(spy_pct), correct)
                n += 1
    return n


def _lesson_prompt(r, scores) -> str:
    lines = [f"Alert: {r['date']}, {r['ticker']} moved {r['raw_pct']:+.1f}% in a day.",
             f"Your call ({r['model']}): {r['decision']}, probability it would be lower in 20 trading days {r['p_sell']:.2f}.",
             f"Your reasoning then: {r['reasoning']}", "What happened:"]
    for h in sorted(scores):
        s = scores[h]
        spy = f", S&P 500 {s['spy_pct']:+.1f}%" if s["spy_pct"] is not None else ""
        lines.append(f"- after {h} trading days: stock {s['stock_pct']:+.1f}%{spy}; your call was "
                     f"{'right' if s['correct'] else 'wrong'}")
    return "\n".join(lines)


def lessons_on(settings: Settings) -> bool:
    """config learning.notes: write the one-line notes on each scored Opus call (off since 2026-12-18). They are
    never shown to the agent: lessons reach it only through the gated monthly round (lessons.py)."""
    return bool((settings.raw.get("learning") or {}).get("notes", False))


def write_lessons(settings: Settings, client=None, limit: int = 10) -> int:
    """Ask Opus for a lesson on each scored (20-day) Opus call that doesn't have one yet."""
    if not lessons_on(settings):
        return 0
    with db.connect() as conn:
        todo = conn.execute(
            "SELECT d.*, a.date, a.ticker, a.raw_pct FROM decisions d JOIN alerts a ON a.id = d.alert_id"
            f" JOIN call_scores s ON s.decision_id = d.id AND s.horizon = 20"
            f" WHERE (d.model IN ({','.join('?' * len(LESSON_MODELS))}) OR d.model LIKE 'agent\\_%' ESCAPE '\\')"
            " AND d.id NOT IN (SELECT decision_id FROM lessons WHERE decision_id IS NOT NULL)"
            " ORDER BY a.date LIMIT ?", (*LESSON_MODELS, limit)).fetchall()
        todo = [(r, db.scores_for(conn, r["id"])) for r in todo]
    if not todo:
        return 0
    if client is None and not providers.has_key("anthropic"):
        log.info("no ANTHROPIC_API_KEY; skipping lessons")
        return 0
    client = providers.anthropic_client(120, client)
    ag = settings.raw.get("agent") or {}
    # Lessons are written by Claude; when the agent runs on another provider, `agent.lesson_model` (default Opus).
    model = ag.get("lesson_model") or (ag.get("model", "claude-opus-5-5")
                                       if ag.get("provider", "anthropic") == "anthropic" else "claude-opus-5-5")
    n = 0
    for r, scores in todo:
        try:
            reply = providers.anthropic_message(
                model=model, system=lesson_system(), content=_lesson_prompt(r, scores), purpose="lesson", effort="low",
                max_tokens=4000, schema=LESSON_SCHEMA, client=client, require_end_turn=True, ref=f"lesson:{r['id']}",
                alert_id=r["alert_id"], ticker=r["ticker"])
            text = reply.text
            lesson = json.loads(text)["lesson"].strip()
            with db.connect() as conn:
                db.save_lesson(conn, r["id"], r["ticker"], lesson[:600])
            n += 1
        except Exception:  # noqa: BLE001
            log.exception("lesson for decision %s failed", r["id"])
    return n


def run(settings: Settings, closes: pd.DataFrame, client=None) -> dict:
    """Daily job: score what's due, then write lessons. Never raises."""
    out = {"news_prior_added": 0, "scored": 0, "lessons": 0}
    try:
        out["news_prior_added"] = news_prior.backfill()
        out["scored"] = score_calls(closes)
        out["lessons"] = write_lessons(settings, client=client)
    except Exception as exc:  # noqa: BLE001
        log.exception("learning loop failed")
        out["error"] = str(exc)
    return out


def scoreboard() -> list[dict]:
    """Hit rate per model at each horizon, for `retire learn --show`."""
    with db.connect() as conn:
        rows = conn.execute("SELECT d.model, s.horizon, COUNT(*) n, SUM(s.correct) right_ FROM call_scores s"
                            " JOIN decisions d ON d.id = s.decision_id GROUP BY d.model, s.horizon"
                            " ORDER BY d.model, s.horizon").fetchall()
    return [{"model": r["model"], "horizon": r["horizon"], "n": r["n"], "hit_rate_pct": 100 * r["right_"] / r["n"]}
            for r in rows]
