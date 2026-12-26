"""A running view of each stock: what the dated events of the last weeks add up to.

What is really going on with a company can't be observed. News and prices are noisy clues about it. So this keeps several
readings open and gives each a share of the evidence, instead of naming one:

  unclear            nothing to go on yet; always on the list
  nothing lasting    the moves are temporary
  company worse / better, industry worse / better

The rules are fixed and add up by hand. Every reading starts with the points in START. Each event the news agent reported
(newsagent.py, `points_to`) adds points to the one it supports: POINTS by how well it was read, halved for every
HALF_LIFE trading days since it happened. The second event for the same reading on the same day counts half, the third a
third, because stories repeat each other, and an event that several alerts reported counts once.

A share is a share of the evidence, not a tested probability. START, POINTS and HALF_LIFE are judgment calls, not fitted.
Nothing is stored: the view is worked out from the saved alerts. In the risk agent's brief only with agent.running_view.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date

import numpy as np

START = {"unclear": 4.0, "nothing_lasting": 2.0, "company_worse": 1.0, "company_better": 1.0,
         "industry_worse": 1.0, "industry_better": 1.0}
POINTS = {"filing": 3.0, "full": 2.0, "partial": 1.0, "headline only": 0.5}
HALF_LIFE = 20      # trading days
LOOKBACK = 60       # trading days; older events are left out
NAMES = {"unclear": "unclear", "nothing_lasting": "nothing lasting has changed", "company_worse": "the company got worse",
         "company_better": "the company got better", "industry_worse": "its industry or the economy got worse",
         "industry_better": "its industry or the economy got better"}


def _age(event: str, day: str) -> int:
    return int(np.busday_count(date.fromisoformat(event), date.fromisoformat(day)))


def _points(c: dict) -> float:
    if c.get("kind") == "filing" and c.get("basis") in ("full", "partial"):
        return POINTS["filing"]
    return POINTS.get(c.get("basis"), POINTS["headline only"])


def _same(a: dict, b: dict) -> bool:
    """Two reports of one event: same reading, dates at most a day apart, and most words shared."""
    if a["points_to"] != b["points_to"] or abs(_age(a["event_date"], b["event_date"])) > 1:
        return False
    x, y = ({w.strip(".,").lower()[:5] for w in c["event"].split() if len(w) > 3} for c in (a, b))
    return bool(x and y) and len(x & y) >= 0.5 * min(len(x), len(y))


def clues(causes: list[dict], day: str) -> list[dict]:
    """The events that count on `day`, each once, with their points after ageing."""
    kept: list[dict] = []
    for c in sorted(causes, key=lambda c: -_points(c)):
        if c.get("points_to") in (None, "unclear") or not 0 <= _age(c["event_date"], day) <= LOOKBACK:
            continue
        if not any(_same(c, k) for k in kept):
            kept.append(c)
    out, seen = [], defaultdict(int)
    for c in kept:
        key = (c["points_to"], c["event_date"])
        seen[key] += 1
        out.append(c | {"points": _points(c) / seen[key] * 0.5 ** (_age(c["event_date"], day) / HALF_LIFE)})
    return sorted(out, key=lambda c: c["event_date"], reverse=True)


def view(causes: list[dict], day: str) -> dict:
    """{"shares": {reading: 0..1}, "clues": [...]} from every event known on `day`."""
    found, pts = clues(causes, day), dict(START)
    for c in found:
        pts[c["points_to"]] += c["points"]
    total = sum(pts.values())
    return {"day": day, "shares": {k: round(v / total, 3) for k, v in sorted(pts.items(), key=lambda x: -x[1])}, "clues": found}


def saved_causes(conn, ticker: str, day: str, before_id: int | None = None) -> list[dict]:
    """The events in this stock's earlier alerts, up to `day` (and before alert `before_id`)."""
    out = []
    for r in conn.execute("SELECT id, triage FROM alerts WHERE ticker = ? AND date <= ? ORDER BY id", (ticker, day)):
        if r["triage"] and (before_id is None or r["id"] < before_id):
            out += ((json.loads(r["triage"]) or {}).get("llm") or {}).get("causes") or []
    return [c for c in out if c.get("points_to") and c.get("event_date")]


def text(v: dict) -> str | None:
    """The view as lines for the risk agent's brief; None when there is no event to go on."""
    if not v["clues"]:
        return None
    shares = ", ".join(f"{NAMES[k]} {s:.0%}" for k, s in v["shares"].items())
    lines = [f"- {c['event_date']}: {c['event']} -> {NAMES[c['points_to']]} (+{c['points']:.1f})" for c in v["clues"][:8]]
    return ("Running view of this stock (shares of the evidence from dated news, by fixed rules; not tested probabilities, "
            f"and the real state can't be observed): {shares}. Prefer an action that holds up under more than one of the "
            "leading readings. Events behind it, newest first:\n" + "\n".join(lines))
