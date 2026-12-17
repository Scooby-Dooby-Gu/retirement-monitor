"""Replay the lead trader's past posts through the watcher's classifier to see what would have been emailed.

    python -m retire.lead.backtest --since 2026-07-01 [--classifier jev|opus] [--history-days 180] [--limit N]

Posts come from the saved history file plus the watcher's table, grouped the way the watcher reads them
(one batch per 15-minute check, 06:00-22:00 ET; posts outside those hours wait for the 06:00 check). Each
batch sees only what was posted before it, and the trade log up to that day. Call notes are left out
(the Dec notes would leak the future into June). Pictures aren't replayed (the old links have expired).
Writes data/lead/backtest/<date>.jsonl (one line per batch) and prints the counts.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from itertools import groupby

from ..config import load_settings
from . import LEAD_DIR, cfg, context, parse, readers
from . import watch

OUT_DIR = LEAD_DIR / "backtest"


def slot(settings, iso: str) -> datetime:
    """The watcher check that would first see a post at `iso` (ET, 15-min steps, 06:00-22:00)."""
    t = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(settings.tz)
    nxt = t.replace(second=0, microsecond=0) + timedelta(minutes=15 - t.minute % 15)
    if nxt.hour < 6:
        nxt = nxt.replace(hour=6, minute=0)
    elif nxt.hour >= 22 and not (nxt.hour == 22 and nxt.minute == 0):
        nxt = (nxt + timedelta(days=1)).replace(hour=6, minute=0)
    return nxt


def batches(settings, since: str, until: str | None = None) -> list[dict]:
    end = datetime.fromisoformat(until).replace(tzinfo=timezone.utc) if until else datetime.now(timezone.utc)
    posts = [p for p in context.recent_posts(end, days=400) if p["time"][:10] >= since]
    name = cfg(settings)["display_name"]
    out = []
    for at, grp in groupby(posts, key=lambda p: slot(settings, p["time"])):
        msgs = [{"id": p["id"], "time": p["time"], "channel": p["channel"], "author": name,
                 "text": (p["text"] + (f"\n[{p['images']} image(s), not available in this replay]" if p["images"] else "")).strip(),
                 "imgs": [], "img_data": []} for p in grp]
        out.append({"slot": at.isoformat(), "msgs": msgs})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-07-01")
    ap.add_argument("--until")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--classifier", choices=["jev", "opus"], default="jev")
    ap.add_argument("--history-days", type=int, default=180)
    ap.add_argument("--gemma-trades", action="store_true",
                    help="no Jev or Opus: run Python's trade rule, and have the local Gemma read each batch it flags")
    a = ap.parse_args(argv)
    settings = load_settings()
    bs = batches(settings, a.since, a.until)[: a.limit]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = a.out or OUT_DIR / f"{datetime.now():%Y%m%d-%H%M}.jsonl"

    def one(b):
        now = datetime.fromisoformat(b["slot"]).astimezone(timezone.utc)
        if a.gemma_trades:
            if not parse.looks_like_trade(b["msgs"], cfg(settings)["list_channels"]):
                return {**b, "verdict": "not_trade_rule"}
            return {**b, "verdict": "trade", "gemma": readers.extract_gemma(settings, b["msgs"])}
        if a.classifier == "jev":
            j = readers.classify_jev(settings, b["msgs"], now=now, notes=False, history_days=a.history_days,
                                   purpose="leadwatch_backtest")
            return {**b, "jev": j, "verdict": readers.jev_verdict(j, {"chatter_threshold": 0.5})}
        ex = readers.extract(settings, b["msgs"], now=now, notes=False, budget=False, purpose="leadwatch_backtest")
        return {**b, "ex": ex, "verdict": watch.worth_email(ex, {})}

    # month by month in order, so the cached history of earlier months is reused
    results = []
    with open(path, "w") as f, ThreadPoolExecutor(a.workers) as pool:
        for r in pool.map(one, bs):
            f.write(json.dumps(r, default=str) + "\n")
            f.flush()
            results.append(r)
    counts: dict[str, int] = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print(json.dumps({"batches": len(results), "posts": sum(len(r["msgs"]) for r in results), "counts": counts,
                      "file": str(path)}, indent=2))


if __name__ == "__main__":
    main()
