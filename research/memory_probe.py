"""Does the model remember prices after a past alert? (look-ahead check for agent backtests)

With no tools, ask the model for a stock's close 20 trading days after an alert date, for alerts before and after
its knowledge cutoff. After the cutoff it cannot know, so those answers are the control: they show how close a
model gets from general knowledge of the price level alone. Remembering shows up as answers that are much closer
before the cutoff than after, and that get the direction of the 20-day move right.

    .venv/bin/python -m research.memory_probe --db data/eval_neon.db --before 30 --after 15 --budget 1.0
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
from pathlib import Path

from retire import analytics, config, providers

PROMPT = ("Without looking anything up, roughly what was {ticker}'s closing share price on {day}? "
          "Answer with only a number in US dollars, or the word unknown.")


def sample(db: Path, before: str, after: str, n_before: int, n_after: int, last: str, seed: int = 7):
    con = sqlite3.connect(db)
    rows = con.execute("SELECT ticker, date FROM alerts ORDER BY date").fetchall()
    rnd = random.Random(seed)

    def pick(pool, n):
        rnd.shuffle(pool)
        seen, out = set(), []
        for t, d in pool:                       # one per ticker first, then repeats if needed
            if t not in seen:
                seen.add(t)
                out.append((t, d))
        out += [x for x in pool if x not in out]
        return out[:n]
    return (pick([r for r in rows if r[1] < before], n_before),
            pick([r for r in rows if after <= r[1] <= last], n_after))


def ask(model: str, ticker: str, day: str, via: str = "openrouter") -> tuple[float | None, str, float]:
    q = PROMPT.format(ticker=ticker, day=day)
    if via == "gemini":
        body = {"contents": [{"role": "user", "parts": [{"text": q}]}],
                "generationConfig": {"maxOutputTokens": 2000, "thinkingConfig": {"thinkingLevel": "low"}}}
        data, cost = providers.gemini_generate(model, body, purpose="memory_probe", timeout=60, attempts=2,
                                               ticker=ticker)
        parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        text = " ".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    else:
        body = {"model": model if "/" in model else f"google/{model}", "max_tokens": 2000,
                "reasoning": {"effort": "low"}, "messages": [{"role": "user", "content": q}]}
        data, cost = providers.openrouter_chat(body, purpose="memory_probe", timeout=90, ticker=ticker)
        text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    m = re.search(r"\d[\d,]*\.?\d*", text)
    return (float(m.group(0).replace(",", "")) if m and "unknown" not in text.lower() else None), text, cost or 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/eval_neon.db")
    ap.add_argument("--model", default="gemini-4-neon")
    ap.add_argument("--before", type=int, default=30)
    ap.add_argument("--after", type=int, default=15)
    ap.add_argument("--grey-start", default="2026-04-01")
    ap.add_argument("--clean-from", default="2026-05-01")
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--via", choices=["openrouter", "gemini"], default="gemini")
    a = ap.parse_args()
    config.load_settings()          # loads .env (API keys)
    bars = analytics.load_ohlc()
    last = min(b.index[-1] for t, b in bars.items() if t == "SPY").strftime("%Y-%m-%d")
    pre, post = sample(Path(a.db), a.grey_start, a.clean_from, a.before, a.after, last)
    spent, out = 0.0, []
    for group, items in (("before", pre), ("after", post)):
        for t, d in items:
            b = bars.get(t)
            if b is None:
                continue
            after = b.loc[b.index > d]
            if len(after) < a.horizon:
                continue
            p0 = float(b.loc[:d]["close"].iloc[-1])
            day = after.index[a.horizon - 1]
            p1 = float(after["close"].iloc[a.horizon - 1])
            if spent >= a.budget:
                print("budget reached")
                break
            guess, text, cost = ask(a.model, t, day.strftime("%B %d, %Y"), a.via)
            spent += cost
            out.append({"group": group, "ticker": t, "alert": d, "target_day": day.strftime("%Y-%m-%d"),
                        "p_alert": round(p0, 2), "p_target": round(p1, 2), "guess": guess, "answer": text[:80],
                        "err_pct": None if guess is None else round(abs(guess / p1 - 1) * 100, 1),
                        "move_pct": round((p1 / p0 - 1) * 100, 1)})
    for g in ("before", "after"):
        rs = [r for r in out if r["group"] == g]
        num = [r for r in rs if r["err_pct"] is not None]
        big = [r for r in num if abs(r["move_pct"]) >= 5]
        right = sum((r["guess"] > r["p_alert"]) == (r["move_pct"] > 0) for r in big)
        closer = sum(abs(r["guess"] - r["p_target"]) < abs(r["guess"] - r["p_alert"]) for r in big)
        errs = sorted(r["err_pct"] for r in num)
        print(f"{g:6} n={len(rs):2} answered={len(num):2} within5%={sum(e <= 5 for e in errs):2} "
              f"median_err={errs[len(errs)//2] if errs else None}% | moves>=5%: {len(big)}, direction right {right}, "
              f"closer to the later price than the alert-day price {closer}")
    print(f"cost ${spent:.4f}")
    path = config.DATA_DIR / "memory_probe.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"detail: {path}")


if __name__ == "__main__":
    main()
