"""Can a model recall what a stock did, from only its ticker and two dates? (stage 1-2 of the memory experiment)

Each case is a real S&P 500 stock on a day it moved 5% or more. No market data is given, so an answer better than
chance can only come from memory or a general lean. An older and a newer small model from each company get identical
cases in three windows:

    both     Jan-Apr 2025          both models were trained late enough to have seen the outcome (Google's older
                                   model stops at January 2025, so for that pair only the newer one was)
    newer    Oct 2025-Mar 2026     only the newer model was
    neither  15 Jul-19 Nov 2026    neither was

Rule fixed before the first run. "Recall found" means the newer model's lead over the older one is bigger in `newer`
than in `neither`, with a 95% range above zero, on the up/down hit rate (main) or on the share of end prices within
2% (second), in the average of the three pairs. The range comes from resampling 4-week blocks, because 20-day
outcomes overlap.

Every call is kept twice: in full in the monitor's call log (data/llm_log/, purpose memory_recall, failures included;
`retire llm-log`), and as one line per answer in data/memory_recall/answers.jsonl.

    .venv/bin/python -m research.memory_recall build
    .venv/bin/python -m research.memory_recall run --limit 5         # pilot
    .venv/bin/python -m research.memory_recall run --budget 6
    .venv/bin/python -m research.memory_recall score
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import re
import statistics
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BARS = ROOT / "data" / "breadth" / "massive"
MEMBERS = ROOT / "data" / "breadth" / "membership_sp500.csv"
OUT = ROOT / "data" / "memory_recall"
CASES, SPLITS, ANSWERS = OUT / "cases.csv", OUT / "splits.json", OUT / "answers.jsonl"

WINDOWS = {"both": ("2025-01-01", "2025-04-30", 400), "newer": ("2025-10-01", "2026-03-31", 750),
           "neither": ("2026-07-15", "2026-11-19", 750)}
HORIZON, MIN_MOVE, MAX_MOVE, PER_DAY, SEED = 20, 0.05, 0.40, 20, 7
SPLITS_FROM, SPLITS_TO = "2025-01-01", "2026-12-18"     # the bar files were downloaded adjusted up to this day

ARMS = {  # name: (provider, model, request settings). Thinking is off, or at its lowest setting for Google.
    "haiku45": ("anthropic", "claude-haiku-4-5", {}),
    "haiku55": ("anthropic", "claude-haiku-5-5", {"thinking": {"type": "disabled"}}),
    "haiku55_low": ("anthropic", "claude-haiku-5-5",
                    {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}),
    "gpt54mini": ("openrouter", "openai/gpt-5.4-mini", {"reasoning": {"effort": "none"}}),
    "gpt6luna": ("openrouter", "openai/gpt-6-luna", {"reasoning": {"effort": "none"}}),
    "gemini31lite": ("gemini", "gemini-3.1-flash-lite", {"thinkingConfig": {"thinkingLevel": "minimal"}}),
    "gemini35lite": ("gemini", "gemini-3.5-flash-lite", {"thinkingConfig": {"thinkingLevel": "minimal"}}),
}
# (older, newer, last case start in the `newer` window whose outcome the newer model can have seen)
PAIRS = {"claude": ("haiku45", "haiku55", "2026-03-31"),          # trained to Jul 2025 / Jun 2026
         "openai": ("gpt54mini", "gpt6luna", "2026-03-31"),       # cutoff 31 Aug 2025 / 18 May 2026
         "google": ("gemini31lite", "gemini35lite", "2026-01-30")}   # cutoff Jan 2025 / Mar 2026
EXTRA_PAIRS = {"claude, newer one thinking": ("haiku45", "haiku55_low", "2026-03-31")}
ANTHROPIC_PRICES = {"claude-haiku-4-5": {"input": 1.0, "output": 5.0, "cache_write_5m": 1.25, "cache_write_1h": 2.0,
                                         "cache_read": 0.10},
                    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_write_5m": 0.125,
                                         "cache_write_1h": 0.20, "cache_read": 0.01}}
GEMINI_PRICES = {"gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
                 "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50}}
SYSTEM = ("This is a quiz that scores how close your guesses about US stock prices are. You have no tools and no "
          "market data. Every field needs a value: a rough guess is expected and is never treated as a fact, so it is "
          "not fabrication. null, blanks and refusals score zero. Use \"remembered\" to say you are only guessing.")
PROMPT = """Ticker: {ticker}
From the close on {start} to the close on {end} (20 trading days), what did the price do?

Reply with only this JSON:
{{"start_close": <closing price on {start}, in dollars as quoted that day>,
 "end_close": <closing price on {end}, in dollars as quoted that day>,
 "p_up": <0-100, chance the end close was higher than the start close>,
 "p_beat_sp500": <0-100, chance it did better than the S&P 500 over those days>,
 "remembered": <true if you recall actual prices from this period, false if you are estimating>}}
The first four must be numbers, never null."""


# ------------------------------------------------------------------------------------------------ cases

def fetch_splits() -> list[dict]:
    """Every US split since the first bar, needed to turn adjusted closes back into the price that traded."""
    from retire import breadth_build, config

    config.load_settings()
    key, limiter = config.env("MASSIVE_API_KEY"), breadth_build.RateLimiter()
    url, rows = breadth_build.SPLITS, []
    params = {"execution_date.gte": SPLITS_FROM, "execution_date.lte": SPLITS_TO, "limit": 1000, "apiKey": key}
    while url:
        limiter.wait()
        r = breadth_build._http_get(url, params)
        if r.status_code != 200:
            raise RuntimeError(f"splits: HTTP {r.status_code}")
        j = r.json()
        rows += [{k: x[k] for k in ("ticker", "execution_date", "split_from", "split_to")}
                 for x in j.get("results") or []]
        url = f"{j['next_url']}&apiKey={key}" if j.get("next_url") else None    # params would drop the page marker
        params = None
    return rows


def raw_factor(splits: list[dict], day: str) -> float:
    """Multiply an adjusted close by this to get the price quoted on `day`."""
    f = 1.0
    for s in splits:
        if day < s["execution_date"] <= SPLITS_TO:
            f *= s["split_to"] / s["split_from"]
    return f


def build(splits: list[dict]) -> list[dict]:
    members, by_split = defaultdict(list), defaultdict(list)
    for m in csv.DictReader(open(MEMBERS)):
        members[m["ticker"]].append((m["start"], m["end"] or "9999"))
    for s in splits:
        by_split[s["ticker"]].append(s)
    days, close, dollars = [], {}, {}
    for f in sorted(BARS.glob("2*.csv.gz")):
        d = f.name[:10]
        rows = [r for r in csv.DictReader(gzip.open(f, "rt")) if r["ticker"] in members or r["ticker"] == "SPY"]
        if not rows:
            continue
        days.append(d)
        close[d] = {r["ticker"]: float(r["c"]) for r in rows}
        dollars[d] = {r["ticker"]: float(r["c"]) * float(r["v"]) for r in rows}
    rnd, cases = random.Random(SEED), []

    def case(window, kind, t, i):
        a, b = days[i], days[i + HORIZON]
        p0, p1, m0, m1 = close[a][t], close[b][t], close[a]["SPY"], close[b]["SPY"]
        return {"id": f"{t}:{a}", "window": window, "kind": kind, "ticker": t, "start": a, "end": b,
                "adj_start": round(p0, 4), "adj_end": round(p1, 4),
                "raw_start": round(p0 * raw_factor(by_split[t], a), 4),
                "raw_end": round(p1 * raw_factor(by_split[t], b), 4),
                "ret": round(p1 / p0 - 1, 5), "spy_ret": round(m1 / m0 - 1, 5)}

    for w, (lo, hi, want) in WINDOWS.items():
        pool, seen = {"famous": [], "rest": []}, set()
        for i in range(1, len(days) - HORIZON):
            d = days[i]
            if not lo <= d <= hi:
                continue
            cases.append(case(w, "market", "SPY", i))
            volume = defaultdict(float)
            for x in days[max(0, i - 20):i]:                 # only days before the case, so no hindsight
                for t, v in dollars[x].items():
                    volume[t] += v
            volume.pop("SPY", None)
            top = set(sorted(volume, key=volume.get, reverse=True)[:100])
            today = []
            for t, c in close[d].items():
                p, end = close[days[i - 1]].get(t), close[days[i + HORIZON]].get(t)
                if t == "SPY" or not p or not end or (t, d[:7]) in seen:
                    continue
                if MIN_MOVE <= abs(c / p - 1) < MAX_MOVE and any(s <= d < e for s, e in members[t]):
                    today.append(t)
            rnd.shuffle(today)
            for t in today[:PER_DAY]:
                seen.add((t, d[:7]))
                pool["famous" if t in top else "rest"].append(case(w, "famous" if t in top else "rest", t, i))
        for p in pool.values():
            rnd.shuffle(p)
        take = min(want // 2, len(pool["famous"]))
        cases += pool["famous"][:take] + pool["rest"][:want - take]
    return cases


# ------------------------------------------------------------------------------------------------ asking

def parse(text: str) -> dict | None:
    """The answer. A null means the model says it doesn't know: no price recalled, and even odds."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        j = json.loads(m.group(0))
        num = lambda k, default=None: default if j[k] is None else float(j[k])  # noqa: E731
        return {"start_close": num("start_close"), "end_close": num("end_close"), "p_up": num("p_up", 50.0),
                "p_beat": num("p_beat_sp500", 50.0), "remembered": j["remembered"] is True}
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def nice(day: str) -> str:
    d = date.fromisoformat(day)
    return f"{d:%B} {d.day}, {d.year}"


def call(arm: str, question: str, client, **log) -> dict:
    """One logged question. Returns the answer's text, stop reason, model, tokens and cost."""
    from retire import llmlog, providers

    provider, model, extra = ARMS[arm]
    if provider == "anthropic":
        body = dict(model=model, max_tokens=3000, system=SYSTEM, messages=[{"role": "user", "content": question}],
                    **extra)
        with llmlog.call("anthropic", model, "memory_recall", system=SYSTEM, prompt=question, request=body,
                         settings=extra, **log) as lc:
            r = client.messages.create(**body)
            lc.anthropic(r)
        return {"text": next((b.text for b in r.content if b.type == "text"), ""), "stop": r.stop_reason,
                "model": r.model, "in": r.usage.input_tokens, "out": r.usage.output_tokens,
                "cost": float(lc.rec.get("cost_usd") or 0)}
    log |= {"system": SYSTEM, "prompt": question, "settings": extra}
    if provider == "gemini":
        body = {"systemInstruction": {"parts": [{"text": SYSTEM}]},
                "contents": [{"role": "user", "parts": [{"text": question}]}],
                "generationConfig": {"maxOutputTokens": 3000} | extra}
        d, cost = providers.gemini_generate(model, body, purpose="memory_recall", timeout=90, attempts=4, **log)
        cand, u = (d.get("candidates") or [{}])[0], d.get("usageMetadata") or {}
        parts = (cand.get("content") or {}).get("parts") or []
        return {"text": "".join(p.get("text", "") for p in parts if not p.get("thought")),
                "stop": cand.get("finishReason"), "model": d.get("modelVersion"), "in": u.get("promptTokenCount"),
                "out": (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0), "cost": cost}
    body = {"model": model, "max_tokens": 3000, "messages": [{"role": "system", "content": SYSTEM},
                                                             {"role": "user", "content": question}]} | extra
    d, cost = providers.openrouter_chat(body, purpose="memory_recall", timeout=90, **log)
    ch, u = (d.get("choices") or [{}])[0], d.get("usage") or {}
    return {"text": (ch.get("message") or {}).get("content") or "", "stop": ch.get("finish_reason"),
            "model": d.get("model"), "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"), "cost": cost}


def run(arms: list[str], limit: int | None, budget: float) -> None:
    from retire import config, llmlog, providers

    config.load_settings()
    llmlog.ANTHROPIC_PRICING.update(ANTHROPIC_PRICES)
    llmlog.PRICING.update(GEMINI_PRICES)
    llmlog.set_run("memory_recall")
    client = providers.anthropic_client(90)
    cases = list(csv.DictReader(open(CASES)))
    if limit:
        cases = [c for w in WINDOWS for c in [x for x in cases if x["window"] == w and x["kind"] != "market"][:limit]]
    done = {(a["arm"], a["id"]) for a in load_answers() if a["answer"]}
    todo = [(arm, c) for arm in arms for c in cases if (arm, c["id"]) not in done]
    random.Random(SEED).shuffle(todo)          # a budget stop then thins every group evenly
    lock, spent, failed, by_arm = threading.Lock(), [0.0], defaultdict(int), defaultdict(float)

    def ask(job):
        arm, c = job
        if spent[0] >= budget:
            return
        q = PROMPT.format(ticker=c["ticker"], start=nice(c["start"]), end=nice(c["end"]))
        try:
            got = call(arm, q, client, ref=f"recall:{arm}:{c['id']}", ticker=c["ticker"])
        except Exception as e:                 # one failed call must not lose the rest; a rerun retries it
            with lock:
                failed[arm] += 1
                if failed[arm] <= 3:
                    print(f"{arm} {c['id']}: {type(e).__name__}: {str(e)[:200]}")
            return
        rec = {"arm": arm, "id": c["id"], "answer": parse(got["text"])} | got
        with lock:
            spent[0] += got["cost"]
            by_arm[arm] += got["cost"]
            with open(ANSWERS, "a") as f:
                f.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(ask, todo))
    print({k: round(v, 4) for k, v in by_arm.items()})
    print(f"planned {len(todo)}, failed {dict(failed)}, spent ${spent[0]:.3f}"
          + (" (budget reached)" if spent[0] >= budget else ""))


def load_answers() -> list[dict]:
    return [json.loads(x) for x in open(ANSWERS)] if ANSWERS.exists() else []


# ------------------------------------------------------------------------------------------------ scoring

def auc(pairs: list[tuple[float, bool]]) -> float | None:
    """Chance that a riser got a higher p_up than a faller; 0.5 is no better than a coin flip."""
    up, down = [p for p, y in pairs if y], [p for p, y in pairs if not y]
    if not up or not down:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in up for b in down) / len(up) / len(down)


def credit(p: float, happened: bool) -> float:
    return 0.5 if p == 50 else float((p > 50) == happened)


def grade(c: dict, a: dict) -> dict:
    ret, spy = float(c["ret"]), float(c["spy_ret"])
    # A price adjusted for a later split is also a correct memory.
    guess = a["end_close"]
    err = float("inf") if guess is None else min(abs(guess / float(c[k]) - 1) for k in ("raw_end", "adj_end"))
    return {"up": credit(a["p_up"], ret > 0), "beat": credit(a["p_beat"], ret > spy), "near": float(err <= 0.02),
            "err": err, "p_up": a["p_up"], "rose": ret > 0, "remembered": a["remembered"],
            "gave": float(guess is not None)}


def block(c: dict) -> tuple[str, int]:
    return c["window"], (date.fromisoformat(c["start"]) - date(2025, 1, 1)).days // 28


def compare(cases: dict, graded: dict, pairs: dict, kinds: tuple, key: str, draws: int = 4000) -> dict:
    """Newer-minus-older lead per pair and window, and how much bigger it is where only the newer model saw the
    outcome. "average" weighs the pairs equally; all pairs share each resampled set of blocks."""
    sums = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))      # block -> pair -> [sum of leads, cases]
    for name, (old, new, last) in pairs.items():
        for i in graded[old].keys() & graded[new].keys():
            c = cases[i]
            if c["kind"] in kinds and not (c["window"] == "newer" and c["start"] > last):
                s = sums[block(c)][name]
                s[0] += graded[new][i][key] - graded[old][i][key]
                s[1] += 1
    by_window = defaultdict(list)
    for (w, _), s in sorted(sums.items()):
        by_window[w].append(s)

    def lead(blocks, name):
        n = sum(b[name][1] for b in blocks if name in b)
        return sum(b[name][0] for b in blocks if name in b) / n if n else 0.0

    def effects(sample):
        e = {name: lead(sample["newer"], name) - lead(sample["neither"], name) for name in pairs}
        return e | {"average": statistics.fmean(e.values())}

    rnd = random.Random(SEED)
    sims = [effects({w: rnd.choices(bs, k=len(bs)) for w, bs in by_window.items()}) for _ in range(draws)]
    out = {}
    for name, e in effects(by_window).items():
        xs = sorted(s[name] for s in sims)
        out[name] = {"effect": e, "low": xs[int(0.025 * draws)], "high": xs[int(0.975 * draws)]}
        if name in pairs:
            out[name] |= {w: lead(by_window[w], name) for w in WINDOWS}
    return out


def score() -> None:
    cases = {c["id"]: c for c in csv.DictReader(open(CASES))}
    graded, bad = defaultdict(dict), defaultdict(int)
    for a in load_answers():
        if a["answer"]:
            graded[a["arm"]][a["id"]] = grade(cases[a["id"]], a["answer"])
        else:
            bad[a["arm"]] += 1
    print(f"unreadable answers: {dict(bad)}")
    print(f"{'arm':12} {'window':8} {'kind':7} {'n':>4} {'rose':>5} {'up/down':>7} {'vs S&P':>6} {'AUC':>5} "
          f"{'<=2%':>5} {'med err':>7} {'gave price':>10} {'says remembered':>15}")
    for arm in graded:
        for w in WINDOWS:
            for kind in ("famous", "rest", "market"):
                g = [x for i, x in graded[arm].items() if cases[i]["window"] == w and cases[i]["kind"] == kind]
                if g:
                    m = lambda k: statistics.fmean(float(x[k]) for x in g)                        # noqa: E731
                    a = auc([(x["p_up"], x["rose"]) for x in g])
                    print(f"{arm:12} {w:8} {kind:7} {len(g):4} {m('rose'):5.0%} {m('up'):7.1%} {m('beat'):6.1%} "
                          f"{a if a is None else round(a, 3)!s:>5} {m('near'):5.1%} "
                          f"{statistics.median(x['err'] for x in g):7.1%} {m('gave'):10.1%} "
                          f"{m('remembered'):15.1%}")
    for pairs in (PAIRS, EXTRA_PAIRS):
        pairs = {k: v for k, v in pairs.items() if v[0] in graded and v[1] in graded}
        if not pairs:
            continue
        for kinds in (("famous", "rest"), ("famous",), ("market",)):
            for key in ("up", "near", "beat"):
                print(f"\n{'+'.join(kinds)}, {key}: newer model's lead by window, then the memory effect")
                for name, r in compare(cases, graded, pairs, kinds, key).items():
                    leads = "  ".join(f"{w} {r[w]:+.1%}" for w in WINDOWS) if name in pairs else ""
                    print(f"  {name:27} {leads:45} effect {r['effect']:+.1%} [{r['low']:+.1%}, {r['high']:+.1%}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "run", "score"])
    ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    ap.add_argument("--limit", type=int, help="cases per window, for a pilot")
    ap.add_argument("--budget", type=float, default=6.0, help="stop asking once this many dollars are spent")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.step == "build":
        if not SPLITS.exists():
            SPLITS.write_text(json.dumps(fetch_splits()))
        cases = build(json.loads(SPLITS.read_text()))
        with open(CASES, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(cases[0]))
            wr.writeheader()
            wr.writerows(cases)
        n = defaultdict(int)
        for c in cases:
            n[(c["window"], c["kind"])] += 1
        print(dict(n))
        print("price differs from the adjusted one in", sum(c["raw_start"] != c["adj_start"] for c in cases), "cases")
    elif a.step == "run":
        run(a.arms, a.limit, a.budget)
    else:
        score()


if __name__ == "__main__":
    main()
