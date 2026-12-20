"""The monthly lessons round for the Neon agent: noise floor, gate harness, Opus reflection, promotion, re-check.

Design: the "Self-improving lessons loop" doc (2026-12-18). Changes since: the score is the risk metric
(metric.py, the 2:1 weights in README "Criteria") and the backtest's risk scorecard, not dollars; the cases are
the post-cutoff dev/test split in cases.py; lessons are framed for the owners' long-term growth IRAs.

One round (`run_round`):
  1. Baseline. The live brief (no lessons) run once on every case ("base", run 1), and a second time on up to
     NOISE_N cases ("base", run 2) for the noise floor. Stored in data/lessons/runs.jsonl by prompt version, so
     after the first round only new cases cost anything.
  2. Re-check. Each live lesson is rerun on matching test cases newer than its confirmation. It fails if it no
     longer beats the baseline there; two fails in a row retire it.
  3. Reflect. Opus reads the graded DEV cases only (anonymised: no tickers, grouped by tag) and proposes at most
     MAX_CANDIDATES lessons, each with tags and at least MIN_CITES matching dev cases. Test results never reach it.
  4. Screen each candidate on its matching dev cases: gain over the baseline above zero and a SELL-rate shift
     under SELL_SHIFT_MAX.
  5. Confirm a survivor once on its matching test cases (every look is logged in data/dspy/test_uses.jsonl) with
     the full gate (GATE_CHECKS). A pass goes live; at most MAX_LIVE live lessons.

The noise floor for n paired cases is NOISE_Z x sd(run 1 - run 2 per-case score) / sqrt(n): Neon answers the same
case differently, and a gain smaller than that is luck. Without enough pairs (MIN_NOISE_PAIRS) no lesson can pass.

Spend: every agent run goes through the Gemini Batch API under one dollar cap for the round (BatchClient), and the
Opus call is counted against it too. Nothing here runs without --yes (CLI) or config learning.rounds.enabled (job).
"""
from __future__ import annotations

import json
import logging
import math
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from retire import agent, batch, db, decide, lessons, owners, providers
from retire.config import DATA_DIR, Settings

from . import cases as cases_mod
from . import metric

OUT = DATA_DIR / "lessons"
RUNS = OUT / "runs.jsonl"
TEST_USES = DATA_DIR / "dspy" / "test_uses.jsonl"   # shared with the DSPy runs: one record of every look at test

MIN_DEV, MIN_TEST = 15, 10
MIN_CITES = 8
MAX_CANDIDATES = 3
SELL_SHIFT_MAX = 0.25
NOISE_Z = 2.0
NOISE_N = 60
MIN_NOISE_PAIRS = 20
RECHECK_MIN = 5            # fewer new matching cases than this: no re-check this round
RECHECK_FAILS = 2
MAX_TEXT = 400

AGENT_USD = 0.04           # one Neon investigation at batch price (research/dspy_neon/__main__.py COST)
REFLECT_USD = 0.60         # one Opus call at medium effort
OPUS = "claude-opus-5-5"
DEFAULT_BUDGET = 10.0

log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------ cases

@dataclass
class Tagged:
    case: cases_mod.Case
    tags: dict
    momentum: str


def tag_cases(settings: Settings, cs: list[cases_mod.Case], closes: pd.DataFrame) -> list[Tagged]:
    out = []
    for c in cs:
        ctx = decide.build_context(settings, c.alert, closes)
        t = lessons.tags_for(ctx, closes)
        out.append(Tagged(c, t, t["momentum"]))
    return out


def matching(tagged: list[Tagged], tags: dict, split: str | None = None, after: str | None = None) -> list[Tagged]:
    return [t for t in tagged if (split is None or t.case.split == split) and (after is None or t.case.date > after)
            and lessons.matches(tags, t.tags)]


# ------------------------------------------------------------------------------------------------ run store

def _key(r: dict) -> tuple:
    return (r["prompt"], r["variant"], r["run"], r["alert_id"])


def load_runs(path: Path = RUNS) -> dict[tuple, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[_key(r)] = r
    return out


def save_runs(recs: list[dict], path: Path = RUNS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")


def results(store: dict, variant: str, run: int = 1, prompt: str | None = None) -> dict[int, dict]:
    """alert_id -> stored answer, for one variant and run under the current prompt version (errors left out)."""
    prompt = prompt or agent.PROMPT_VERSION
    return {k[3]: r for k, r in store.items() if k[0] == prompt and k[1] == variant and k[2] == run
            and not r.get("error") and r.get("decision")}


@dataclass
class Spend:
    budget: float
    spent: float = 0.0

    @property
    def left(self) -> float:
        return self.budget - self.spent


def run_variant(settings: Settings, tagged: list[Tagged], closes: pd.DataFrame, *, variant: str, run: int,
                block: str | None, store: dict, spend: Spend, runner: Callable | None = None,
                client_factory: Callable[[float], Any] | None = None, path: Path = RUNS) -> int:
    """Run the agent on the cases not yet stored for (variant, run). Returns the number of new answers."""
    from . import agent_adapter
    runner = runner or agent_adapter.run_case
    client_factory = client_factory or (lambda left: batch.BatchClient(left))
    prompt = agent.PROMPT_VERSION
    todo = [t.case for t in tagged if (prompt, variant, run, t.case.alert_id) not in store
            or store[(prompt, variant, run, t.case.alert_id)].get("error")]
    if not todo:
        return 0
    if spend.left <= 0:
        raise BudgetSpent(f"budget spent before {variant} run {run} ({len(todo)} cases)")
    client = client_factory(spend.left)
    res = client.run([(lambda cl, c=c: runner(settings, c, closes, cl, f"-{variant}-{run}", lessons_block=block,
                                              ref="lessons")) for c in todo])
    spend.spent += getattr(client, "spent", 0.0)
    recs = []
    for c, o in zip(todo, res):
        r = {"prompt": prompt, "variant": variant, "run": run, "alert_id": c.alert_id, "split": c.split,
             "at": datetime.now().isoformat(timespec="seconds")}
        if isinstance(o, Exception) or getattr(o, "error", None) or getattr(o, "decision", None) is None:
            r["error"] = str(getattr(o, "error", None) or o)[:300]
        else:
            r |= {"decision": o.decision, "sell_fraction": o.sell_fraction, "p_lower": o.p_lower,
                  "reasoning": (o.reasoning or "")[:600], "cost_usd": round(o.cost_usd, 4)}
        recs.append(r)
        store[_key(r)] = r
    save_runs(recs, path)
    return sum(1 for r in recs if not r.get("error"))


class BudgetSpent(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ scoring

def score_of(settings: Settings, c: cases_mod.Case, decision: str, f: float, p=None) -> tuple[float, dict]:
    row = cases_mod.row_for(c, settings, "x", decision, f, p)
    return metric.score(row)[0], row


def noise_sd(settings: Settings, tagged: list[Tagged], store: dict) -> tuple[float | None, int]:
    """sd of the per-case score difference between two runs of the same brief, and the number of pairs."""
    r1, r2 = results(store, "base", 1), results(store, "base", 2)
    diffs = []
    for t in tagged:
        a, b = r1.get(t.case.alert_id), r2.get(t.case.alert_id)
        if a and b:
            diffs.append(score_of(settings, t.case, a["decision"], a["sell_fraction"])[0]
                         - score_of(settings, t.case, b["decision"], b["sell_fraction"])[0])
    if len(diffs) < MIN_NOISE_PAIRS:
        return None, len(diffs)
    return statistics.pstdev(diffs) if len(diffs) > 1 else 0.0, len(diffs)


def floor_for(sd: float | None, n: int) -> float | None:
    return None if sd is None or n == 0 else NOISE_Z * sd / math.sqrt(n)


def compare(settings: Settings, tagged: list[Tagged], base: dict[int, dict], test: dict[int, dict],
            sd: float | None) -> dict:
    """The lesson's answers (`test`) against the baseline's on the cases both answered, plus the momentum rule."""
    rows = []
    for t in tagged:
        b, x = base.get(t.case.alert_id), test.get(t.case.alert_id)
        if not (b and x):
            continue
        sb, rb = score_of(settings, t.case, b["decision"], b["sell_fraction"])
        sx, rx = score_of(settings, t.case, x["decision"], x["sell_fraction"])
        sm, _ = score_of(settings, t.case, t.momentum, 1.0 if t.momentum == "SELL" else 0.0)
        rows.append({"alert_id": t.case.alert_id, "base": sb, "lesson": sx, "momentum": sm,
                     "big": rb["loss_below_alert_pct"] >= metric.BIG_DROP_PCT,
                     "base_sold": rb["sell_fraction"] > 0, "lesson_sold": rx["sell_fraction"] > 0,
                     "up": rb["fwd_return_pct"] > 0})
    n = len(rows)
    if not n:
        return {"n": 0}
    mean = lambda k: sum(r[k] for r in rows) / n  # noqa: E731
    gains = sorted((r["lesson"] - r["base"] for r in rows), reverse=True)
    return {
        "n": n, "base": round(mean("base"), 4), "lesson": round(mean("lesson"), 4),
        "momentum": round(mean("momentum"), 4), "gain": round(mean("lesson") - mean("base"), 4),
        "gain_without_best": round(sum(gains[1:]) / (n - 1), 4) if n > 1 else 0.0,
        "floor": None if floor_for(sd, n) is None else round(floor_for(sd, n), 4),
        "sell_rate_base": round(sum(r["base_sold"] for r in rows) / n, 3),
        "sell_rate_lesson": round(sum(r["lesson_sold"] for r in rows) / n, 3),
        "big_drops": sum(r["big"] for r in rows),
        "big_drops_sold_base": sum(r["big"] and r["base_sold"] for r in rows),
        "big_drops_sold_lesson": sum(r["big"] and r["lesson_sold"] for r in rows),
        "false_alarms_base": sum(r["up"] and r["base_sold"] for r in rows),
        "false_alarms_lesson": sum(r["up"] and r["lesson_sold"] for r in rows),
    }


def screen_checks(c: dict) -> list[tuple[str, bool, str]]:
    return [("enough dev cases", c["n"] >= MIN_DEV, f"{c['n']} (need {MIN_DEV})"),
            ("ahead of the current brief on dev", c.get("gain", 0) > 0, f"gain {c.get('gain', 0):+.3f}"),
            *_sell_shift(c)]


def gate_checks(c: dict) -> list[tuple[str, bool, str]]:
    """The design's gate on the held-back cases, scored as a risk manager."""
    floor = c.get("floor")
    return [
        ("enough test cases", c["n"] >= MIN_TEST, f"{c['n']} (need {MIN_TEST})"),
        ("beats the noise floor", floor is not None and c["gain"] > floor,
         f"gain {c['gain']:+.3f} vs floor {floor:.3f}" if floor is not None else "no noise floor measured yet"),
        ("beats the current brief", c["gain"] > 0, f"{c['lesson']:.3f} vs {c['base']:.3f}"),
        ("at least as good as the momentum rule", c["lesson"] >= c["momentum"],
         f"{c['lesson']:.3f} vs {c['momentum']:.3f}"),
        ("still ahead without its best case", c["gain_without_best"] > 0, f"gain {c['gain_without_best']:+.3f}"),
        *_sell_shift(c),
        ("big drops sold not fewer", c["big_drops_sold_lesson"] >= c["big_drops_sold_base"],
         f"{c['big_drops_sold_lesson']} vs {c['big_drops_sold_base']} of {c['big_drops']}"),
    ]


def _sell_shift(c: dict) -> list[tuple[str, bool, str]]:
    shift = abs(c.get("sell_rate_lesson", 0) - c.get("sell_rate_base", 0))
    return [("SELL rate moves less than 25 points", shift < SELL_SHIFT_MAX,
             f"{100 * c.get('sell_rate_base', 0):.0f}% -> {100 * c.get('sell_rate_lesson', 0):.0f}%")]


def passed(checks: list[tuple[str, bool, str]]) -> bool:
    return all(ok for _, ok, _ in checks)


def failed(checks) -> str:
    return "; ".join(f"{name} ({detail})" for name, ok, detail in checks if not ok)


# ------------------------------------------------------------------------------------------------ reflection

REFLECT_SCHEMA = {
    "type": "object",
    "properties": {"lessons": {"type": "array", "maxItems": MAX_CANDIDATES, "items": {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "tags": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "string"}}},
            "cites": {"type": "array", "items": {"type": "integer"}},
            "against": {"type": "array", "items": {"type": "integer"}},
            "contradicts": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["text", "tags", "cites", "against", "contradicts"], "additionalProperties": False}}},
    "required": ["lessons"], "additionalProperties": False}


def reflect_system(p: dict | None = None) -> str:
    return f"""You help a risk-management agent learn from its past calls. The agent reviews alerts on \
{owners.portfolio(p)}. {owners.facts(p)} {owners.tradeoff(p)} {owners.cut_rule(p)}

The agent is a risk manager, not a trader: its job is to protect against large, lasting losses and \
concentration. Most alerts need no action. Its calls are scored over 20 trading days: a missed big drop (15% or \
more below the alert price) costs the most; a sale before a rebound costs at most half as much; a sale when \
nothing happened, or a dip held, costs a little.

You will read graded past cases and propose at most {MAX_CANDIDATES} short lessons the agent should see on \
future alerts that match the lesson's tags. Each lesson will be tested on cases you have not seen, and most \
will fail; propose only what the evidence clearly supports, or nothing.

Rules for each lesson:
- One or two plain sentences, at most {MAX_TEXT} characters, about how to weigh evidence for this kind of alert. \
Fitted to a long-term growth investor decades from retirement: never "sell more" or "sell less" in general.
- Never name a company, ticker, date or specific event; never encode what a particular stock did later.
- tags: which alerts it applies to, using only these tags and values seen in the cases: \
{"; ".join(f"{k} ({v})" for k, v in lessons.TAG_KEYS.items())}. Every tag you list must match.
- cites: at least {MIN_CITES} case ids that match the tags and support the lesson. against: the matching case ids \
that go against it.
- contradicts: ids of live lessons this one contradicts, if any.
- Do not repeat an idea listed under "Already rejected or retired"."""


def reflect_prompt(settings: Settings, dev: list[Tagged], base: dict[int, dict], live: list[dict],
                   blocked: list[str]) -> str:
    """Dev cases only, anonymised, grouped by tag, with the agent's call, reasoning and the graded result."""
    lines = ["GRADED DEVELOPMENT CASES (anonymised; 'agent' is the current brief without lessons)", ""]
    by_tag: dict[tuple, list[float]] = {}
    for t in dev:
        b = base.get(t.case.alert_id)
        if not b:
            continue
        s, row = score_of(settings, t.case, b["decision"], b["sell_fraction"])
        sm, _ = score_of(settings, t.case, t.momentum, 1.0 if t.momentum == "SELL" else 0.0)
        for k, v in t.tags.items():
            by_tag.setdefault((k, v), []).append(s - sm)
        fb = metric.score(row)[1]
        lines.append(f"case {t.case.alert_id} | {t.case.date[:7]} | " + ", ".join(f"{k}={v}" for k, v in t.tags.items())
                     + f" | move {t.case.move_pct:+.1f}%")
        lines.append(f"  agent: {b['decision']} (sold {100 * b['sell_fraction']:.0f}%), score {s:.2f}; momentum rule "
                     f"{t.momentum}, score {sm:.2f}")
        lines.append(f"  agent's reasoning: {_anon(b.get('reasoning') or '', settings)[:400]}")
        lines.append(f"  result: {fb}")
    lines += ["", "BY TAG (cases, agent minus momentum rule, mean score):"]
    for (k, v), d in sorted(by_tag.items()):
        lines.append(f"  {k}={v}: {len(d)} cases, {sum(d) / len(d):+.3f}")
    lines += ["", "LIVE LESSONS (id: text | tags):"]
    lines += [f"  {x['id']}: {x['text']} | {json.dumps(x['tags'])}" for x in live] or ["  (none)"]
    lines += ["", "ALREADY REJECTED OR RETIRED (do not propose again):"]
    lines += [f"  - {x}" for x in blocked] or ["  (none)"]
    return "\n".join(lines)


def _anon(text: str, settings: Settings) -> str:
    for t in settings.tickers:
        text = re.sub(rf"\b{re.escape(t)}\b", "[the stock]", text)
        name = settings.name(t)
        if name and len(name) > 3:
            text = text.replace(name, "[the company]")
    return text


DATE_RE = re.compile(r"\b(19|20)\d\d\b|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}\b")


def lint_lesson(x: dict, settings: Settings, dev: list[Tagged]) -> tuple[dict | None, str | None]:
    """Clean one proposed lesson, or say why it is refused. Cites are kept only where they match the tags."""
    text = (x.get("text") or "").strip()
    tags = lessons.clean_tags(x.get("tags") or {})
    if not text or len(text) > MAX_TEXT:
        return None, f"text empty or over {MAX_TEXT} characters"
    named = [t for t in settings.tickers if re.search(rf"\b{re.escape(t)}\b", text)]
    if named or DATE_RE.search(text):
        return None, "names a holding or a date"
    if not tags:
        return None, "no tags: a lesson for every alert is a prompt change, not a lesson"
    ids = {t.case.alert_id for t in matching(dev, tags, "dev")}
    cites = sorted(set(x.get("cites") or []) & ids)
    if len(cites) < MIN_CITES:
        return None, f"cites {len(cites)} matching dev cases (need {MIN_CITES})"
    return {"text": text, "tags": tags, "cites": cites, "against": sorted(set(x.get("against") or []) & ids),
            "contradicts": [int(i) for i in x.get("contradicts") or []]}, None


def reflect(settings: Settings, dev: list[Tagged], base: dict[int, dict], live: list[dict], blocked: list[str],
            *, client=None, spend: Spend | None = None) -> tuple[list[dict], list[str]]:
    """One Opus call. Returns (clean candidates, reasons for refused ones)."""
    reply = providers.anthropic_message(
        model=OPUS, system=reflect_system(), content=reflect_prompt(settings, dev, base, live, blocked),
        purpose="lesson_round", effort="medium", max_tokens=16000, schema=REFLECT_SCHEMA, client=client,
        require_end_turn=True, ref=f"lessons:reflect-{datetime.now():%Y%m}")
    if spend is not None:
        spend.spent += reply.cost_usd or 0.0
    out, refused = [], []
    for x in (json.loads(reply.text).get("lessons") or [])[:MAX_CANDIDATES]:
        clean, why = lint_lesson(x, settings, dev)
        (out.append(clean) if clean else refused.append(f"{(x.get('text') or '')[:120]!r}: {why}"))
    return out, refused


# ------------------------------------------------------------------------------------------------ the round

@dataclass
class RoundReport:
    round: str
    cases: dict = field(default_factory=dict)
    noise: dict = field(default_factory=dict)
    proposed: list = field(default_factory=list)
    refused: list = field(default_factory=list)
    promoted: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    waiting: list = field(default_factory=list)
    rechecked: list = field(default_factory=list)
    retired: list = field(default_factory=list)
    lesson_set: str = "L0"
    spent_usd: float = 0.0
    budget_usd: float = 0.0
    stopped: str | None = None


def estimate(settings: Settings, tagged: list[Tagged], store: dict | None = None) -> dict:
    """Dollars for the next round: the baseline still missing, plus one round's reflection and gate runs."""
    store = load_runs() if store is None else store
    have1, have2 = results(store, "base", 1), results(store, "base", 2)
    miss1 = sum(t.case.alert_id not in have1 for t in tagged)
    miss2 = max(0, min(NOISE_N, len(tagged)) - len(have2))
    dev = sum(t.case.split == "dev" for t in tagged)
    test = len(tagged) - dev
    screen = MAX_CANDIDATES * min(dev, 25)          # a lesson's matching dev cases, at most about half of dev
    confirm = MAX_CANDIDATES * min(test, 18)        # upper bound: every candidate survives screening
    with db.connect() as conn:
        n_live = len(lessons.live_ids(conn))
    recheck = n_live * 10
    runs = {"baseline": miss1, "noise": miss2, "screen (max)": screen, "confirm (max)": confirm, "recheck": recheck}
    usd = {k: round(v * AGENT_USD, 2) for k, v in runs.items()} | {"reflection": REFLECT_USD}
    return {"runs": runs, "usd": usd, "total_usd": round(sum(usd.values()), 2)}


def _record_test_use(what: str) -> None:
    TEST_USES.parent.mkdir(parents=True, exist_ok=True)
    with TEST_USES.open("a") as f:
        f.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), "what": what}) + "\n")


def _pin_market(tags: dict, tagged: list[Tagged]) -> dict:
    """A lesson applies only in the market trend it was tested in (design: regime shift)."""
    if "market" in tags:
        return tags
    seen = sorted({t.tags["market"] for t in matching(tagged, tags)} - {"unknown"})
    return tags | ({"market": seen} if seen else {})


def run_round(settings: Settings, *, budget: float = DEFAULT_BUDGET, source: Path = cases_mod.SOURCE_DB,
              runner: Callable | None = None, client_factory: Callable | None = None, opus_client=None,
              reflect_fn: Callable | None = None, runs_path: Path = RUNS, round_id: str | None = None,
              setup_only: bool = False, prepared: tuple | None = None) -> RoundReport:
    """One monthly round. Lessons are written to the live database (lessons.py); runs to runs_path.
    `prepared` = (tagged cases, closes) skips loading them from `source` (tests); agent runs then use the
    current database instead of a work copy of `source`."""
    from .__main__ import closes_from
    rid = round_id or datetime.now().strftime("%Y-%m")
    rep = RoundReport(round=rid, budget_usd=budget)
    spend = Spend(budget)
    if prepared is None:
        work = cases_mod.work_db(source)
        with cases_mod.use_db(work):
            closes = closes_from(work)
        tagged = tag_cases(settings, cases_mod.load(settings, source), closes)
    else:
        work, (tagged, closes) = None, prepared
    rep.cases = cases_mod.summary([t.case for t in tagged])
    store = load_runs(runs_path)
    kw = dict(store=store, spend=spend, runner=runner, client_factory=client_factory, path=runs_path)

    def agent_runs(subset, variant, run, block):
        if work is None:
            run_variant(settings, subset, closes, variant=variant, run=run, block=block, **kw)
            return
        with cases_mod.use_db(work):
            run_variant(settings, subset, closes, variant=variant, run=run, block=block, **kw)

    conn = db.connect   # the lesson store is in the live database; only agent_runs switches to the work copy

    try:
        # 1. baseline and noise floor
        agent_runs(tagged, "base", 1, None)
        have1 = results(store, "base", 1)
        agent_runs([t for t in tagged if t.case.alert_id in have1][:NOISE_N], "base", 2, None)
        sd, pairs = noise_sd(settings, tagged, store)
        rep.noise = {"pairs": pairs, "sd": None if sd is None else round(sd, 4),
                     "floor_at_10": floor_for(sd, 10) and round(floor_for(sd, 10), 4),
                     "floor_at_20": floor_for(sd, 20) and round(floor_for(sd, 20), 4)}
        if setup_only:
            return _finish(rep, spend, runs_path, conn)
        base = results(store, "base", 1)

        # 2. re-check live lessons on newer matching test cases
        with conn() as c:
            live = lessons.all_lessons(c, "live")
        for x in live:
            since = (x["gate"].get("confirm") or {}).get("to") or ""
            new = matching(tagged, x["tags"], "test", after=since)
            if len(new) < RECHECK_MIN:
                continue
            agent_runs(new, f"L{x['id']}", 1, lessons.brief_block([x]))
            cmp = compare(settings, new, base, results(store, f"L{x['id']}", 1), sd)
            ok = cmp.get("n", 0) and cmp["gain"] > 0
            fails = 0 if ok else x["fails"] + 1
            gate = x["gate"] | {"recheck": cmp | {"round": rid}}
            with conn() as c:
                if fails >= RECHECK_FAILS:
                    lessons.update(c, x["id"], status="retired", fails=fails, gate=gate,
                                   note=f"failed the re-check {fails} rounds in a row ({rid})")
                    rep.retired.append({"id": x["id"], "text": x["text"], "why": "failed the re-check twice"})
                else:
                    lessons.update(c, x["id"], fails=fails, gate=gate)
            rep.rechecked.append({"id": x["id"], "n": cmp.get("n", 0), "gain": cmp.get("gain"), "ok": bool(ok)})

        # 3. reflect on dev only
        dev = [t for t in tagged if t.case.split == "dev"]
        with conn() as c:
            live, blocked = lessons.all_lessons(c, "live"), lessons.blocked_texts(c)
            waiting = lessons.all_lessons(c, "waiting")
        if spend.left < REFLECT_USD:
            raise BudgetSpent("not enough budget left for the reflection")
        props, refused = (reflect_fn or reflect)(settings, dev, base, live, blocked, client=opus_client, spend=spend)
        rep.refused = refused
        new_ids = []
        with conn() as c:
            for p in props:
                lid = lessons.add(c, round_=rid, text=p["text"], tags=p["tags"], cites=p["cites"],
                                  against=p["against"], prompt=agent.PROMPT_VERSION)
                new_ids.append((lid, p.get("contradicts") or []))
                rep.proposed.append({"id": lid, "text": p["text"], "tags": p["tags"], "cites": len(p["cites"])})
        # Contradicted live lessons are re-tested next round on all their test cases.
        # 4-5. screen and confirm: this round's candidates plus earlier ones still waiting for cases
        todo = [lid for lid, _ in new_ids] + [w["id"] for w in waiting]
        for lid in todo:
            with conn() as c:
                x = lessons.get(c, lid)
            _gate_one(settings, x, tagged, base, sd, store, agent_runs, conn, rep, rid)
        for lid, contra in new_ids:
            with conn() as c:
                if lessons.get(c, lid)["status"] == "live":
                    for old in contra:
                        o = lessons.get(c, old)
                        if o and o["status"] == "live" and o["id"] != lid:
                            lessons.update(c, old, gate=o["gate"] | {"confirm": (o["gate"].get("confirm") or {})
                                                                      | {"to": ""}},
                                           note=f"contradicted by lesson {lid}; re-tested next round")
    except BudgetSpent as exc:
        rep.stopped = str(exc)
    return _finish(rep, spend, runs_path, conn)


def _gate_one(settings, x, tagged, base, sd, store, agent_runs, conn, rep, rid) -> None:
    dev_m, test_m = matching(tagged, x["tags"], "dev"), matching(tagged, x["tags"], "test")
    if len(dev_m) < MIN_DEV or len(test_m) < MIN_TEST:
        why = f"{len(dev_m)} dev / {len(test_m)} test cases match (need {MIN_DEV} / {MIN_TEST})"
        with conn() as c:
            lessons.update(c, x["id"], status="waiting", note=why)
        rep.waiting.append({"id": x["id"], "text": x["text"], "why": why})
        return
    block = lessons.brief_block([x])
    agent_runs(dev_m, f"L{x['id']}", 1, block)
    scr = compare(settings, dev_m, base, results(store, f"L{x['id']}", 1), sd)
    checks = screen_checks(scr) if scr.get("n") else [("dev answers", False, "no answers came back")]
    if not passed(checks):
        with conn() as c:
            lessons.update(c, x["id"], status="rejected", gate={"screen": scr}, note="screen: " + failed(checks))
        rep.rejected.append({"id": x["id"], "text": x["text"], "why": "dev screen: " + failed(checks)})
        return
    _record_test_use(f"lessons round {rid}: lesson {x['id']} on {len(test_m)} test cases")
    agent_runs(test_m, f"L{x['id']}", 1, block)
    conf = compare(settings, test_m, base, results(store, f"L{x['id']}", 1), sd)
    conf |= {"to": max(t.case.date for t in test_m)}
    checks = gate_checks(conf) if conf.get("n") else [("test answers", False, "no answers came back")]
    gate = {"screen": scr, "confirm": conf, "checks": [list(c) for c in checks]}
    if not passed(checks):
        with conn() as c:
            lessons.update(c, x["id"], status="rejected", gate=gate, note="test gate: " + failed(checks))
        rep.rejected.append({"id": x["id"], "text": x["text"], "why": "test gate: " + failed(checks)})
        return
    margin = round(conf["gain"] - conf["floor"], 4)
    tags = _pin_market(x["tags"], dev_m + test_m)
    with conn() as c:
        live = lessons.all_lessons(c, "live")
        if len(live) >= lessons.MAX_LIVE:
            weakest = min(live, key=lambda y: (y.get("margin") or 0, -y["id"]))
            if (weakest.get("margin") or 0) >= margin:
                lessons.update(c, x["id"], status="waiting", gate=gate, margin=margin,
                               note=f"passed, but {lessons.MAX_LIVE} lessons are live with larger margins")
                rep.waiting.append({"id": x["id"], "text": x["text"], "why": "passed; the live set is full"})
                return
            lessons.update(c, weakest["id"], status="retired", note=f"replaced by lesson {x['id']} ({rid})")
            rep.retired.append({"id": weakest["id"], "text": weakest["text"], "why": f"replaced by {x['id']}"})
        lessons.update(c, x["id"], status="live", gate=gate, margin=margin, tags=tags, fails=0, note=None)
    rep.promoted.append({"id": x["id"], "text": x["text"], "margin": margin, "n_test": conf["n"]})


def _finish(rep: RoundReport, spend: Spend, runs_path: Path, conn) -> RoundReport:
    rep.spent_usd = round(spend.spent, 2)
    with conn() as c:
        rep.lesson_set = lessons.current_version(c)
    out = runs_path.parent / "rounds"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{rep.round}.json").write_text(json.dumps(rep.__dict__, indent=1, default=str))
    return rep


# ------------------------------------------------------------------------------------------------ monthly job

def rounds_cfg(settings: Settings) -> dict:
    d = {"enabled": False, "time": "09:00", "budget_usd": DEFAULT_BUDGET}
    return d | ((settings.raw.get("learning") or {}).get("rounds") or {})


def monthly(settings: Settings, dry_run: bool = False) -> dict:
    """The scheduled round (first Saturday of the month): run it, then email what happened."""
    from retire import notify
    cfg = rounds_cfg(settings)
    rep = run_round(settings, budget=float(cfg["budget_usd"]))
    html = notify.render("lesson_round.html", r=rep, lessons_on=lessons.on(settings))
    n = len(rep.promoted)
    subject = (f"Lessons round {rep.round}: {len(rep.proposed)} proposed, {n} passed"
               + (f", {len(rep.retired)} retired" if rep.retired else "") + f" (${rep.spent_usd:.2f})")
    where = notify.deliver(subject, html, kind=f"lessons-{rep.round}", dry_run=dry_run)
    return {"status": "ok", "round": rep.round, "proposed": len(rep.proposed), "promoted": n,
            "retired": len(rep.retired), "spent_usd": rep.spent_usd, "stopped": rep.stopped, "result": where}
