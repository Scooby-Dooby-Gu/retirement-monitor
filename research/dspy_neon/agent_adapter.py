"""GEPA adapter for the Neon agent: the component it evolves is the agent's system prompt (agent.base_prompt).

The research brief that agent.system_prompt appends stays as it is: its cited sources are the owner's rule
(memory: every claim given to a model cites a paper or our backtest), so the optimiser never edits it. The tools,
the answer schema, the sizing code and the loop are the live ones (agent.investigate), run on past alerts with the
same look-ahead guards as `retire agent-backtest` (prices cut at the alert date, only the news known then).
Nothing is written to the alerts, decisions or plans tables; model calls are logged to the usual llm_log.

Guards against overfitting a small set, before any money is spent on a candidate:
  - a candidate that names a holding's ticker or a date, or grows past MAX_GROWTH x the seed's length, scores 0
    on every case without being run (it has learnt the cases, not a rule);
  - the reflection prompt (REFLECTION_TEMPLATE) asks for general rules only and to keep the prompt's structure;
  - spend is capped across the whole run (budget_usd), through the Batch API at half price by default.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from retire import agent, batch, briefing, decide, news_prior
from retire.config import Settings

from . import cases as cases_mod
from . import metric

COMPONENT = "system_prompt"
MAX_GROWTH = 1.3            # a candidate may be at most 30% longer than the seed prompt
DATE_RE = re.compile(r"\b20\d\d-\d\d(-\d\d)?\b|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2}, 20\d\d\b")

REFLECTION_TEMPLATE = """You are improving the system prompt of a risk-management agent for a family's retirement \
portfolio. The agent reviews one alert (a holding's unusual price move), looks things up with tools, and proposes \
HOLD, TRIM or SELL with a sizing method chosen from a fixed list; code computes the shares. Its job is to protect \
against large, lasting losses and concentration, not to trade for profit. Most alerts need no action.

The current system prompt:
```
<curr_param>
```

Below are alerts it reviewed with this prompt: what it saw, what it decided and why, and feedback on how that call \
worked out over the next 20 trading days, scored as a risk manager (a missed big drop costs most; a sale on noise or \
ahead of a rebound costs less, but still costs).
```
<side_info>
```

Write an improved system prompt. Rules:
- Draw general lessons about how to weigh evidence and when action is warranted. Never name a ticker, company, date \
or specific event from the examples, and never encode what a particular stock did later: the prompt must work on \
alerts it has not seen.
- These are a handful of cases. Change only what several of them point to; leave the rest of the prompt as it is.
- Keep its structure, the tool workflow, the sizing rules, the 20-day horizon, the risk-manager framing and the \
plain-language instruction. Do not make it longer than it needs to be.
Return only the new prompt between ``` blocks."""


@dataclass
class Outcome:
    alert_id: int
    decision: str | None = None
    sell_fraction: float = 0.0
    p_lower: float | None = None
    reasoning: str = ""
    key_facts: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    brief: str = ""
    cost_usd: float = 0.0
    error: str | None = None


def lint(candidate: str, seed: str, tickers: list[str]) -> str | None:
    """Why a candidate prompt must not be run (it has learnt cases rather than rules), or None if it may."""
    named = sorted({t for t in tickers if re.search(rf"\b{re.escape(t)}\b", candidate) and
                    not re.search(rf"\b{re.escape(t)}\b", seed)})
    if named:
        return f"the prompt names holdings ({', '.join(named)}): it must state general rules"
    if DATE_RE.search(candidate) and not DATE_RE.search(seed):
        return "the prompt names a date: it must state general rules"
    if len(candidate) > MAX_GROWTH * len(seed):
        return f"the prompt grew to {len(candidate)} characters, over {MAX_GROWTH}x the original's {len(seed)}"
    return None


def run_case(settings: Settings, case: cases_mod.Case, closes: pd.DataFrame, client=None, tag: str = "",
             lessons_block: str | None = None, ref: str = "gepa") -> Outcome:
    """The live agent on one past alert, as agent.review_alert does in backfill mode, minus every database write.
    `lessons_block` (lessons.brief_block) is added to the brief where a live alert shows its matching lessons."""
    a = case.alert
    ctx = decide.build_context(settings, a, closes)
    tri = json.loads(a["triage"]) if a["triage"] else {}
    box = agent.Toolbox(settings, closes, cutoff=a["date"], alert_items=(tri or {}).get("items") or [],
                        prices={a["ticker"]: ctx["price"]})
    reasons = [briefing.EVERY_ALERT]
    prior = news_prior.prior(a["raw_pct"], news_prior._triage_llm(a["triage"]))
    brief = agent.alert_brief(ctx, reasons, news_prior.brief_line(prior),
                              briefing.context_lines(settings, ctx, closes, reasons, live=False), lessons_block)
    out = agent.investigate(settings, brief, box, run_ref=f"{ref}{tag}:{a['id']}-{int(time.time())}",
                            alert_id=a["id"], client=client)
    ans = out["answer"]
    return Outcome(alert_id=a["id"], decision=ans.decision, sell_fraction=agent.sell_fraction(ans, a["ticker"], box),
                   p_lower=ans.p_lower, reasoning=ans.reasoning, key_facts=list(ans.key_facts),
                   tools=[x.get("tool") or x.get("name", "") for x in box.log], brief=brief,
                   cost_usd=out.get("cost_usd", 0.0))


class NeonAgentAdapter:
    """gepa.GEPAAdapter for the agent's system prompt. DataInst = cases.Case; RolloutOutput = Outcome."""

    _lock = threading.Lock()    # agent.base_prompt is module state: one candidate at a time

    def __init__(self, settings: Settings, closes: pd.DataFrame, seed: str, *, budget_usd: float,
                 use_batch: bool = True, runner: Callable[..., Outcome] = run_case,
                 client_factory: Callable[[float], Any] | None = None):
        self.s, self.closes, self.seed = settings, closes, seed
        self.budget, self.spent = budget_usd, 0.0
        self.use_batch, self.runner = use_batch, runner
        self.client_factory = client_factory or (lambda left: batch.BatchClient(left))
        self.tickers = list(settings.tickers)
        self.log: list[dict] = []           # one line per evaluated case, for the run directory

    # -- GEPA protocol ------------------------------------------------------------------------------------
    def evaluate(self, batch_cases: list, candidate: dict[str, str], capture_traces: bool = False):
        from gepa import EvaluationBatch

        text = candidate[COMPONENT]
        tag = hashlib.sha1(text.encode()).hexdigest()[:8]
        problem = lint(text, self.seed, self.tickers)
        if problem:
            outs = [Outcome(alert_id=c.alert_id, error=f"not run: {problem}") for c in batch_cases]
        else:
            outs = self._run(batch_cases, text, tag)
        scores, traces = [], []
        for c, o in zip(batch_cases, outs):
            if o.error or o.decision is None:
                s, fb = 0.0, f"Score 0. The run failed or was refused: {o.error}"
            else:
                s, fb = metric.score(cases_mod.row_for(c, self.s, "candidate", o.decision, o.sell_fraction,
                                                       o.p_lower))
            scores.append(s)
            traces.append({"case": c, "outcome": o, "feedback": fb})
            self.log.append({"candidate": tag, "alert_id": c.alert_id, "split": c.split, "decision": o.decision,
                             "sell_fraction": o.sell_fraction, "score": s, "error": o.error,
                             "cost_usd": round(o.cost_usd, 4)})
        return EvaluationBatch(outputs=outs, scores=scores, trajectories=traces if capture_traces else None)

    def make_reflective_dataset(self, candidate: dict[str, str], eval_batch, components_to_update: list[str]):
        rows = []
        for t in eval_batch.trajectories or []:
            c, o = t["case"], t["outcome"]
            rows.append({
                "Inputs": {"alert": f"{'drop' if c.move_pct < 0 else 'rise'} of {abs(c.move_pct):.1f}% "
                                    f"(the brief the agent read follows)", "brief": o.brief[:2500]},
                "Generated Outputs": {"decision": o.decision, "share_sold": o.sell_fraction,
                                      "p_lower": o.p_lower, "reasoning": o.reasoning, "key_facts": o.key_facts,
                                      "tools_used": o.tools} if not o.error else {"error": o.error},
                "Feedback": t["feedback"],
            })
        return {k: rows for k in components_to_update}

    # -- running ------------------------------------------------------------------------------------------
    def _run(self, batch_cases: list, text: str, tag: str) -> list[Outcome]:
        left = self.budget - self.spent
        if left <= 0:
            return [Outcome(alert_id=c.alert_id, error="budget spent") for c in batch_cases]
        with self._lock:
            saved = agent.base_prompt
            agent.base_prompt = lambda p=None: text
            try:
                if self.use_batch:
                    client = self.client_factory(left)
                    res = client.run([(lambda cl, c=c: self.runner(self.s, c, self.closes, cl, tag))
                                      for c in batch_cases])
                    self.spent += getattr(client, "spent", 0.0)
                else:
                    res = []
                    for c in batch_cases:
                        try:
                            res.append(self.runner(self.s, c, self.closes, None, tag))
                        except Exception as exc:  # noqa: BLE001
                            res.append(exc)
                    self.spent += sum(r.cost_usd for r in res if isinstance(r, Outcome))
            finally:
                agent.base_prompt = saved
        return [r if isinstance(r, Outcome) else Outcome(alert_id=c.alert_id, error=str(r)[:300])
                for c, r in zip(batch_cases, res)]
