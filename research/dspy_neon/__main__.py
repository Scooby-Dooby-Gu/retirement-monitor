"""CLI for the Neon prompt optimisation. Free commands run in the app's .venv; paid ones need .venv-dspy and --yes.

  .venv/bin/python -m research.dspy_neon splits                 dev/test cases after Neon's cutoff (free)
  .venv/bin/python -m research.dspy_neon baselines              the metric on rules and stored calls (free)
  .venv-dspy/bin/python -m research.dspy_neon estimate --target agent --max-metric-calls 300
  .venv-dspy/bin/python -m research.dspy_neon eval --target agent --split dev --budget 5 --yes
  .venv-dspy/bin/python -m research.dspy_neon optimize --target agent --max-metric-calls 300 --budget 20 --yes

Gated lessons (lesson_round.py; the monthly job runs the same round):
  .venv/bin/python -m research.dspy_neon lessons-show           the lesson store and set version (free)
  .venv/bin/python -m research.dspy_neon lessons-estimate       $ for the next round (free)
  .venv/bin/python -m research.dspy_neon lessons-setup --budget 8 --yes    baseline + noise floor only
  .venv/bin/python -m research.dspy_neon lessons-round --budget 10 --yes   one full round

`optimize` learns on dev only (its earlier part trains, its later part validates) and writes the best prompt to
data/dspy/runs/<time>/; it never edits retire/. The test split is for one final check of a chosen prompt:
`eval --split test` needs --final and records each use in data/dspy/test_uses.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from retire import agent, db, decide
from retire.config import DATA_DIR, load_settings

from . import cases as cases_mod
from . import metric

RUNS = DATA_DIR / "dspy" / "runs"
TEST_USES = DATA_DIR / "dspy" / "test_uses.jsonl"
TRAIN_SHARE = 0.6                 # of dev: the earlier part trains, the later part validates

# Rough costs per call, from logged runs (memory: llm-api-access). Estimates only; the agent's batch client caps spend.
COST = {"agent": 0.04,            # one Neon investigation through the Batch API (about $0.08 interactive)
        "oneshot": 0.02,          # one Neon call, effort low
        "reflection": 0.25}       # one Opus rewrite of the prompt (long prompt plus a few traces in, prompt out)
CALLS_PER_REFLECTION = 10         # GEPA: a minibatch on the parent and child plus validation, per proposal


def closes_from(path: Path) -> pd.DataFrame:
    with cases_mod.use_db(path), db.connect() as conn:
        rows = conn.execute("SELECT symbol, date, close FROM prices").fetchall()
    c = pd.DataFrame([tuple(r) for r in rows], columns=["symbol", "date", "close"]).pivot(
        index="date", columns="symbol", values="close")
    c.index = pd.to_datetime(c.index)
    return c.sort_index()


def train_val(dev: list) -> tuple[list, list]:
    dev = sorted(dev, key=lambda c: (c.date, c.alert_id))
    k = max(1, int(len(dev) * TRAIN_SHARE))
    return dev[:k], dev[k:]


def estimate(target: str, calls: int, reflect: bool = True) -> dict:
    refl = calls // CALLS_PER_REFLECTION if reflect else 0
    run = calls * COST[target]
    return {"metric_calls": calls, "model_runs_usd": round(run, 2), "reflections": refl,
            "reflection_usd": round(refl * COST["reflection"], 2), "total_usd": round(run + refl * COST["reflection"], 2)}


def cmd_splits(settings, args) -> None:
    cs = cases_mod.load(settings, Path(args.db))
    print(f"Neon clean from {cases_mod.clean_start(settings)} (cutoff + 1 grey month)")
    print(json.dumps(cases_mod.summary(cs), indent=1))
    tr, va = train_val([c for c in cs if c.split == "dev"])
    print(f"optimize uses dev only: train {len(tr)} ({tr[0].date}..{tr[-1].date}), "
          f"validate {len(va)} ({va[0].date}..{va[-1].date})" if tr and va else "too few dev cases")


def cmd_baselines(settings, args) -> None:
    """Score rules and any calls already stored in the test database, at no cost: sets the bar before optimising."""
    cs = cases_mod.load(settings, Path(args.db))
    with cases_mod.use_db(Path(args.db)), db.connect() as conn:
        stored = [dict(r) for r in conn.execute("SELECT alert_id, model, decision, sell_fraction, p_sell "
                                               "FROM decisions WHERE decision IS NOT NULL")]
    by_model: dict[str, dict] = {}
    for d in stored:
        by_model.setdefault(d["model"], {})[d["alert_id"]] = d
    rules = {"always HOLD": lambda c: ("HOLD", 0.0), "always SELL": lambda c: ("SELL", 1.0),
             "sell drops": lambda c: ("SELL", 1.0) if c.move_pct < 0 else ("HOLD", 0.0),
             "perfect hindsight": lambda c: ("SELL", 1.0) if c.loss_below_alert_pct >= metric.BIG_DROP_PCT
             else ("HOLD", 0.0)}
    print(f"{'model':24} {'split':5} {'n':>3} {'score':>6} {'big drops sold':>15} {'false alarms':>12} {'actions':>8}")
    for split in ("dev", "test"):
        sc = [c for c in cs if c.split == split]
        for name, fn in rules.items():
            _line(settings, name, split, [(c, *fn(c), None) for c in sc])
        for model, calls in sorted(by_model.items()):
            got = [(c, calls[c.alert_id]["decision"], _frac(calls[c.alert_id]), calls[c.alert_id]["p_sell"])
                   for c in sc if c.alert_id in calls]
            if got:
                _line(settings, model, split, got)
    print("\nscore: mean per-alert risk score (metric.py). Stored models cover only the alerts they answered, so "
          "compare them with the rules on the same alerts before reading much into a gap.")


def _frac(d: dict) -> float:
    return 1.0 if d["decision"] == "SELL" else (0.0 if d["decision"] == "HOLD" else float(d["sell_fraction"] or 0.5))


def _line(settings, name: str, split: str, calls: list) -> None:
    rows = [cases_mod.row_for(c, settings, name, dec, f, p) for c, dec, f, p in calls]
    big = [r for r in rows if r["loss_below_alert_pct"] >= metric.BIG_DROP_PCT]
    acted = [r for r in rows if r["sell_fraction"] > 0]
    false = [r for r in acted if r["fwd_return_pct"] > 0]
    print(f"{name:24} {split:5} {len(rows):3d} {metric.mean_score(rows):6.3f} "
          f"{sum(r['sell_fraction'] > 0 for r in big):>7d} of {len(big):<5d} {len(false):12d} {len(acted):8d}")


def _paid(args, target: str, calls: int, reflect: bool = True) -> None:
    est = estimate(target, calls, reflect)
    print(f"estimate: {json.dumps(est)}; budget ${args.budget:.2f}")
    if est["total_usd"] > args.budget * 1.5:
        sys.exit("the estimate is well over the budget; raise --budget or lower the calls")
    if not args.yes:
        sys.exit("this spends money on model calls; add --yes to run it")


def _record_test_use(args, what: str) -> None:
    TEST_USES.parent.mkdir(parents=True, exist_ok=True)
    prior = TEST_USES.read_text().strip().splitlines() if TEST_USES.exists() else []
    if prior:
        print(f"warning: the test split has been used {len(prior)} time(s) before; each look makes it less of a test")
    with TEST_USES.open("a") as f:
        f.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), "what": what}) + "\n")


def cmd_estimate(settings, args) -> None:
    print(json.dumps(estimate(args.target, args.max_metric_calls), indent=1))


def cmd_eval(settings, args) -> None:
    """The current live prompt (or --prompt FILE for the agent) on one split: the score to beat."""
    cs = [c for c in cases_mod.load(settings, Path(args.db)) if c.split == args.split][: args.limit]
    if args.split == "test" and not args.final:
        sys.exit("the test split is for one final check of a chosen prompt: add --final")
    _paid(args, args.target, len(cs), reflect=False)
    if args.split == "test":
        _record_test_use(args, f"eval {args.target} {args.prompt or 'live prompt'}")
    out_dir = _run_dir(f"eval-{args.target}-{args.split}")
    if args.target == "agent":
        from .agent_adapter import COMPONENT, NeonAgentAdapter
        work = cases_mod.work_db(Path(args.db))
        seed = agent.base_prompt()
        text = Path(args.prompt).read_text() if args.prompt else seed
        with cases_mod.use_db(work):
            ad = NeonAgentAdapter(settings, closes_from(work), seed, budget_usd=args.budget,
                                  use_batch=not args.interactive)
            res = ad.evaluate(cs, {COMPONENT: text}, capture_traces=True)
        scores, spent = res.scores, ad.spent
        (out_dir / "calls.jsonl").write_text("\n".join(json.dumps(x, default=str) for x in ad.log) + "\n")
        (out_dir / "feedback.txt").write_text("\n\n".join(f"alert {t['case'].alert_id} {t['case'].ticker} "
                                                          f"{t['case'].date}: {t['feedback']}"
                                                          for t in res.trajectories))
    else:
        import dspy
        from . import oneshot
        dspy.configure(lm=oneshot.neon_lm(settings))
        ex = oneshot.examples(settings, cs, closes_from(Path(args.db)))
        prog, m = oneshot.program(), oneshot.make_metric(settings)
        scores = [float(m(e, prog(alert=e.alert)).score) for e in ex]
        spent = None
    mean = sum(scores) / len(scores) if scores else float("nan")
    (out_dir / "result.json").write_text(json.dumps({"target": args.target, "split": args.split, "n": len(scores),
                                                     "mean_score": mean, "spent_usd": spent}, indent=1))
    print(f"{args.target} on {args.split}: mean risk score {mean:.3f} over {len(scores)} alerts"
          + (f", spent ${spent:.2f}" if spent is not None else "") + f"\nsaved in {out_dir}")


def cmd_optimize(settings, args) -> None:
    """GEPA on the dev split only. Writes the best prompt and the run log; changes nothing in retire/."""
    dev = [c for c in cases_mod.load(settings, Path(args.db)) if c.split == "dev"]
    train, val = train_val(dev)
    _paid(args, args.target, args.max_metric_calls)
    out_dir = _run_dir(f"gepa-{args.target}")
    if args.target == "agent":
        import gepa
        from .agent_adapter import COMPONENT, REFLECTION_TEMPLATE, NeonAgentAdapter
        work = cases_mod.work_db(Path(args.db))
        seed = agent.base_prompt()
        with cases_mod.use_db(work):
            ad = NeonAgentAdapter(settings, closes_from(work), seed, budget_usd=args.budget,
                                  use_batch=not args.interactive)
            res = gepa.optimize(seed_candidate={COMPONENT: seed}, trainset=train, valset=val, adapter=ad,
                                reflection_lm="anthropic/claude-opus-5-5", reflection_prompt_template=REFLECTION_TEMPLATE,
                                reflection_minibatch_size=args.minibatch, max_metric_calls=args.max_metric_calls,
                                run_dir=str(out_dir / "gepa"), seed=0, raise_on_exception=False)
        best = res.best_candidate[COMPONENT]
        (out_dir / "calls.jsonl").write_text("\n".join(json.dumps(x, default=str) for x in ad.log) + "\n")
        info = {"val_scores": res.val_aggregate_scores, "best_idx": res.best_idx, "spent_usd": round(ad.spent, 2)}
    else:
        import dspy
        from . import oneshot
        dspy.configure(lm=oneshot.neon_lm(settings))
        closes = closes_from(Path(args.db))
        opt = dspy.GEPA(metric=oneshot.make_metric(settings), max_metric_calls=args.max_metric_calls,
                        reflection_lm=oneshot.reflection_lm(), reflection_minibatch_size=args.minibatch,
                        log_dir=str(out_dir / "gepa"), seed=0)
        prog = opt.compile(oneshot.program(), trainset=oneshot.examples(settings, train, closes),
                           valset=oneshot.examples(settings, val, closes))
        best = prog.signature.instructions
        info = {}
    (out_dir / "best_prompt.txt").write_text(best)
    (out_dir / "seed_prompt.txt").write_text(agent.base_prompt() if args.target == "agent" else
                                             decide.system_prompt())
    (out_dir / "result.json").write_text(json.dumps({"target": args.target, "train": len(train), "val": len(val)}
                                                    | info, indent=1, default=str))
    print(f"best prompt and log in {out_dir}. Check it on dev with eval --prompt, read it, and only then consider "
          "one --final look at the test split.")


def _lesson_cases(settings, args):
    from . import lesson_round
    work = cases_mod.work_db(Path(args.db))
    with cases_mod.use_db(work):
        closes = closes_from(work)
    return lesson_round.tag_cases(settings, cases_mod.load(settings, Path(args.db)), closes)


def cmd_lessons_show(settings, args) -> None:
    from retire import lessons
    from . import lesson_round
    with db.connect() as conn:
        rows, version = lessons.all_lessons(conn), lessons.current_version(conn)
    print(f"lesson set {version}; shown to the agent: {lessons.on(settings)} (config learning.lessons)")
    for x in rows:
        print(f"#{x['id']} [{x['status']}] round {x['round']} margin {x['margin']} tags {json.dumps(x['tags'])}\n"
              f"    {x['text']}" + (f"\n    note: {x['note']}" if x.get("note") else ""))
    store = lesson_round.load_runs()
    tagged = _lesson_cases(settings, args)
    sd, pairs = lesson_round.noise_sd(settings, tagged, store)
    print(f"baseline answers: {len(lesson_round.results(store, 'base', 1))} of {len(tagged)} cases; noise pairs "
          f"{pairs}" + (f", sd {sd:.3f}, floor on 10 cases {lesson_round.floor_for(sd, 10):.3f}" if sd is not None
                        else " (not enough to measure yet)"))


def cmd_lessons_estimate(settings, args) -> None:
    from . import lesson_round
    print(json.dumps(lesson_round.estimate(settings, _lesson_cases(settings, args)), indent=1))


def cmd_lessons_round(settings, args) -> None:
    from dataclasses import asdict
    from . import lesson_round
    est = lesson_round.estimate(settings, _lesson_cases(settings, args))
    setup = args.cmd == "lessons-setup"
    need = sum(v for k, v in est["usd"].items() if k in ("baseline", "noise")) if setup else est["total_usd"]
    print(f"estimate ${need:.2f} (upper bound); budget ${args.budget:.2f}")
    if not args.yes:
        sys.exit("this spends money on model calls; add --yes to run it")
    rep = lesson_round.run_round(settings, budget=args.budget, source=Path(args.db), setup_only=setup)
    print(json.dumps(asdict(rep), indent=1, default=str))


def _run_dir(name: str) -> Path:
    d = RUNS / f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m research.dspy_neon", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=str(cases_mod.SOURCE_DB), help="test database with the alerts (never retire.db)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("splits")
    sub.add_parser("baselines")
    e = sub.add_parser("estimate")
    e.add_argument("--target", choices=["agent", "oneshot"], default="agent")
    e.add_argument("--max-metric-calls", type=int, default=300)
    for name in ("eval", "optimize"):
        q = sub.add_parser(name)
        q.add_argument("--target", choices=["agent", "oneshot"], default="agent")
        q.add_argument("--budget", type=float, required=True, help="US$ cap (enforced for the agent's batch runs)")
        q.add_argument("--yes", action="store_true", help="confirm spending money on model calls")
        q.add_argument("--interactive", action="store_true", help="agent: normal API calls instead of the Batch API")
        if name == "eval":
            q.add_argument("--split", choices=["dev", "test"], default="dev")
            q.add_argument("--final", action="store_true", help="allow the test split (recorded)")
            q.add_argument("--limit", type=int)
            q.add_argument("--prompt", help="agent: a candidate system prompt file instead of the live one")
        else:
            q.add_argument("--max-metric-calls", type=int, default=300)
            q.add_argument("--minibatch", type=int, default=4)
    sub.add_parser("lessons-show")
    sub.add_parser("lessons-estimate")
    for name in ("lessons-setup", "lessons-round"):
        q = sub.add_parser(name)
        q.add_argument("--budget", type=float, required=True, help="US$ cap for the whole round")
        q.add_argument("--yes", action="store_true", help="confirm spending money on model calls")
    args = p.parse_args(argv)
    settings = load_settings()
    {"splits": cmd_splits, "baselines": cmd_baselines, "estimate": cmd_estimate, "eval": cmd_eval,
     "optimize": cmd_optimize, "lessons-show": cmd_lessons_show, "lessons-estimate": cmd_lessons_estimate,
     "lessons-setup": cmd_lessons_round, "lessons-round": cmd_lessons_round}[args.cmd](settings, args)


if __name__ == "__main__":
    main()
