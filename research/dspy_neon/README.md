# DSPy / GEPA for the Neon prompts

Research tooling to tune the Neon agent's system prompt (and the one-shot SELL/HOLD prompt) against a risk
metric. It never edits `retire/`: an optimised prompt is written to `data/dspy/runs/<time>/best_prompt.txt`, for a
person to read and, if it holds up, to adopt as a new prompt version by hand.

## Criteria (agreed 2026-12-19, revisit later)

The owner kept these as they are "for now" on 2026-12-19. Revisit them before the first paid run, and again at the
review point below. The code is in `metric.py` (weights) and `cases.py` (cutoff and splits).

**What the score is for.** The agent is a risk manager, not a trader (owner, 2026-12-19). The score rewards
avoiding large losses and penalises unnecessary selling. It never rewards return or hit rate.

**The score for one alert** (0 to 1, over the next 20 trading days):

| situation | score | why |
|---|---|---|
| Big drop: the stock fell **15% or more below the alert price** while held | the share sold (HOLD 0, SELL 1, TRIM f is f) | the loss the agent exists to prevent; 15% is the backtest scorecard's `BIG_DROP_PCT` |
| Otherwise, start at 1 and subtract any of: | | |
| False alarm: sold part f, the stock then rose r% | up to **0.5** x f (full at r of 10% or more) | a missed big drop costs **1**, a sale before a rebound at most **0.5**: the **2:1 ratio**, "a deep loss counts more than a missed rebound" |
| Sale on noise: sold part f, the stock never fell 5% below the alert price | **0.15** x f | the prompt says "selling on noise is not" an acceptable cost |
| Unprotected dip: the part kept fell 5–15% below the alert price | up to **0.3** x the part kept | a mild cost for a real but non-catastrophic loss |
| A holding or sector limit was already broken, selling this holding would fix it, and the call left it broken | **0.2** | concentration; a sector over its limit that this one holding can't fix costs nothing |

The drop is measured **below the alert price**, not peak to trough. A sale at the alert price can only avoid losses
below that price. Measured peak to trough, a stock that rose 30% and gave back 15% counts as a big drop, and under
that measure "always SELL" scored best on dev (0.78, against 0.56 for always HOLD).

**Which alerts.** Only alerts **from 2026-05-01**: Neon's training cutoff (2026-03-31, config
`backtest.knowledge_cutoffs`) plus one grey month. Neon remembers earlier prices (research/memory_probe.py). Only
emailed alerts whose 20 days have passed are used.

**Splits, by date.** Dev is the **52** alerts from 2026-05-01 to 08-06. Within dev, the optimiser trains on the
first 31 (to 06-29) and validates on the last 21. Test is the **37** alerts from 2026-08-07 to 11-18. The optimiser
never sees test.

**Guardrails**
- Test is scored **once**, for a chosen prompt (`--final`). Every use is logged in `data/dspy/test_uses.jsonl`.
- Candidates that name a holding or a date, or grow more than **1.3x** the original prompt's length, score 0
  without being run.
- Only `agent.base_prompt` is tuned. The research brief and its citations are never edited.
- **Noise floor.** On these set sizes the mean score's standard error is about **0.04 to 0.07**. Adopt a new
  prompt only if all three hold:
  - it beats the live prompt on test by more than **0.05**;
  - the scorecard's big drops sold do not go down;
  - false alarms do not clearly rise.
  Anything smaller is noise.
- Adopting a prompt is done by hand as a new prompt version (`risk-2`). Nothing here writes to `retire/`.

**Baselines on these criteria** (free, `baselines`, 2026-12-19):

| | dev (52) | test (37) |
|---|---|---|
| always HOLD | 0.74 | 0.63 |
| always SELL | 0.69 | 0.82 |
| sell every drop | 0.71 | 0.77 |
| momentum rule | 0.74 | 0.76 |
| perfect hindsight | 0.95 | 0.90 |

Test (August to November) was mostly a falling period, so selling everything scores well there. A tuned prompt
that just learns to sell more would look good on test without being a better risk manager. Check its action
rate against the "actions" column.

**When to revisit**
- Before the first paid `eval` or `optimize`: confirm the 2:1 ratio and the 15% threshold.
- At about **200 post-cutoff alerts** (89 on 2026-12-19): rebuild the splits, rerun `baselines`, and only then
  consider optimising the decision prompts in earnest.
- When the agent's model or prompt version changes: add its cutoff to config, and the alert window moves with it.

## Set up (once)

DSPy pins its own LiteLLM and friends, so it lives in its own environment next to the app's `.venv`:

```bash
python3.14 -m venv .venv-dspy
.venv/bin/pip freeze > /tmp/base.txt && .venv-dspy/bin/pip install -r /tmp/base.txt
.venv-dspy/bin/pip install -r research/dspy_neon/requirements.txt
```

## Commands

| command | cost | what |
|---|---|---|
| `splits` | free | post-cutoff cases in `data/evalset.db`, dev/test by date |
| `baselines` | free | the metric on always-HOLD, always-SELL, sell-drops, hindsight, and calls already stored |
| `estimate --target agent --max-metric-calls 300` | free | rough $ for a GEPA run |
| `eval --target agent --split dev --budget 3 --yes` | ~$2 | the live prompt on dev: the score to beat |
| `optimize --target agent --max-metric-calls 300 --budget 20 --yes` | ~$20 | GEPA on dev (train 31 / validate 21) |
| `eval --split test --final --prompt best_prompt.txt ...` | ~$1.5 | one final check; every use is recorded |

Run as `.venv-dspy/bin/python -m research.dspy_neon <command>` (the free ones also work with `.venv`).

## Guards

- Only alerts after Neon's knowledge cutoff plus a grey month (2026-05-01 on): it remembers earlier prices.
- Dev and test are split by date; optimisation never sees test.
- The research brief and its citations are never edited; only `agent.base_prompt` is.
- A candidate that names a holding, a date, or grows past 1.3x the original is scored 0 without being run.
- Agent runs go through the Batch API (half price) under a dollar cap; nothing is written to the alert tables.
- The metric's weights (metric.py) are a choice: check `baselines` before trusting a gain.

## Gated lessons (`lesson_round.py`, added 2026-12-20)

The monthly round from the design doc "Self-improving lessons loop for the Neon agent" (2026-12-18), on these
cases and this metric. Lessons are stored in the live database (`retire/lessons.py`, table `lesson_rules`) and
reach the agent only after passing the gate, and only when config `learning.lessons` is on.

| step | what | cost |
|---|---|---|
| baseline | the live brief (no lessons) once on every case, stored in `data/lessons/runs.jsonl` by prompt version | 89 runs, ~$3.6, once |
| noise | the same brief a second time on up to 60 cases; floor = 2 x sd(per-case score difference) / sqrt(n) | 60 runs, ~$2.4, once |
| re-check | each live lesson on matching test cases newer than its confirmation; two fails in a row retire it | ~10 runs per live lesson |
| reflect | one Opus call (effort medium) on the **dev** cases only, anonymised and grouped by tag; at most 3 lessons, each with tags and 8+ matching dev cases cited | ~$0.6 |
| screen | each candidate on its matching dev cases: gain above 0, SELL-rate shift under 25 points | up to ~$3 |
| confirm | survivors once on their matching test cases (logged in `test_uses.jsonl`), full gate below | up to ~$2 |

**The gate** (test cases): at least 15 dev and 10 test matches (else `waiting`); gain over the brief without the
lesson above the noise floor; mean score at least the momentum rule's; still ahead without its best case; big
drops sold not fewer; SELL rate moved less than 25 points. A pass goes live with its `market` tag pinned to the
trend it was tested in. At most 8 live; a better lesson replaces the one with the smallest margin.

Tags (code-made, `lessons.tags_for`): move, catalyst (triage), sector (benchmark ETF), trend (vs 50-day average),
market (S&P 500 vs its 200-day average), momentum (the rule's call). On 2026-12-20 every post-cutoff case is in
an S&P uptrend, so the market tag does not yet separate anything, and with 52 dev / 37 test cases only broad tags
(move, trend, momentum, IGV, earnings) can reach the minimums.

Commands: `lessons-show`, `lessons-estimate` (free); `lessons-setup --budget 8 --yes` (baseline and noise only);
`lessons-round --budget 10 --yes`. The scheduled job runs `lesson_round.monthly` when `learning.rounds.enabled`.
The first full round (setup included) is estimated at up to ~$12, so run `lessons-setup` first, then a round.
