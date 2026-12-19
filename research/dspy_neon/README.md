# DSPy / GEPA for the Neon prompts

Research tooling to tune the Neon agent's system prompt (and the one-shot SELL/HOLD prompt) against a risk
metric. It never edits `retire/`: an optimised prompt is written to `data/dspy/runs/<time>/best_prompt.txt`, for a
person to read and, if it holds up, to adopt as a new prompt version by hand.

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
