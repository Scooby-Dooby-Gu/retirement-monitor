"""Prompt optimisation for the Neon prompts with DSPy / GEPA. Research only: nothing here changes a live prompt.

Pieces (the first two need only the app's own environment; the rest need .venv-dspy, see README.md here):
  cases.py          post-cutoff alerts from a test database, split dev/test by date, with what happened next
  metric.py         a per-alert risk score in [0, 1] with written feedback, plus the backtest's risk scorecard
  agent_adapter.py  GEPA adapter that runs the Neon agent with a candidate system prompt (Batch API, budget cap)
  oneshot.py        the one-shot SELL/HOLD prompt as a DSPy program, scored by the same metric
  __main__.py       CLI: splits, baselines, estimate (free); eval and optimize (paid, need --yes)
"""
