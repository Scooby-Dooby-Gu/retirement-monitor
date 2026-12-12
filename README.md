# Retirement Monitor

Keeps the two account owners (Owner A and Owner B) up to date on the retirement accounts without logging in to the broker.

- **Swing alerts:** checks every 15 minutes from 9:45 to 3:45 ET, plus 4:15, on trading days. Emails only when a holding moves
  sharply *relative to its sector* (so macro/sector days stay quiet), with a news summary from local Gemma.
- **Monthly recap:** on the 1st, the previous month's performance vs. S&P 500 / Nasdaq, with a short narrative.

## How it works

```
launchd (every 15 min) → tick → due jobs
  check: yfinance prices → detector (abnormal return vs sector ETF, z-score) → news (SEC 8-K, Finnhub, Google News)
         → Gemma triage (JSON, validated) → alert email
  recap: prices → portfolio math → Gemma narrative (every number checked against facts) → recap email
```

Code does all the math; the LLM only classifies news and writes prose. The model's output is validated.
Invented numbers, bad citations or contradictory labels are sent back for a retry. If the model is down,
emails still go out with the numbers and raw headlines.

| File | Purpose |
|---|---|
| `portfolio.yaml` | holdings per account: **update after trades** |
| `config.yaml` | model, sector benchmarks, thresholds, schedule |
| `.env` | email + optional API keys (copy from `.env.example`) |
| `data/retire.db` | price cache, alert log, run log |
| `data/monitor.log` | logs |
| `out/` | emails written in dry-run mode |

## Setup

```bash
cp .env.example .env        # fill in SMTP + EMAIL_TO
cp portfolio.example.yaml portfolio.yaml   # your real holdings (git-ignored)
.venv/bin/python -m retire test-email
.venv/bin/python -m retire install-schedule --load
```

## Commands

```bash
.venv/bin/python -m retire status                       # positions and values now
.venv/bin/python -m retire check --dry-run              # run the swing check, emails to out/
.venv/bin/python -m retire check --force FIG --dry-run  # force a triage to see an alert email
.venv/bin/python -m retire recap --month 2026-08 --dry-run
.venv/bin/python -m retire bench                        # model speed + JSON validity on the triage task
.venv/bin/python -m pytest -q
```

## Momentum rule and the second opinion

Every alert email shows two calls: the **momentum rule** (`retire/momentum.py`: SELL a drop when the price is
below its 50-day average, otherwise HOLD; free) and **Claude Opus**. Gemini, Jev and GPT-6.3 Astra (via
OpenRouter, `provider: openrouter_chat`) are set `live: false`, so they only run in backtests. Live calls are scored
at 5 and 20 trading days by the learning loop (`retire learn --show`). Backtests use `retire evalset` (historical
alerts, no news) and count a repeat SELL of a stock already sold as no trade.

## Risk, price history and model backtest

```bash
.venv/bin/python -m retire prices --csv      # daily open/high/low/close since 2026-09-30 -> ohlc table (+ data/prices_ohlc.csv)
.venv/bin/python -m retire risk              # volatility, beta, 95% VaR/CVaR, drawdown, risk contribution
.venv/bin/python -m retire decide            # ask the live models (momentum rule + Opus) for SELL/HOLD on every alert
.venv/bin/python -m retire decide --show     # read the logged decisions and reasoning
.venv/bin/python -m retire backtest          # score them at 1, 5 and 20 trading days and rank the models
```

- `decide` needs `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` in `.env` and
  `.venv/bin/pip install anthropic`. A model without a key is logged as an error and skipped; re-running
  `decide` only asks the models that haven't answered.
- It sends the ticker, move, news headlines and position size to Anthropic, Google and OpenRouter.
- Models see only prices from before the alert day. Decisions asked after the fact are marked `backfill`;
  the models may already know what happened next, so only `live` decisions are a clean test.
- `decisions.enabled: true` in `config.yaml` asks the models automatically after each live alert
  (logged only; the email is unchanged).
- Prompt versions: `opus`/`jev` use prompt v1 (live). `opus_v2`/`jev_v2` add base rates (how each stock did
  20 days after past big moves), the market backdrop, all headlines, neutral framing, and a second probability
  (lags the S&P 500). Compare them on a bigger test set without touching the real log:
  `retire evalset` (every past big move -> data/eval.db), then
  `retire --db data/eval.db decide --models opus jev opus_v2 jev_v2` and `retire --db data/eval.db backtest`.
- Backtest scores every call two ways: any loss (stock lower) and versus the S&P 500 (stock lagged SPY),
  next to three baselines: always HOLD, always SELL, and "sell drops" (sell after a fall, hold after a jump).
- Backtest: alert before 4pm ET = sold at that day's close, later = next day's open. "Value added" is dollars
  saved versus holding, at today's share counts. Jev gives probabilities, not written reasoning.

## Three tiers: code, Gemma, Opus

```
tier 1  code, every 15 min   prices, detector, risk numbers, limits
tier 2  Gemma, each alert    news summary + event tags (earnings miss, guidance cut, downgrade, ...);
        and weekly review    weekly note on what changed in the portfolio's risk
tier 3  Opus, if escalated   looks things up with tools, proposes SELL / TRIM / HOLD and a plan; you approve
```

Escalation is decided in code (`config.yaml` `escalation`): a move of 8% or more (2 x the 4% alert
threshold), a serious news tag, Gemma unsure, or a limit crossed (1-day VaR 4%, one holding 35%, one sector
45%). Budget guards: $25 a month and 3 Opus reviews a day.

```bash
.venv/bin/python -m retire plans                    # Opus's plans waiting for your answer
.venv/bin/python -m retire plans 3                  # one plan in full
.venv/bin/python -m retire plans approve 3          # or reject; records your answer, never trades
.venv/bin/python -m retire escalate --alert 4 --dry-run   # have Opus investigate a logged alert now
.venv/bin/python -m retire weekly --dry-run         # the weekly risk review (Fridays 17:00 ET automatically)
.venv/bin/python -m retire learn --show             # how past calls did at 5 and 20 days, and Opus's lessons
.venv/bin/python -m retire usage                    # Opus tokens and cost: all time, by purpose, by month
.venv/bin/python -m retire usage --month 2026-12
```

- Opus never picks share counts itself: it chooses a sizing method (risk budget, inverse volatility, a limit,
  scale out by 1/4, 1/3 or 1/2, or exit) and code computes the shares. Methods and limits: `config.yaml` `sizing`.
- The alert email goes out first, noting when Opus is taking a closer look; its plan follows in a second email.
- Every Opus call is logged with its tokens and cost (prices in `config.yaml` `anthropic_pricing`). The
  weekly review and the monthly recap include a one-line usage summary.
- Set `SEC_CONTACT` in `.env` (e.g. `Your Name you@example.com`) so triage and Opus can read SEC filings.
- Details: DESIGN.md section 11.

## Local model notes

- `gemma4:12b-mlx` via Ollama (≥ 0.35 for MLX builds). Ollama's MLX engine doesn't support constrained
  JSON output yet, so the client falls back to schema-in-prompt plus validation automatically.
- Gemma 4 "thinks" by default; `reasoning_effort: none` in `config.yaml` makes triage ~10x faster
  (about 5s) with the same answers on the benchmark.
- Any OpenAI-compatible server works (LM Studio, `mlx_lm.server`): change `llm.base_url`.
- The Mac must be awake. Missed checks catch up within 4 hours of their slot; missed recaps catch up on wake.
