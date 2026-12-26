# Retirement Monitor

Keeps the two account owners (Owner A and Owner B) up to date on the retirement accounts without logging in to the broker.

- **Swing alerts:** checks every 15 minutes from 9:45 to 3:45 ET, plus 4:15, on trading days. Emails only when a holding moves
  sharply *relative to its sector* (so macro/sector days stay quiet), or by 8% or more on any day, with a news
  summary from Qwen4-35B (hosted on OpenRouter), which opens the articles it needs. A rise under 8% that it calls
  sector news is held back; falls and moves of 8% or more are always emailed. At most one alert on a fall and one on a
  rise per stock per day.
- **Agent plans:** an AI agent (Gemini 4 Neon by default) investigates each alert as a risk manager and emails a
  SELL / TRIM / HOLD plan. Nothing is traded unless you turn broker orders on (off by default) and confirm each
  one. Every plan is scored on paper against doing nothing, whether or not you follow it.
- **Market signal email:** when all three risk signals (breadth, credit spread, volatility) turn on, and when they
  drop back below three.
- **Weekly review:** Friday's risk numbers with a short note on what changed.
- **Nightly snapshot:** each account's shares, cash, closing prices and total value, kept on this Mac.
- **Monthly recap:** on the 1st, the previous month's performance vs. S&P 500 / Nasdaq, with a short narrative.

## How it works

```
launchd (every 15 min) → tick → due jobs
  check: yfinance prices (Massive + saved prices as backup; Finnhub live quotes in market hours)
         → detector (abnormal return vs sector ETF, z-score; or any move of 8%+) → news (SEC 8-K, Finnhub, Google News)
         → Qwen news agent (opens articles; facts checked by code; backups: Qwen on headlines, then Gemma)
         → alert email with the momentum rule's call
         → Neon agent investigates → plan email (sizing from code; you approve, nothing is traded)
  recap: prices → portfolio math → Gemma narrative (every number checked against facts) → recap email
```

Code does all the math; the LLM only classifies news and writes prose. The model's output is validated.
Invented numbers, bad citations or contradictory labels are sent back for a retry. If the hosted news reader fails,
local Gemma reads the news; if that fails too, emails still go out with the numbers and raw headlines.

| File | Purpose |
|---|---|
| `portfolio.yaml` | holdings per account: **update after trades** |
| `config.yaml` | model, sector benchmarks, thresholds, schedule; `owners` (years to retirement, account type, goal) sets how every model prompt describes the owners |
| `.env` | email + optional API keys (copy from `.env.example`) |
| `data/retire.db` | price cache, alert log, run log |
| `data/monitor.log` | logs |
| `data/breadth/` | our own S&P 500 breadth (nightly from Massive bars in `massive/`), the GitHub breadth set and FRED series for `market_regime` (git-ignored) |
| `out/` | emails written in dry-run mode |

## Setup

```bash
cp .env.example .env        # fill in SMTP + EMAIL_TO; OPENROUTER_API_KEY (news reader) and GEMINI_API_KEY (agent)
cp portfolio.example.yaml portfolio.yaml   # your real holdings (git-ignored)
.venv/bin/pip install trafilatura playwright          # article reader (retire/articles.py)
.venv/bin/playwright install chromium                 # for pages that need scripts; or set triage.agent.browser: false
.venv/bin/python -m retire test-email
.venv/bin/python -m retire install-schedule --load
```

## Commands

```bash
.venv/bin/python -m retire status                       # positions and values now
.venv/bin/python -m retire check --dry-run              # run the swing check, emails to out/
.venv/bin/python -m retire check --force FIG --dry-run  # force a triage to see an alert email
.venv/bin/python -m retire recap --month 2026-08 --dry-run
.venv/bin/python -m retire bench                        # local model speed + JSON validity on the triage task
.venv/bin/python -m pytest tests/ -q                   # the test suite (see Tests below)
```

## Momentum rule and the agent's plan

Every alert email shows the **momentum rule** (`retire/momentum.py`: SELL a drop when the price is below its
50-day average, otherwise HOLD; free). The **Gemini 4 Neon agent** then investigates every emailed alert
(`escalation.every_alert`) and its plan follows in a second email. It is prompted as a risk manager (instructions
version risk-1): protect against large, lasting losses and concentration, not trade for profit, and most alerts
need no action. Its brief includes the momentum call, the 50-day average, risk flags, the
market regime, cash and sector weights, other alerts that day, earnings dates and peer news. The one-shot models (Claude Opus, Gemini, Jev, GPT-6.3 Astra via OpenRouter) are set
`live: false` since 2026-12-18, so they only run in backtests. Live calls are scored
at 5 and 20 trading days by the learning loop (`retire learn --show`). Backtests use `retire evalset` (historical
alerts, no news) and count a repeat SELL of a stock already sold as no trade.

## Risk, price history and model backtest

```bash
.venv/bin/python -m retire prices --csv      # daily open/high/low/close since 2026-09-30 -> ohlc table (+ data/prices_ohlc.csv)
.venv/bin/python -m retire risk              # volatility, beta, 95% VaR/CVaR, drawdown, risk contribution
.venv/bin/python -m retire decide            # ask the live models (now the momentum rule only) for SELL/HOLD on every alert
.venv/bin/python -m retire decide --show     # read the logged decisions and reasoning
.venv/bin/python -m retire backtest          # risk scorecard first, then hit rate and dollars at 1-120 trading days
```

- `decide` needs `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` in `.env` and
  `.venv/bin/pip install anthropic`. A model without a key is logged as an error and skipped; re-running
  `decide` only asks the models that haven't answered.
- It sends the ticker, move, news headlines and position size to Anthropic, Google and OpenRouter.
- Models see only prices from before the alert day. Decisions asked after the fact are marked `backfill`;
  the models may already know what happened next, so only `live` decisions are a clean test.
- `decisions.enabled: true` in `config.yaml` asks the models automatically after each live alert
  (logged only; the email is unchanged).
- `retire regime --dry-run` shows the monthly market regime (hold 100/75/50%) and 50-day buy-back emails.
- Orders at the broker are off (`broker.enabled: false`). When on, `retire plans approve N` runs every guard in
  `retire/broker.py` per account, shows the LIMIT DAY sells, and sends them only after you type the total shares;
  `retire orders` lists orders and refusals. Mode `fake` sends nothing anywhere; the Schwab adapter is not built yet.
- Approving by email (`approvals.email_enabled`, off): reply to a plan email with `APPROVE <plan> <code>`; a
  live preview comes back in the same thread; reply `SEND <plan> S19 V27 <authenticator code>` (shares per account) within 15
  minutes, or `STOP <plan>`. `retire approvals setup` makes the authenticator secret; launchd polls the inbox every
  minute (`retire approvals check`).
- `retire breadth build` fetches missing Massive days and rebuilds our S&P 500 breadth (the nightly job does this);
  `retire breadth compare` prints the full comparison with the GitHub set.
- Test the agent itself on past alerts: `retire evalset-news` adds the news known at each case's time to a test
  db, `retire evalset-key` writes its answer key (dev/test split), and `retire --db data/evalset.db
  agent-backtest --alert ...` runs the agent through Gemini's Batch API with a dollar cap (`--budget`).
- Compare models on a bigger test set without touching the real log: `retire evalset` (every past big
  move -> data/eval.db), then `retire --db data/eval.db decide --models opus jev astra` and
  `retire --db data/eval.db backtest`. (A v2 prompt with base rates and a second probability was tried on
  2026-12-10, did worse, and was removed.)
- Backtest leads with a **risk scorecard**, because the agent is judged as a risk manager, not a P&L trader: of the
  alerts followed by a fall of 15% or more (peak to trough), how many it sold or trimmed and what share of that
  drawdown it avoided; its false alarms (sales of stocks that ended higher) and the upside given up; the
  holding's average worst fall held vs with the call; and concentration, at 20, 60 and 120 trading days (about 1, 3 and 6 months). It counts only "clean" alerts,
  after each model's training cutoff (`config.yaml` `backtest.knowledge_cutoffs`), because a model may remember
  how an earlier alert turned out. A second table splits each model's results before / around / after its cutoff.
- Then, as secondary views, every call is scored two ways: any loss (stock lower) and versus the S&P 500 (stock
  lagged SPY), next to three baselines: always HOLD, always SELL, and "sell drops" (sell after a fall, hold after a jump).
- Backtest: alert before 4pm ET = sold at that day's close, later = next day's open. "Value added" is dollars
  saved versus holding, at today's share counts. Jev gives probabilities, not written reasoning.

## Process flow

Who does each step: gray = code only, green = Gemma (local), purple = a paid model (the news reader is Qwen4-35B with Gemma as backup; the agent runs on any tool-calling model, Gemini 4 Neon by default), yellow = trigger.
`launchd` runs `retire tick` every 15 minutes; times are Eastern.

```mermaid
flowchart LR
    classDef trig fill:#fff3b0,stroke:#b59b00,color:#222
    classDef code fill:#e6e6e6,stroke:#777,color:#222
    classDef gemma fill:#d4f0d4,stroke:#3a8a3a,color:#222
    classDef paid fill:#e4d7f5,stroke:#6b44a8,color:#222

    T1([Swing check<br/>weekdays every 15 min<br/>09:45-15:45 and 16:15]):::trig --> D[Detector<br/>z >= 2.5 vs sector ETF<br/>and move >= 4%,<br/>or any move >= 8%]:::code
    D --> O{Already alerted today?<br/>one fall and one rise<br/>per stock per day}:::code
    O -- no --> G[Qwen news agent<br/>12 headlines, opens up to<br/>6 articles; code checks<br/>dates and quotes.<br/>Backups: headlines only,<br/>then Gemma]:::paid
    G --> H{Rise under 8% that<br/>Qwen calls sector news?}:::code
    H -- yes --> HB[(Held back:<br/>logged, no email)]:::code
    O -- no --> M[Momentum rule<br/>SELL a drop below<br/>its 50-day average]:::code
    M --> EA[/Email: alert/]:::code
    H -- no --> EA
    H -- no --> X{Agent review?<br/>every emailed alert<br/>every_alert: true}:::code
    M -. momentum call<br/>in the brief .-> A
    X -- yes --> A[Agent, any model<br/>default Gemini 4 Neon<br/>up to 10 tool turns,<br/>can open 4 articles,<br/>sizing brief in prompt]:::paid
    A --> S[Sizing applied in code<br/>shares from the chosen method]:::code
    S --> EP[/Email: agent's plan<br/>you approve or reject;<br/>nothing is traded/]:::code
    S --> PT[(Paper trade at the<br/>price when proposed)]:::code
    T6([Breadth build<br/>trading days 17:30]):::trig --> BD[(Own S&P 500 breadth<br/>from Massive, GitHub set<br/>as backup; FRED Baa spread,<br/>VIX, VIX3M)]:::code
    BD --> MR[market_regime tool<br/>RORO composite, breadth<br/>participation, capitulation]:::code
    MR -. tool call .-> A
    BD --> RS[/Email: all 3 risk<br/>signals on, or back<br/>below 3/]:::code

    T2([Trend<br/>trading days 16:30]):::trig --> R[Market regime and buy-back]:::code --> ER[/Email: regime or buy-back/]:::code
    T3([Learning<br/>weekdays 16:45]):::trig --> L[Score calls at 5 and 20 days,<br/>plans and trades at 5/20/60]:::code --> PC[(Outcomes for past_calls;<br/>lessons off)]:::code
    T7([Holdings snapshot<br/>trading days 16:45]):::trig --> SN[(Shares, cash, closes and<br/>value of each account)]:::code
    T4([Weekly review<br/>Fridays 17:00]):::trig --> W[Risk numbers + Gemma note;<br/>limits can escalate]:::gemma --> EW[/Email: weekly review/]:::code
    W -. limit crossed .-> X
    T5([Monthly recap<br/>the 1st, 08:00]):::trig --> RC[Facts from code,<br/>narrative by Gemma]:::gemma --> EM[/Email: monthly recap/]:::code
```

Tools the agent can call (it chooses which, up to 10 turns):

| Tool | What it gives the agent |
|---|---|
| `price_history` | closes vs sector ETF and S&P 500; 5/20/60/250-day changes; distance from the 52-week high |
| `news` | recent headlines (Google News, Finnhub) and 8-K/6-K filings |
| `peer_news` | the closest peers' moves today, any earnings just reported (EPS and revenue vs estimates) and their headlines; peers from `config.yaml` `peers`, then Finnhub |
| `sec_filings` | SEC 8-K/6-K filings, with what each item means |
| `portfolio_risk` | weights, volatility, beta, VaR, share of risk, drawdown, sector weights |
| `past_calls` | earlier calls by the agent and the one-shot models, and their 5/20-day outcomes (the old untested notes are never shown; gated lessons, when on, arrive in the alert brief: `retire/lessons.py`) |
| `sizing` | shares to sell per method: cap_to_limit, sector_cap, risk_budget, inverse_volatility (also `_fast`, `_downside`), var_limit, vol_spike, tolerance_band, scale_out_25/33/50, exit |
| `trend_signals` | trend strength (Lemperiere et al. 2014) and a turning-point flag (Wood et al. 2021): readings, not rules |
| `market_regime` | whole-market S&P 500 context: a risk-on/risk-off composite (high-low index, credit spread momentum, VIX term structure), breadth participation, a capitulation signal and the owners' trend-following rule; with `lookback_days`, the daily history |
| `read_article` | the text of a headline or filing from the brief or a lookup, up to 4 per review (`agent.articles`, on since 2026-12-25; whether it improves the agent's decisions is untested) |
| `read_paper` | the research library behind the brief ([PAPERS.md](PAPERS.md)): citation, key finding and full-text sections (`retire papers`) |
| `submit_answer` | the final SELL / TRIM / HOLD and plan, naming one sizing method per sell step |

Data behind `market_regime`: S&P 500 breadth (% above the 50/200-day average, new 52-week highs and lows,
advancers and decliners) is built by us each trading day at 17:30 from Massive's daily bars
(`retire/breadth_build.py`, `retire breadth build`), using the same definitions as
[RThong/market-breadth-data](https://github.com/RThong/market-breadth-data) (CC BY 4.0). That GitHub set is the
backup and the history: dates before our build is warmed up (about a year of bars) and any day our build is
behind come from it, and its point-in-time membership file says which stocks were in the index on each day. Each
night our latest 20 days are compared with it; a gap of more than 1 point in % above the 50-day, or a different
indicator state, shows as a warning in the tool's `data_freshness` (which also names the `breadth_source`). The
Baa spread (BAA10Y), VIX (VIXCLS) and 3-month VIX (VXVCLS) come from [FRED](https://fred.stlouisfed.org/)
(Federal Reserve Bank of St. Louis). Files live in `data/breadth/` (git-ignored); `breadth:` in `config.yaml` sets
the source (`primary: own`), the build time and when downloads refresh.

## Three tiers: code, a news reader, an agent

```
tier 1  code, every 15 min   prices, detector, risk numbers, limits
tier 2  Qwen, each alert     opens articles: news summary, dated events, event tags (earnings miss, downgrade, ...)
        Gemma, weekly        weekly note on what changed in the portfolio's risk
tier 3  agent, each alert    looks things up with tools, proposes SELL / TRIM / HOLD and a plan; you approve
        and limits crossed
```

The agent reviews every emailed alert (`config.yaml` `escalation.every_alert: true`). With it set to false, only
escalations go to the agent: a move of 8% or more (2 x the 4% alert threshold), a serious news tag, the
news reader unsure, or one holding over 35%. The weekly review also escalates a crossed limit (1-day VaR 4%, one holding
35%, one sector 45%). The reasons are listed in the alert email and the agent's brief. Budget guards: $25 a
month and 10 agent reviews a day.

Every plan is tracked against doing nothing in two ways, kept apart:

- **On paper, automatically:** each live plan is recorded as if followed at the price when it was proposed,
  whether or not you act on it. This scores the agent's calls on their own.
- **Your real trades:** when you act on a plan, record your fill with `retire trades add`.

For both, code tracks the road not taken: for a sale, what the shares would be worth had you kept them against
the cash the sale raised (for a buy, value against cost). It is frozen at 5, 20 and 60 trading days by the daily
learning job. The monthly recap shows your trades and every plan on paper, with a total for all plans.

```bash
.venv/bin/python -m retire plans                    # the agent's plans waiting for your answer
.venv/bin/python -m retire plans 3                  # one plan in full
.venv/bin/python -m retire plans approve 3          # or reject; records your answer, never trades
.venv/bin/python -m retire trades add --plan 3 --price 100.00 --note "why"   # after you act on a plan at the broker
.venv/bin/python -m retire trades                   # your trades and every plan on paper vs doing nothing, 5/20/60 days and now
.venv/bin/python -m retire trades note 1 "text"     # change a trade's note
.venv/bin/python -m retire escalate --alert 4 --dry-run   # have the agent investigate a logged alert now
.venv/bin/python -m retire weekly --dry-run         # the weekly risk review (Fridays 17:00 ET automatically)
.venv/bin/python -m retire learn --show             # how past calls did at 5 and 20 days
.venv/bin/python -m retire usage                    # paid model tokens and cost: all time, by purpose, by month
.venv/bin/python -m retire usage --month 2026-12
.venv/bin/python -m retire llm-log                  # every model call (all providers): spend by model and purpose, last 30 days
.venv/bin/python -m retire llm-log --by run --days 7  # which runs (backtests, alert jobs) cost what
.venv/bin/python -m retire llm-log --recent 20        # the last 20 calls; then --show ID for prompt, reasoning, answer
.venv/bin/python -m retire llm-log --backfill         # import older SELL/HOLD calls saved in data/*.db
```

- The agent never picks share counts itself: it chooses a sizing method (risk budget, inverse volatility, a limit,
  a volatility spike, scale out by 1/4, 1/3 or 1/2, or exit) and code computes the shares. Methods and limits: `config.yaml` `sizing`.
- The alert email goes out first, naming the model taking a closer look; its plan follows in a second email.
- The investigating agent runs on Gemini 4 Neon through Google's API directly (`agent.provider: gemini`, key
  `GEMINI_API_KEY`). The fixed start of every turn (instructions, sizing brief, tools) is sent first and unchanged, so
  Google bills it at the cached rate from the second turn on (`agent.cache`). It can also run on Claude
  (`provider: anthropic`) or any tool-calling model on OpenRouter (`provider: openrouter_chat`, e.g.
  `openai/gpt-6.3-astra`), or try one with `retire escalate --alert N --dry-run --agent-model MODEL`.
- Every model call is logged with its tokens and cost in `data/llm_log` (prices in `config.yaml` `anthropic_pricing`
  and `llm_pricing`); `retire usage` and the monthly budget read from that log. The
  weekly review and the monthly recap include a one-line usage summary.
- Every agent run can be viewed as a trace in [Arize Phoenix](https://github.com/Arize-ai/phoenix), running
  locally: the brief, each turn's thinking and tool calls, each tool's output, tokens and cost, and the final plan.
  Install once in its own environment, then start it and open http://localhost:6006 (project `retire`):
  `python3.13 -m venv ~/.phoenix/venv && ~/.phoenix/venv/bin/pip install arize-phoenix`, then
  `PHOENIX_WORKING_DIR=~/.phoenix ~/.phoenix/venv/bin/phoenix serve`. Runs are sent as they finish while Phoenix is
  up (`.venv/bin/pip install opentelemetry-sdk opentelemetry-exporter-otlp-proto-http openinference-semantic-conventions`);
  `retire traces --plan N` sends one run again, `--backfill` sends every saved plan. The model-call log stays the record;
  Phoenix being off never affects a run (`config.yaml` `tracing`). Each news read is one trace too ("News read (model):
  TICKER"), sent after a check's emails, including alerts held back.
- Set `SEC_CONTACT` in `.env` (e.g. `Your Name you@example.com`) so triage and the agent can read SEC filings.
- Details: DESIGN.md section 11.

## Tests

```bash
.venv/bin/pip install pytest hypothesis
.venv/bin/python -m pytest tests/ -q      # about 370 tests; run tests/ only
```

Every test runs against a temporary database, email folder and model-call log (`tests/conftest.py`), so nothing
touches your real data. `tests/test_invariants.py` uses [Hypothesis](https://hypothesis.readthedocs.io/) to check
rules that must hold for any input, not just hand-picked cases: sizing gives whole shares and never sells more than an
account holds, the broker gate only sends whole LIMIT DAY sells within the plan and the position (including a
stateful test that plays random APPROVE / SEND / STOP sequences through the email approvals), the email parsers
never crash, regime exposure is only 100/75/50%, and portfolio weights plus cash add up to 100%.

## Research scripts

`research/` holds one-off studies that informed the live settings; nothing there changes alerts, emails or
config. Run them with `.venv/bin/python -m research.<name>`.

| Script | Question it answers |
|---|---|
| `trend`, `trend_alt`, `trend_backtest` | trend and momentum rules from the papers, compared with the live momentum rule |
| `signal_backtest` | do the two trend readings behind `trend_signals` hold on our own stocks? |
| `vol_backtest` | which volatility estimate inverse-volatility sizing should use |
| `memory_probe` | does a model remember prices after a past alert? (look-ahead check for backtests) |
| `memory_recall` | can a model recall what a stock did from only its ticker and two dates? |
| `breadth_compare` | our own S&P 500 breadth vs the GitHub set |
| `lead_regime` | can a risk-on / risk-off stance be rebuilt from public market data? (needs a private labels file) |
| `dspy_neon` | set-up to tune the Neon agent's prompt with DSPy / GEPA against a risk score; no optimiser run yet, own venv ([README](research/dspy_neon/README.md)) |
| `riskkit` | risk-management tools from the research, one tested module per paper, with one shared backtest harness that reads data/retire.db read-only ([README](research/riskkit/README.md)) |

## Nightly holdings snapshot

After each close, `retire/snapshots.py` stores what each account held in `data/retire.db`. If the Mac was asleep it
catches up (up to 30 days back) and undoes any trade dated after the missed day, so record every fill with its trade
date. A fill reported after its day's snapshot is added to it on the next run. Money that moves without a trade is
recorded separately, so new money doesn't look like profit. For each of these, update `portfolio.yaml` as well.

```bash
.venv/bin/python -m retire snapshots                # value at each close, and any change nobody recorded
.venv/bin/python -m retire trades add --ticker ORCL --account owner_a --buy 5 --price 110.20 --date 2026-12-15
.venv/bin/python -m retire snapshots flow --account owner_a --kind deposit --amount 500   # or withdrawal, income
```

The monthly recap doesn't use the snapshots yet; it still applies today's shares to the whole period.

## Model notes

- Alert news is read by `qwen/qwen4-35b-a3b` on OpenRouter (`config.yaml` `triage.hosted`). As a news agent
  (`triage.agent`, `retire/newsagent.py`) it gets the ticker, the move and up to 12 headlines, opens up to 6 articles, and
  reports dated events with a quote for each; code checks the quotes and dates against the text it opened. If that
  fails it reads the headlines only, and if that fails, or `triage.hosted` is removed, the local model below reads them.
- Reading headlines only, on 60 past alerts scored by hand, Qwen misread 2 and Gemma 11. The news agent hasn't been
  scored that way.
- `agent.running_view` (off) adds up what recent dated news points to for a stock (`retire/running_view.py`). Its weights
  are judgment calls, and it hasn't been shown to predict anything.
- Recaps, the weekly note and peer news always use the local model.
- `gemma4:12b-mlx` via Ollama (≥ 0.35 for MLX builds). Ollama's MLX engine doesn't support constrained
  JSON output yet, so the client falls back to schema-in-prompt plus validation automatically.
- Gemma 4 "thinks" by default; `reasoning_effort: none` in `config.yaml` makes triage ~10x faster
  (about 5s) with the same answers on the benchmark.
- Any OpenAI-compatible server works (LM Studio, `mlx_lm.server`): change `llm.base_url`.
- The Mac must be awake. Missed checks catch up within 4 hours of their slot; missed recaps and snapshots catch up on wake.
