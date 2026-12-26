# Retirement Monitor: Design Document

*First written 2026-09-30; last updated 2026-12-26.*

> Sections 1 to 9 describe the first build: Gemma only, alerts and recaps, no trading. Since 2026-12-25 alert news is
> read by a news agent on Qwen4-35B, hosted on OpenRouter, that opens articles (§5.2). Sections 2 to 4 describe the
> headlines-only reading by Gemma, which is now the backup (§5.1). The diagrams in section 10 are current. Later additions are in
> section 11 onward: a tool-using agent (Gemini 4 Neon by default, prompted as a risk manager), sizing, paper
> tracking, the market regime tool, and a broker gate with email approvals that is off by default. Where the two
> disagree, the later sections and `config.yaml` are current.

## 1. Purpose

**Job to be done:** Two account owners (Owner A and Owner B) want to stay up to date on their retirement accounts without logging in to the broker.

This breaks down into four requirements:

| Requirement | How it's met |
|---|---|
| Track portfolio positions | `portfolio.yaml` holds both accounts. Values are computed from delayed prices. |
| Free stock data (delay is fine) | Yahoo Finance via `yfinance`, with Massive (formerly Polygon, free plan) and a local SQLite cache as backups |
| Alert on big one-day moves caused by **company news**, not the economy or markets | Detector adjusts for the sector, then the **News Triage Agent** (Qwen4-35B, Gemma as backup) explains the move |
| Monthly recap by email to both | **Recap Agent** (Gemma) writes a narrative over numbers calculated in code |
| Use Gemma locally where it is good enough | Recaps, the weekly note and peer news run on `gemma4:12b-mlx` on Ollama. Paid models read the alert news (§5.1) and run the tier-3 agent (§11). |

**Non-goals:**
- It never trades on its own. The agent proposes SELL / TRIM / HOLD plans for the owners to approve; broker orders
  are off by default (`broker.enabled: false`) and, when on, each needs the owners' typed or emailed confirmation.
- It doesn't replace broker statements.

---

## 2. Core design principle: code computes, the model judges and writes

The most important decision is **where the LLM is *not* used**.

| Task | Owner | Why |
|---|---|---|
| Fetching prices | Code | Fixed logic; the model adds nothing |
| Returns, beta, z-scores, portfolio value | Code | Math must be exact and repeatable. Small models make arithmetic mistakes. |
| Deciding whether a move is unusual | Code (statistics) | Needs to be testable and tunable, and give the same answer on every run |
| Finding news | Code (API calls) | Fixed logic; the model doesn't need to decide *whether* to search |
| **Deciding what caused a move** | **Gemma** | Needs reading comprehension over messy headlines. This is judgment. |
| **Explaining it in plain English** | **Gemma** | Writing |
| **Summarizing a month for non-experts** | **Gemma** | Writing and choosing what to emphasize |
| Checking the model's output | Code | Trust, but verify |
| Formatting and sending email | Code | Fixed logic |

The result is two **narrow agents** inside a **deterministic pipeline**. It is not one autonomous agent with a toolbox. This is deliberate:

1. **Reliability with a 12B local model.** A small model does well on one well-scoped task with all the context it needs in the prompt. It does badly when it has to plan multiple steps, choose tools and keep state. Each Gemma call here is a single turn: it gets the evidence and returns a decision.
2. **No made-up numbers in a financial email.** Gemma never produces a figure that goes into an email. Alert headlines and summaries are banned from containing figures. Recap narratives may only reuse figures that appear, word for word, in the facts block the code gave it. Both rules are enforced by code, not just by the prompt.
3. **It degrades gracefully.** If Ollama is down or the model returns junk, the email still goes out with verified numbers and raw headlines. It just loses the prose.
4. **It can be tested.** The detector and the validators have unit tests. The model is benchmarked on a fixed example (`retire bench`).

### Why not a tool-calling agent for news?

The original plan had the triage agent call news tools itself. During implementation I switched to **pre-fetching** instead: code collects news from every source and puts it in the prompt. Reasons:

- There are only three sources, and all are cheap. Always querying all of them is simpler than letting the model choose.
- Tool calling adds round trips and failure modes: bad arguments, loops, forgetting to call a tool. That risk is highest with small models.
- Pre-fetched items get **numeric IDs**, so the model cites `source_ids: [4, 6]` and never writes URLs itself. That makes fabricated links impossible.

---

## 3. Agent 1: News Triage Agent

**File:** `retire/triage.py` · **Runs:** only for moves the detector flagged (about once a week across these 8 holdings, based on backtesting 130 trading days: 22 flagged days).

### 3.1 What reasoning it does

Given a move that code has already confirmed is statistically unusual after adjusting for the sector, it answers four questions:

1. **What caught the market's attention?** It picks one of 11 fixed categories (`earnings`, `guidance`, `analyst_rating`, `m_and_a`, `legal_regulatory`, `product`, `management_change`, `capital_markets`, `macro_or_sector`, `no_clear_news`, `other`).
2. **Is it about this company?** (`company_specific`). This is a second check on the detector's statistical view.
3. **How sure is it?** (`confidence`: low / medium / high).
4. **How would you explain it to a smart non-expert?** A headline of at most 12 words and a 2–3 sentence summary, citing the supporting items.

It is explicitly told to answer `no_clear_news` rather than guess. "It moved sharply and we don't know why" is still useful to know.

### 3.2 How it does it

```
flagged Move ──► news.gather() ──► build prompt ──► Gemma (single turn, JSON) ──► validate ──► decide
                  SEC 8-K/6-K        numbered items    temperature 0.2           schema +        send or
                  Finnhub            + computed move    reasoning off             6 rules         suppress
                  Google News RSS
```

1. **Gather evidence** (`news.gather`). It collects:
   - SEC 8-K/6-K filings from the last 3 days. Item codes are translated to plain English, e.g. `2.02` → "earnings results".
   - Finnhub company news.
   - Google News RSS for `"<Company>" OR <TICKER> stock`.

   Results are deduplicated by title. Filings come first, then the newest headlines, up to 12 items. Each source is optional and fails soft.
2. **Build the prompt.** The system prompt defines the role and rules. The user message states the computed move in words and lists the numbered items.
3. **Call Gemma** through `llm.structured()` (see §5). The response must match the `Triage` JSON schema.
4. **Validate** with the checks below. Any failure is sent back to Gemma with the specific problem, for one corrective retry.
5. **Decide:**
   - Only a **rise under 8%** (`detector.big_move_pct`) can be **suppressed**: if the news reader says `macro_or_sector`, `company_specific=false`, and its confidence is medium or high.
   - **Falls and moves of 8% or more are always emailed.** If the reader called one sector news, the email says so and shows the sector fund's move, and the risk agent reviews it as usual.
   - Otherwise an email goes out. `no_clear_news` still sends.

### 3.3 Validators (code, not prompt)

| Rule | Catches |
|---|---|
| `source_ids` must exist in the item list | Invented citations |
| No `$`, `%`, decimals or "N percent" in headline/summary | Made-up or misquoted figures |
| No `[n]` citation markers in the summary | Formatting noise (seen from `gemma4:e4b` in testing) |
| `macro_or_sector` together with `company_specific=true` is rejected | Contradictory labels (seen from `gemma4:e4b` in testing) |
| Company-type catalysts require `company_specific=true` | Contradictory labels |
| A cited source is required unless `no_clear_news` | Unsupported claims |

The validators came from real failures. During model selection, `gemma4:e4b` failed 3 of 3 runs even with retries, making exactly the contradictions and citation mistakes listed above. `gemma4:12b-mlx` passed 3 of 3 on the first attempt. That is why the smaller model was removed.

### 3.4 Exact prompts sent to Gemma

**System prompt** (verbatim from `triage.py`):

```text
You are a careful financial news analyst helping a couple understand why one of their stocks moved sharply today. You are given the move (already computed) and a numbered list of recent headlines and SEC filings.

Decide what most likely caused the move:
- company_specific = true when the news is about this company (earnings, guidance, deal, lawsuit, product, executive change, analyst up/downgrade, stock offering).
- Use catalyst_type "macro_or_sector" only if the news shows the move is about the economy or the whole industry rather than this company.
- Use "no_clear_news" when nothing in the list plausibly explains a move this size. Never invent a cause.

Rules:
- Only use facts present in the provided items. Cite them with source_ids.
- Do not include any numbers (prices, percentages, dollar amounts) in headline or summary; the email adds verified figures separately.
- Plain, calm language. No advice about buying or selling.
```

**User message template** (built by `_prompt()`):

```text
Company: {name} ({ticker})
Today the stock is {up|down} {|raw_pct|:.1f}%. Its sector benchmark {benchmark} moved {benchmark_pct:+.1f}%, so roughly {abnormal_pct:+.1f}% of the move is not explained by the sector ({|z|:.1f}x its typical daily variation).

Recent items:
[0] ({kind}, {source}, {published}) {title} | {summary if any}
[1] ...
```

**Schema text appended to the user message.** Ollama's MLX engine doesn't support native constrained output, so this is added automatically (see §5):

```text
Respond with ONLY a JSON object (no prose, no code fences) matching this JSON Schema:
{"properties": {"catalyst_type": {"enum": ["earnings","guidance","analyst_rating","m_and_a","legal_regulatory","product","management_change","capital_markets","macro_or_sector","no_clear_news","other"], ...}, "company_specific": {"type":"boolean", "description":"True if the move is driven by news about this company itself"}, "confidence": {"enum":["low","medium","high"]}, "headline": {"description":"What happened, max 12 words, no numbers"}, "summary": {"description":"2-3 plain-English sentences for a non-expert. No price or percentage figures."}, "source_ids": {"type":"array","items":{"type":"integer"}, "description":"ids of the news items that support the summary (max 3)"}}, "required": [...all six...], "type": "object"}
```

**Retry message** (only when a validator fails):

```text
That response has a problem: {validator message} Return corrected JSON.
```

---

## 4. Agent 2: Monthly Recap Agent

**File:** `retire/recap.py` · **Runs:** once a month, on the 1st at 08:00 ET, for the previous month.

### 4.1 What reasoning it does

Gemma does no math. It **chooses what to emphasize and how to say it**:
- Which of the eight holdings are worth mentioning.
- How the month compares with the market.
- What about the portfolio's shape is worth noticing, such as concentration or positions far below cost.
- A few neutral "worth watching" items.

This is summarizing and editorial judgment over a fact sheet.

### 4.2 How it does it

1. **Code computes everything** (`portfolio.recap_stats`):
   - Start and end values
   - Month and year-to-date returns for each holding and for the portfolio
   - SPY and QQQ benchmarks
   - Per-account totals
   - Gain or loss against cost
   - Portfolio weights and top-two concentration
   - That month's alerts from the alert log
2. **Code formats the facts block** (`facts_text`), using the same formatting functions (`fmt.py`) as the email template. The model therefore sees `+18.1%` exactly as the reader will.
3. **Gemma writes** `{paragraphs[], watch_items[]}`.
4. **Number check** (`_number_check`):
   - Every number in the narrative is extracted and compared with the numbers in the facts block.
   - Any number not in the facts is rejected with a retry message listing the offending numbers.
   - Small integers (days, counts) and years are allowed.
5. **The subject line is built by code**, not the model: `"{Month} recap: portfolio {pct} vs S&P 500 {pct}"`.
6. If the narrative fails twice, the email goes out with the stat cards and holdings table, plus a note that the written summary wasn't available.

### 4.3 Exact prompts sent to Gemma

**System prompt** (verbatim from `recap.py`):

```text
You write a short monthly letter to a couple about their retirement portfolio. They are smart but not finance professionals, and they do not want to log in to their broker.

Write 2-3 short paragraphs (under 250 words total):
1. How the month went overall and versus the market benchmarks.
2. What drove it: the biggest winners and losers, and any news alerts that happened during the month.
3. Something worth noticing about the portfolio's shape (for example concentration, or positions far from cost).

Then 0-3 "watch items": factual, short things to keep an eye on.

Hard rules:
- Use ONLY numbers that appear in the FACTS, written exactly as shown. Do not calculate new numbers.
- Describe; never recommend buying, selling, or rebalancing. You are not a financial advisor.
- Calm, warm, and direct. No hype, no jargon, no emojis.
```

**User message:** `FACTS:\n{facts block}`, plus the schema text for `Narrative`. A real example is in §7.3.

---

## 5. Shared LLM layer (`retire/llm.py`)

One function, `structured(llm_cfg, system, user, schema, check)`, handles every Gemma call.

| Choice | Reason |
|---|---|
| **OpenAI-compatible API** (`/v1/chat/completions`) | Ollama, LM Studio and `mlx_lm.server` all offer it. Switching backends is a one-line change to `base_url`. |
| **Ollama + `gemma4:12b-mlx`** | Apple's MLX framework runs fastest on Apple Silicon. At 7.7 GB, the 12B model leaves plenty of the M5's 24 GB free. It passed the benchmark 3/3. |
| **Native JSON schema first, then schema-in-prompt** | Ollama's MLX engine currently returns `501 structured output is unavailable`. The client detects this once and switches to putting the schema in the prompt. Pydantic validation still enforces the schema either way. |
| **`reasoning_effort: none`** | Gemma 4 "thinks" by default. That used up the whole output budget (the response came back empty) and took 40–110s. With thinking off, triage takes about 5s, with the same answer on the benchmark. |
| **`max_tokens: 1200`** | Caps runaway generation, which caused a real hang during testing |
| **`max_retries=0` on the SDK** | The SDK's blind retries turned a 180s timeout into 9+ minutes. Retries now happen in our loop, **with feedback about what was wrong**. |
| **temperature 0.2** | Consistent output from run to run |
| **2 attempts, then an optional `fallback_model`** | Currently `null`. If all attempts fail, `LLMError` is raised and the caller falls back to a numbers-only email. |

### 5.1 The hosted news reader (added 2026-12-25)

`hosted(cfg, system, user, schema, check)` asks a model on OpenRouter for the same JSON, with the same checks and one
corrective retry. Triage uses it when `triage.hosted` is set in `config.yaml` (`qwen/qwen4-35b-a3b`, effort low):

- Since the news agent (§5.2) this headlines-only reading is the first backup.
- On 60 past alerts, scored by hand, Qwen misread 1 and Gemma 12 from the headlines, at about $0.0002 an alert.
- A failed request (no key, timeout, HTTP error) or a second bad answer hands the alert to local Gemma at once. If
  Gemma fails too, the numbers-only email goes out.
- Only the ticker, the move and the headlines are sent; the prompt says "an investor", nothing about the owners. The
  request asks for hosts that don't keep or train on prompts (`data_collection: deny`).
- Recaps, the weekly note and peer news still use `structured()` and Gemma. Removing the `hosted` block puts triage
  back on Gemma as well.

### 5.2 The news agent (`retire/newsagent.py`, on since 2026-12-25)

Headlines can be old or misleading, so with `triage.agent.enabled` the hosted model reads the articles behind them:

- It gets up to 12 numbered items, filings first and then the newest headlines, each with its publish time. It has two
  lookups: `read_article(item)`, up to 6 pages, and `price_on_day(day)`.
- It answers with the same fields as before plus up to 4 dated events. Each has a quote, whether it may explain the move
  or is background, and what it points to (company or industry, better or worse).
- Code checks each event: the item was opened, the quote is in its text, the figures match and the date is supported by
  the article's words. A bad answer goes back with the problem named. Code then adds whether the event is new or already
  out, and how the stock and its sector moved that day. Whether the event *caused* the move can't be checked.
- `retire/articles.py` reads the pages: a plain download, then a headless Chromium with no sign-ins if that gives no
  article. It opens only addresses the news sources gave, never one a model wrote, and only public ones. Paywalled and
  blocked pages are reported as such.
- If the agent fails (120 seconds, no valid answer, an error), the hosted model reads the headlines only (§5.1), then
  Gemma, then the numbers-only email goes out.

The risk agent gets the dated events in its brief. Its own `read_article` tool (`agent.articles`, on) opens up to 4 items
per review; whether that improves its decisions is untested, so those calls are logged as `risk-1+articles`.
`agent.running_view` (`retire/running_view.py`, off) adds up what recent events point to. Its weights are judgment calls
and it hasn't been shown to predict anything.

Each news read is one trace in Phoenix (`tracing.export_news`), sent after all of a check's emails.

---

## 6. The deterministic parts, briefly

### 6.1 Swing detector (`retire/detector.py`)

The question is: "Did this stock move a lot for reasons *other than* its sector moving?"

```
r_s, r_b    = today's stock and sector-ETF returns
beta        = cov(r_s, r_b) / var(r_b)                    over the last 250 trading days
abnormal    = r_s − beta · r_b                            the part the sector doesn't explain
sigma       = std(abnormal) over the last 60 days         how much this stock normally wanders on its own
z           = abnormal / sigma

flag  ⇔  (|z| ≥ 2.5  AND  |r_s| ≥ 4%)  OR  |r_s| ≥ 8%
```

- **Sector ETFs instead of SPY:**
  - IGV (software) for ADBE, CRM, ORCL, TEAM and FIG
  - XLC for META
  - XRT for TGT
  - XLB for AMRZ

  A software-wide selloff is a "macro" move for your holdings even when SPY is flat.
- **Two conditions together:** the z-score catches moves that are unusual *for this stock*, and the 4% floor ignores moves that are unusual but too small to matter. Since 2026-12-18 a move of 8% or more alerts whatever its z-score (`detector.big_move_pct`).
- **Deduplication:** at most one alert on a fall and one on a rise per stock per day, emailed or held back (`jobs._already_alerted`). A fall after a rise still alerts; a deeper fall later the same day doesn't. A rise held back under 8% alerts if it reaches 8% later that day.

**Known limitation:** when a big member of the ETF drives the ETF itself (CRM is a large IGV holding), part of its own move gets counted as "sector". The detector then *understates* the abnormal move. That is the safe direction to be wrong in.

### 6.2 Scheduling (`retire tick`)

`launchd` runs `tick` every 15 minutes. `tick` (`retire/scheduler.py`) walks a table of jobs (Discord watcher,
swing check, holdings snapshot, learning loop, trend/regime, breadth build, risk signal email, weekly review, recap,
lessons round); each job says which slots are due now, and a slot
is finished once the run log has an `ok` or `market_closed` row for it (`partial` and `error` are retried):
- **Swing checks** every 15 minutes from 09:45 to 15:45 ET, plus 16:15, on weekdays (config schedule.check_times). A missed check runs if the Mac wakes within 4 hours of its slot. If the market is closed that day, the run is recorded as `market_closed`.
- **The recap** runs once the 1st at 08:00 ET has passed and the previous month's recap hasn't been sent. It catches up after sleep.
- **The holdings snapshot** runs at 16:45 ET on trading days, one slot per day, and catches up for 30 days. A late run undoes trades and cash flows dated after its day.
- **Errors** go into the run log. A "needs attention" email is sent at most once per day, and the next tick retries.

### 6.3 Data (`retire/market.py`)

Every price the app uses comes from `market.py`: daily closes (`fetch_closes`), daily OHLC for backtests
(`fetch_ohlc`), the latest price for share counts (`latest_prices`: Finnhub's real-time quote, else Yahoo) and
adjusted closes from a date (`adjusted_closes`).

- Prices come from `yfinance` with adjusted closes and roughly 15-minute delay. A missing symbol is retried alone, then its saved prices are topped up from Massive (one grouped call per missing day for all such symbols, or one history call per symbol without recent saved prices; 5 calls a minute). A symbol left on old saved prices gets one "needs attention" email a day.
- Every fetched price is cached, which also gives the system its price history.

---

## 7. End-to-end example (real run)

This replays **Salesforce (CRM) on 2026-08-27** through the real code: real prices, real Google News results for that window, real Gemma output. The only differences from a live 16:15 run are:
1. News was fetched with a date window (`after:2026-08-25 before:2026-08-29`) instead of `when:3d`.
2. The email was written to a file, not sent.

### 7.1 Step 1: `tick` → swing check

At 16:15 ET, `launchd` fires `tick`. The slot `2026-08-27T16:15` isn't in the run log, so `run_check()` starts.

### 7.2 Step 2: prices → detector

| | 2026-08-26 | 2026-08-27 | Return |
|---|---|---|---|
| CRM | $205.26 | $251.61 | **+22.58%** |
| IGV (software ETF) | $102.39 | $110.32 | +7.74% |

The detector computes:

```
beta      = 1.03                       (250-day regression of CRM on IGV)
abnormal  = 22.58% − 1.03 × 7.74%  =  +14.58%
sigma     = ~2.05%                     (60-day std of CRM's residual returns)
z         = 14.58 / 2.05           =  7.12
flag      = |7.12| ≥ 2.5 ✓  and  |22.58%| ≥ 4% ✓   →  FLAGGED
```

This case shows why the sector adjustment matters. **All of software rallied +7.7% that day**, which by itself would be a large "macro" move. CRM rose three times as much, and the detector isolated the +14.6% that belongs to Salesforce.

No earlier CRM alert exists for that day, so the move goes to triage.

### 7.3 Step 3: news gathering

`news.gather("CRM", "Salesforce", …)` returned 12 deduplicated headlines. Finnhub and EDGAR are unconfigured, so they were skipped:

```text
[0]  The Motley Fool   Salesforce Shares Surge 23%. This Is Why the Stock Looks Like It Has a Lot More Upside Ahead.
[1]  CNBC              Op-ed: Salesforce just revealed the next battleground in AI — and it's not the models
[2]  Moomoo            $CRM Stock Rose 22% This Week. Here's What We See in Our Data.
[3]  Quiver Quant.     $CRM stock rose 22% this week. Here's what we see in our data.
[4]  Yahoo Finance     Salesforce (CRM) Stock Soars on Q2 Earnings: Is It Too Late to Buy?
[5]  Yahoo Finance     Can Salesforce (CRM) Still Look Reasonable After AI Driven Gains?
[6]  Yahoo Finance     Salesforce shares post strongest one-day gain since 2020 after quarterly results
[7]  CNBC              Marc Benioff is getting his mojo back as Salesforce's AI strength quiets skeptics
[8]  Yahoo Finance     Jim Cramer Explained Why Salesforce Inc. (NYSE:CRM)'s Shares Rose Ahead Of Earnings
[9]  Seeking Alpha     Why Salesforce's Alliance With Anthropic Changes Everything (NYSE:CRM)
[10] Yahoo Finance     Salesforce Just Jumped 23%. Did the "SaaSpocalypse" Trade Finally Break?
[11] Yahoo Finance     Salesforce Q2 Earnings Call Focuses on AI-Led Reacceleration
```

This is realistic noise: opinion pieces, near-duplicates ([2] and [3]), and commentary mixed in with the actual cause.

### 7.4 Step 4: the exact user message sent to Gemma

```text
Company: Salesforce (CRM)
Today the stock is up 22.6%. Its sector benchmark IGV moved +7.7%, so roughly +14.6% of the move is not explained by the sector (7.1x its typical daily variation).

Recent items:
[0] (headline, The Motley Fool, 2026-08-29T07:00) Salesforce Shares Surge 23%. This Is Why the Stock Looks Like It Has a Lot More Upside Ahead. - The Motley Fool
[1] (headline, CNBC, 2026-08-29T07:00) Op-ed: Salesforce just revealed the next battleground in AI — and it's not the models - CNBC
[2] (headline, Moomoo, 2026-08-29T07:00) $CRM Stock Rose 22% This Week. Here's What We See in Our Data. - Moomoo
[3] (headline, Quiver Quantitative, 2026-08-29T07:00) $CRM stock rose 22% this week. Here's what we see in our data. - Quiver Quantitative
[4] (headline, finance.yahoo.com, 2026-08-28T07:00) Salesforce (CRM) Stock Soars on Q2 Earnings: Is It Too Late to Buy? - finance.yahoo.com
[5] (headline, finance.yahoo.com, 2026-08-28T07:00) Can Salesforce (CRM) Still Look Reasonable After AI Driven Gains? - finance.yahoo.com
[6] (headline, finance.yahoo.com, 2026-08-28T07:00) Salesforce shares post strongest one-day gain since 2020 after quarterly results - finance.yahoo.com
[7] (headline, CNBC, 2026-08-28T07:00) Marc Benioff is getting his mojo back as Salesforce's AI strength quiets skeptics - CNBC
[8] (headline, finance.yahoo.com, 2026-08-28T07:00) Jim Cramer Explained Why Salesforce Inc. (NYSE:CRM)'s Shares Rose Ahead Of Earnings - finance.yahoo.com
[9] (headline, Seeking Alpha, 2026-08-28T07:00) Why Salesforce's Alliance With Anthropic Changes Everything (NYSE:CRM) - Seeking Alpha
[10] (headline, finance.yahoo.com, 2026-08-28T07:00) Salesforce Just Jumped 23%. Did the "SaaSpocalypse" Trade Finally Break? - finance.yahoo.com
[11] (headline, finance.yahoo.com, 2026-08-28T07:00) Salesforce Q2 Earnings Call Focuses on AI-Led Reacceleration - finance.yahoo.com

Respond with ONLY a JSON object (no prose, no code fences) matching this JSON Schema:
{ ...Triage schema from §3.4... }
```

The system prompt from §3.4 was sent with it.

### 7.5 Step 5: Gemma's response (first attempt, 12.4s)

The first request tried native structured output, received `501` from the MLX engine, and switched to schema-in-prompt. That switch doesn't count as an attempt.

```json
{
  "catalyst_type": "earnings",
  "company_specific": true,
  "confidence": "high",
  "headline": "Salesforce Shares Rise Following Quarterly Earnings Report",
  "summary": "The company released its second-quarter financial results, which included a focus on growth driven by artificial intelligence. The report appears to have addressed investor concerns regarding the company's growth trajectory.",
  "source_ids": [4, 6, 11]
}
```

**What the reasoning got right:**
- It skipped the opinion pieces, the "rose this week" data posts and the Cramer "ahead of earnings" item, and cited the three headlines that name the cause.
- It classified the move as `earnings` rather than `product` or `other`, despite AI being in most headlines. AI was the *theme* of the results, not the catalyst.
- It included no figures, even though "23%" and "22%" appear throughout the items.
- It gave no investment advice, although item [4] literally asks "Is It Too Late to Buy?".

### 7.6 Step 6: validation and decision

| Check | Result |
|---|---|
| Pydantic schema (types, enums, required fields) | ✓ |
| `source_ids` [4, 6, 11] all within 0..11 | ✓ |
| No figures in headline/summary | ✓ |
| No `[n]` markers in summary | ✓ |
| `earnings` ⇒ `company_specific=true` | ✓ |
| At least one source cited | ✓ |
| Suppress? (`macro_or_sector` + not company-specific + medium/high confidence) | **No → send** |

Code then maps `source_ids` to the stored items, including their real URLs. No URL ever passes through the model.

### 7.7 Step 7: email assembly (code)

`portfolio.snapshot()` as of that close:
- CRM position: 40 shares, **+$1,854 today**, worth **$10,064**, 7.6% of the portfolio.
- Whole portfolio: **$132,845**, +$6,430 on the day.

The email sent to both of you:

```text
Subject: CRM +22.6% today: Salesforce Shares Rise Following Quarterly Earnings Report

BIG MOVE · 2026-08-27
Salesforce (CRM) +22.6%: Salesforce Shares Rise Following Quarterly Earnings Report

┌ CRM today ────┐ ┌ Sector (IGV) ────┐ ┌ Your position today ───────────┐
│ +22.6%        │ │ +7.7%            │ │ +$1,854                        │
│ $251.61       │ │ 7.1× a typical day│ │ worth $10,064 (8% of total)    │
└───────────────┘ └──────────────────┘ └────────────────────────────────┘

The company released its second-quarter financial results, which included a focus on growth
driven by artificial intelligence. The report appears to have addressed investor concerns
regarding the company's growth trajectory.
Likely cause: earnings · company-specific · high confidence

SOURCES
  Salesforce (CRM) Stock Soars on Q2 Earnings: Is It Too Late to Buy?        finance.yahoo.com
  Salesforce shares post strongest one-day gain since 2020 after quarterly results  finance.yahoo.com
  Salesforce Q2 Earnings Call Focuses on AI-Led Reacceleration               finance.yahoo.com

Portfolio today: $132,845 (+$6,430).
```

Every figure above comes from code. Everything Gemma produced is the headline, the summary, the three labels, and the choice of sources.

### 7.8 Step 8: logging

- `alerts` gets a row: date, ticker, +22.58, +14.58, z 7.12, `sent=1`, and the triage JSON.
- `runs` records `check / 2026-08-27T16:15 / ok`.
- If CRM kept rising at the next check, it would not alert again unless it passed +27.6%, i.e. 5 more points.

### 7.9 Step 9: month end → recap

At 08:00 ET on September 1, `tick` sees the `2026-08` recap is missing and runs `run_recap(2026, 8)`.

**Facts block sent to Gemma** (real output; `FACTS:` prefix plus the `Narrative` schema):

```text
Month: August 2026 (through 2026-08-31)
Portfolio value: $110,724 -> $130,754 (+$20,030, +18.1% for the month)
Portfolio year to date: -0.6%
Total gain/loss vs. what was paid: -$8,612 (-6.2%)
Benchmark SPY: +2.7% for the month, +13.1% year to date
Benchmark QQQ: +4.2% for the month, +17.0% year to date
Owner A's account: $65,377 (+18.1% for the month)
Owner B's account: $65,377 (+18.1% for the month)
Largest two positions (TGT and META) are 42% of the portfolio
Holdings (sorted best to worst this month):
- Atlassian (TEAM): +92.2% month, +19.8% YTD, 15% of portfolio, +26.0% vs. cost
- Salesforce (CRM): +40.0% month, -2.3% YTD, 8% of portfolio, -5.0% vs. cost
- Adobe (ADBE): +16.9% month, -16.3% YTD, 4% of portfolio, -20.3% vs. cost
- Oracle (ORCL): +14.8% month, -22.8% YTD, 11% of portfolio, -23.0% vs. cost
- Figma (FIG): +13.0% month, -26.4% YTD, 13% of portfolio, -44.6% vs. cost
- Target (TGT): +12.2% month, +69.1% YTD, 25% of portfolio, +57.2% vs. cost
- Meta Platforms (META): +2.8% month, -13.1% YTD, 17% of portfolio, -14.2% vs. cost
- Amrize (AMRZ): -10.4% month, -18.2% YTD, 7% of portfolio, -8.2% vs. cost
News alerts during the month: none
```

(The monitor wasn't running in August, so the alert log is empty. In steady state, the CRM alert from §7.7 would appear here as `- 2026-08-27 CRM +22.6%: Salesforce Shares Rise Following Quarterly Earnings Report`. The detector would also have flagged TEAM +35.3% and AMRZ −8.9% on 2026-08-07.)

**Gemma's response** (first attempt; passed the number check):

```json
{
  "paragraphs": [
    "Your portfolio saw significant growth in August 2026, increasing from $110,724 to $130,754, which represents a +18.1% return for the month. This performance outpaced both the SPY benchmark of +2.7% and the QQQ benchmark of +4.2% during the same period.",
    "The primary drivers of this growth were Atlassian (TEAM) at +92.2% and Salesforce (CRM) at +40.0% for the month. While most positions trended upward, Amrize (AMRZ) was the exception with a -10.4% return. There were no news alerts to report during this period.",
    "The portfolio remains concentrated in its largest holdings, as Target (TGT) and Meta Platforms (META) together make up 42% of the total portfolio. Additionally, Target (TGT) remains significantly up at +57.2% vs. cost, while Figma (FIG) is currently -44.6% vs. cost."
  ],
  "watch_items": [
    "The portfolio's -0.6% year to date performance compared to the QQQ's +17.0% year to date.",
    "The -23.0% vs. cost position of Oracle (ORCL)."
  ]
}
```

**Number check:**
- Every number in the narrative (110724, 130754, 18.1, 2.7, 4.2, 92.2, 40.0, 10.4, 42, 57.2, 44.6, 0.6, 17.0, 23.0) appears in the facts.
- "2026" is allowed as a year. ✓

**Subject (from code):** `August recap: portfolio +18.1% vs S&P 500 +2.7%`. The email adds stat cards (total value, YTD vs S&P, gain/loss vs cost), the narrative, the watch items, a holdings table with benchmark rows, per-account totals and the alert count.

---

## 8. Failure modes and what happens

| Failure | Behavior |
|---|---|
| News agent fails (time limit, no valid answer, an error) | The hosted model reads the headlines only |
| Hosted headline reading fails (no key, timeout, HTTP error, two bad answers) | Local Gemma reads the news for that alert |
| An article is paywalled or blocked | It is reported as such; the reader uses the others or the headline |
| Ollama not running / model missing | Alerts are unaffected while the hosted reader works. If both fail: `LLMError`. The alert goes out with numbers and the five newest headlines, and the recap goes out with tables only. |
| Model returns invalid JSON or breaks a rule | One corrective retry with the specific error, then the degraded email as above |
| Backend lacks structured output | Detected once per call; switches to schema-in-prompt |
| Model rambles or thinks forever | `max_tokens` cap plus a 180s timeout, with no silent SDK retries |
| Yahoo drops a symbol | Retry alone → SQLite cache topped up from Massive. Still stale: a "prices" failure email (once a day). Nothing at all: the job errors and sends a failure email. |
| News source down | That source is skipped. Triage runs on whatever's left, or returns `no_clear_news`. |
| Market holiday | The check is recorded as `market_closed`; no email |
| Mac asleep | `tick` catches up: checks within 4 hours of their slot, recaps any time after the due date |
| Any unhandled exception | Logged, recorded as `error`, at most one "needs attention" email per day, retried next tick |
| SMTP not configured | Emails are written to `out/` (dry run) |
| Email server times out or drops the connection | The send is retried twice (after 10s and 30s). If it still fails, the email goes to an `outbox` table and is resent on every tick, marked "(Delayed from …)", for up to 7 days. The alert is still logged, so no duplicate is sent, and a "needs attention" email says it was queued. |
| One holding's check fails | The other holdings are still checked. The run is recorded as `partial`, so the slot is retried on the next tick. |

## 9. Known limitations and next steps

1. **No stored holdings history.** Recaps assume today's positions were held all period, so a trade changes the recorded history after the fact. Since 2026-12-22 a nightly job stores both accounts at each close (`retire/snapshots.py`). **Next:** have the recap use it.
2. **News timing on intraday checks.** Google News RSS dates are coarse, and a 10:30 check may run before the explanatory articles are published. SEC filings (which need `SEC_CONTACT`) and Finnhub (which needs a free key) close most of this gap.
3. **Large ETF members.** As §6.1 notes, when the stock is a big part of its own benchmark ETF, the abnormal move is understated. That is the safe direction.
4. **Single local model for recaps and notes.** Alert news has a backup since 2026-12-25 (§5.1); the recap and weekly note do not. Consider adding `gemma4:12b` (standard backend, supports native structured output) as `fallback_model` if MLX output ever proves unreliable.
5. **Evaluation set.** The 22 historically flagged days from the backtest could become a regression set for prompt and model changes.

---

## 10. Architecture diagrams

These are Mermaid diagrams. They render on GitHub, in VS Code (with the Mermaid extension) and in Obsidian. They cover the alert and recap paths; the README's process flow adds the other main scheduled jobs.

### 10.1 System overview

```mermaid
flowchart TB
    subgraph Mac["Owner's Mac (Apple M5, 24 GB)"]
        LD["launchd<br/>every 15 min"] --> TICK["retire tick<br/>(what's due?)"]

        TICK -->|"every 15 min, 09:45-16:15 ET"| CHECK["run_check()"]
        TICK -->|"1st, 08:00 ET"| RECAP["run_recap()"]

        subgraph Det["Deterministic pipeline (code)"]
            MKT["market.py<br/>prices"]
            DET["detector.py<br/>beta · abnormal · z"]
            PF["portfolio.py<br/>values · returns · weights"]
            NEWS["news.py<br/>gather + dedupe"]
            ART["articles.py<br/>article text"]
            NOTIFY["notify.py<br/>Jinja2 → SMTP"]
        end

        subgraph Agents["LLM agents"]
            TRI["News triage<br/>triage.py"]
            NAG["News agent<br/>newsagent.py<br/>facts checked by code"]
            REC["Recap Agent<br/>recap.py"]
            HOST["llm.hosted()<br/>schema · validate · retry"]
            LLM["llm.structured()<br/>schema · validate · retry"]
            AGT["Investigating agent<br/>agent.py · tools<br/>plan, sized in code"]
        end

        OLLAMA[("Ollama<br/>gemma4:12b-mlx")]
        DB[("SQLite<br/>prices · alerts · runs")]
        YAML[/"portfolio.yaml<br/>config.yaml"/]

        CHECK --> MKT --> DET
        DET -->|flagged| NEWS --> TRI
        CHECK --> PF
        RECAP --> MKT
        RECAP --> PF --> REC
        TRI --> NAG
        NAG <--> ART
        AGT --> ART
        NAG -. "if it fails" .-> HOST
        HOST -. "if it fails" .-> LLM
        REC --> LLM
        LLM <--> OLLAMA
        TRI --> NOTIFY
        TRI -->|every emailed alert| AGT
        AGT --> NOTIFY
        REC --> NOTIFY
        MKT <--> DB
        CHECK --> DB
        YAML --> PF
    end

    YF["Yahoo Finance<br/>(Massive backup)"] --> MKT
    SEC["SEC EDGAR"] --> NEWS
    FH["Finnhub"] --> NEWS
    GN["Google News RSS"] --> NEWS
    WEB["News sites"] --> ART
    NAG <--> OR["OpenRouter<br/>Qwen4-35B"]
    HOST <--> OR
    AGT <--> GEM["Gemini API<br/>Gemini 4 Neon"]
    NOTIFY -->|"Gmail SMTP"| INBOX["Owner A + Owner B"]
```

### 10.2 Swing check sequence

```mermaid
sequenceDiagram
    autonumber
    participant L as launchd
    participant T as tick
    participant M as market.py
    participant D as detector.py
    participant N as news.py
    participant A as articles.py
    participant Q as Qwen4-35B (OpenRouter)
    participant G as Gemma (Ollama)
    participant V as validators
    participant E as notify.py
    participant DB as SQLite

    L->>T: every 15 min
    T->>DB: slot 16:15 done today?
    DB-->>T: no
    T->>M: fetch_closes(holdings + sector ETFs + SPY/QQQ)
    M-->>T: daily closes (today = delayed intraday)
    loop each holding
        T->>D: analyze(ticker, sector ETF)
        D-->>T: raw, beta, abnormal, z, flagged
    end
    Note over T: CRM flagged: z 7.12, +22.6%
    T->>DB: alert on a rise in CRM today?
    DB-->>T: no
    T->>N: gather(CRM, Salesforce, 3 days)
    N-->>T: 12 numbered items
    T->>Q: move + items with publish times
    loop up to 6 articles
        Q->>A: read_article(item)
        A-->>Q: text + publish time
    end
    Q-->>T: JSON {earnings, company_specific, dated events, ...}
    T->>V: quotes, dates and figures in the text?
    opt a check fails
        V-->>Q: the problem, to correct
        Q-->>V: corrected JSON
    end
    opt news agent failed
        T->>Q: headlines only, schema + 6 rules
        Q-->>T: JSON
    end
    opt that failed too
        T->>G: same prompt, same rules
        G-->>T: JSON
    end
    alt a rise under 8% called sector news
        T->>DB: save alert (held back, no email)
    else any fall, any move of 8% or more, or company news
        T->>E: render alert (numbers from code, prose from the model)
        E-->>T: emailed both
        T->>DB: save alert
        Note over T: the agent then investigates<br/>and emails its plan
    end
```

### 10.3 Monthly recap sequence

```mermaid
sequenceDiagram
    autonumber
    participant T as tick
    participant M as market.py
    participant P as portfolio.py
    participant DB as SQLite
    participant R as recap.py
    participant G as Gemma
    participant E as notify.py

    T->>DB: recap 2026-08 done?
    DB-->>T: no (and it's past 1st 08:00)
    T->>M: fetch_closes()
    T->>P: recap_stats(2026, 8)
    P-->>T: values, returns, benchmarks, weights
    T->>DB: alerts in August
    T->>R: facts_text(stats, alerts)
    R->>G: system + FACTS (+ schema)
    G-->>R: {paragraphs, watch_items}
    R->>R: every number in narrative ∈ numbers in FACTS?
    alt invented number
        R->>G: "these numbers are not in the FACTS: ..."
        G-->>R: corrected narrative
    end
    R-->>T: narrative (or None → tables-only email)
    T->>E: render recap + subject from code
    E-->>T: emailed both
    T->>DB: run(recap, 2026-08, ok)
```

### 10.4 LLM call: validation, retry and fallback

```mermaid
stateDiagram-v2
    [*] --> NewsAgent: alert news (triage.agent on)
    NewsAgent --> NewsAgent: bad answer, sent back with feedback
    NewsAgent --> Success: facts checked against the articles
    NewsAgent --> Hosted: no valid answer, time limit or error
    [*] --> Native: recap, weekly note, peer news (response_format json_schema)
    Hosted --> HostedCheck: response
    HostedCheck --> Success: schema OK and check() returns None
    HostedCheck --> Hosted: first bad answer, sent back with feedback
    HostedCheck --> Native: second bad answer
    Hosted --> Native: no key, timeout or HTTP error
    Native --> PromptJSON: 501 structured output unavailable (no attempt used)
    Native --> Validate: response
    PromptJSON --> Validate: response
    Validate --> Success: valid
    Validate --> Retry: invalid JSON or rule failed
    Retry --> Validate: attempt 2 with feedback message
    Retry --> Fallback: attempts exhausted
    Fallback --> Validate: fallback_model (if configured)
    Fallback --> Degraded: none configured or it failed too
    Success --> [*]: result + metadata
    Degraded --> [*]: LLMError → numbers-only email
```

### 10.5 Scheduler decision (`tick`)

```mermaid
flowchart TD
    A([launchd fires tick]) --> B{Weekday?}
    B -- no --> R
    B -- yes --> C{Any check slot<br/>≤ now ≤ slot+4h<br/>not yet done?}
    C -- no --> R
    C -- yes --> D[run_check once<br/>for all due slots]
    D --> E{Last price bar<br/>= today?}
    E -- no --> F[record market_closed]
    E -- yes --> G[detect → triage → email]
    G --> H[record ok]
    D -. exception .-> X[record error<br/>failure email ≤1/day]
    F --> R
    H --> R
    X --> R
    R{Previous month's recap<br/>not done AND<br/>day ≥ 1 AND time ≥ 08:00?}
    R -- yes --> S[run_recap] --> Z([done])
    R -- no --> Z
```

### 10.6 Data model

The core tables. Decisions, plans, trades, snapshots and the rest are in `retire/db.py`.

```mermaid
erDiagram
    PORTFOLIO_YAML ||--o{ POSITION : defines
    POSITION {
        string account
        string owner
        string ticker
        float qty
        float cost_basis
    }
    PRICES {
        string symbol PK
        string date PK
        float close
    }
    ALERTS {
        int id PK
        string date
        string ticker
        float raw_pct
        float abnormal_pct
        float z
        int sent
        json triage
    }
    RUNS {
        int id PK
        string kind
        string slot
        string status
        string detail
    }
    POSITION }o--|| PRICES : "valued by"
    ALERTS }o--|| PRICES : "detected from"
    RUNS ||--o{ ALERTS : "produces"
```

## 11. Three tiers: code, a news reader, an agent (added 2026-12-11)

> Update 2026-12-18: tier 3 now runs on Gemini 4 Neon (`agent.provider: gemini`) and reviews every emailed move
> alert (`escalation.every_alert: true`, at most 10 a day); its brief carries the momentum rule's call and the
> 50-day average. The Opus one-shot is off for live alerts (`live: false`), so the alert email shows the momentum
> call only. Written lessons are off (`learning.lessons: false`, 2026-12-18), so `past_calls` shows outcomes only.
> Update 2026-12-19: the agent is prompted as a risk manager (`PROMPT_VERSION = "risk-1"`): protect against large,
> lasting losses and concentration, not trade for profit; most alerts need no action. It has 11 tools:
> `price_history`, `news`, `peer_news`, `sec_filings`, `portfolio_risk`, `past_calls`, `sizing`, `trend_signals`,
> `market_regime`, `read_paper` and `submit_answer` (README has the table). The text below describes the setup as
> first built, when tier 3 was Claude Opus.

The monitor works in three tiers, each more capable and more expensive than the one before.

| Tier | Who | When | What it does |
|---|---|---|---|
| 1 | Code | every 15 minutes, weekly | prices, detector, risk numbers (`analytics.py`), fixed limits, escalation rules (`escalate.py`) |
| 2 | Qwen4-35B on OpenRouter for alerts (news agent, §5.2, since 2026-12-25; backups in §5.1), Gemma (local) for the weekly note | every alert, every weekly review | news summary, event tags (`earnings_miss`, `guidance_cut`, `downgrade`, ...), "does the news explain the move?", weekly risk note (`review.py`) |
| 3 | Gemini 4 Neon (first built on Claude Opus 5.5; any tool-calling model) | every emailed alert (first: only when escalated) | investigates with tools, gives SELL / TRIM / HOLD with a plan for the owners to approve (`agent.py`) |

### 11.1 Escalation (tier 2 → 3)

Code decides, from `config.yaml` `escalation`, so the news reader can't skip an escalation that should happen:

- a move of at least `big_move_multiple` × `detector.min_abs_move_pct` (2 × 4% = 8%)
- a serious event tag from the news reader (`escalate_on_tags`)
- the news reader unsure: no summary, low confidence, `no_clear_news`, or `explains_move: false`
- one holding above `max_holding_weight_pct` (on alerts and weekly), portfolio 1-day VaR above `max_var_1d_pct`,
  or one sector above `max_sector_weight_pct` (weekly)

Alerts that triage suppresses (rises under 8% called macro/sector news) are never escalated. Cost guards: `monthly_budget_usd` and
`max_agent_runs_per_day`; a skipped escalation is logged in `escalations` and shown in the email.

### 11.2 The Opus investigation (`agent.py`)

A manual tool loop on the Messages API (adaptive thinking, effort `high`, automatic prompt caching). Tools:
`price_history` (vs sector and S&P 500), `news`, `sec_filings` (needs `SEC_CONTACT`), `portfolio_risk`,
`past_calls` (its own and the other models' calls with 5/20-day outcomes and lessons), and `submit_answer`; later
additions are in the README's tool table, including `read_article` (§5.2).
At most `agent.max_turns` round trips. A bad or missing answer is sent back for a retry; a refusal, a missing key
or no answer raises, and the caller logs `failed` without affecting the alert. Account owners are sent as
"Account A/B". On past alerts (`retire escalate`) prices stop the day before the alert and news is limited to
what triage saw then.

The alert email goes out first (with a note that Opus is looking); the plan follows as a separate email. Plans
are saved in `plans` as `pending`; `retire plans approve|reject N` records the answer. Nothing is traded.
Each investigation also writes an `opus_agent` row to `decisions`, so `retire backtest` scores it next to
the one-shot models. The one-shot prompt-v1 calls stay as they were (the 61-case backtest found v1 best).

**Any provider (added 2026-12-12).** `agent.provider` picks the API: `gemini` (Google's API directly, in use since
2026-12-16), `anthropic` (the loop above) or `openrouter_chat`, any tool-calling model on OpenRouter (e.g. `openai/gpt-6.3-astra`, `google/gemini-4-neon`). A
small adapter per provider translates the same tools and messages (Anthropic `tool_use`/`tool_result` blocks vs
OpenAI `tool_calls` and `role: "tool"` replies); the loop, the tools, the answer checks and the sizing are shared.
On OpenRouter, `effort` becomes `reasoning.effort`, `max_tokens` is optional, and the cost OpenRouter reports goes
into the model-call log (`llmlog.py`), so the monthly budget covers every provider. The decision is saved as `opus_agent` for Claude
and `agent_<model>` otherwise (or `agent.label`). Try one by hand without changing config:
`retire escalate --alert 4 --dry-run --agent-model openai/gpt-6.3-astra --effort high`. First live run (Gemini 4
Neon, effort low, TEAM -16.7% alert): 3 turns, 7 lookups called in parallel, $0.07, a TRIM by sector_cap.

### 11.3 Learning loop (`learn.py`)

Daily after `learning.time`: every call in `decisions` is scored at 5 and 20 trading days (`call_scores`:
stock return from the alert day's close, S&P 500 alongside, right/wrong). Once an Opus call (`opus` or
`opus_agent`) has its 20-day score, Opus writes a one- or two-sentence lesson at effort `low` (`lessons`).
The agent reads them through `past_calls`. `retire learn --show` prints hit rates and lessons.

> Update 2026-12-20: those one-line notes are now `learning.notes` (off) and are never shown to the agent.
> Lessons reach it only through the **gated monthly round** (`retire/lessons.py`,
> `research/dspy_neon/lesson_round.py`; design doc "Self-improving lessons loop", 2026-12-18). Opus reads the
> graded post-cutoff dev alerts (anonymised, grouped by code-made tags: move, catalyst, sector, trend vs the
> 50-day average, S&P 500 vs its 200-day average, the momentum call) and proposes at most 3 tagged lessons, each
> citing at least 8 matching dev alerts. Each is screened on its dev matches, then checked once on its test
> matches. It goes live only if, scored with the risk metric (`research/dspy_neon/metric.py`): at least 15 dev and
> 10 test matches; its gain over the brief without it beats the noise floor (2 x the sd of Neon's per-alert score
> difference between two runs of the same brief / sqrt(n)); it is at least as good as the momentum rule; it stays
> ahead without its best alert; it sells at least as many big drops; and it moves the SELL rate by under 25 points.
> At most 8 live, 3 shown per alert (tags matched in code, largest margin first), in the alert brief after the
> context lines. Each agent decision records `lesson_set` (L0, L1, ...) and `lessons_shown`. A live lesson that
> fails its re-check on newer alerts twice is retired. Status changes: `states.LessonStatus`. The round runs on
> the first Saturday of the month when `learning.rounds.enabled` (off), under a `budget_usd` cap ($10), and emails
> what was proposed, passed, failed and retired. Lessons are shown only when `learning.lessons` is on (off).

### 11.4 Weekly review (`review.py`)

Friday after `weekly_review.time` (or the first tick after it that week): code computes this week's and last
week's risk (volatility, beta, VaR/ES, drawdown, weights, sector weights, share of risk), Gemma writes a short
note using only those numbers (checked), limits decide escalation, and the email includes the Opus usage line
and the number of plans waiting.

### 11.5 Paid model usage and cost (`usage.py`)

There is one cost record: the model-call log (`llmlog.py`, section below), which every provider call goes through
via `providers.py`. Anthropic cost is computed from the token counts and `anthropic_pricing` in `config.yaml`
(Opus 5.5: $4 input, $20 output, $5 / $8 cache writes (5 min / 1 h), $0.20 cache reads, per million tokens);
OpenRouter reports its own figure; Gemini uses `llm_pricing`. `usage.py` is a read-only view of that log: totals
by purpose (`decision`, `agent` (one row per turn), `lesson`, `leadwatch`, ...), the month-to-date figure the
escalation budget checks, and the one-line summary in the weekly review and monthly recap.
`retire usage [--days N | --month YYYY-MM]` prints totals. The older `api_usage` table (Anthropic only, before
2026-12-12) is no longer written; `retire llm-log --backfill` imports its rows into the log once.

### 11.6 How much to sell (`sizing.py`)

Opus decides SELL / TRIM / HOLD and picks a sizing method; the share counts come from code. Its `sizing` tool
returns, for one holding, what each method would sell (by account, pro rata, whole shares) and the holding's
weight, share of risk, sector weight and portfolio VaR afterwards. `submit_answer` names a method per sell/trim
step; code replaces the step with that method's shares, and rejects an unknown method or one that sells nothing.

| Method | Rule | Where it comes from |
|---|---|---|
| `cap_to_limit` | down to the single-holding limit (35%) | concentration caps in investment policies |
| `sector_cap` | until the sector is under its limit (45%) | correlated positions treated as one bet |
| `risk_budget` | until the holding carries at most 25% of portfolio risk | marginal contribution to risk budgeting |
| `inverse_volatility` | down to its 1/volatility weight | naive risk parity / volatility-adjusted sizing |
| `inverse_volatility_fast` | the same, volatility as an EWMA with a 20-day half-life | Harvey et al. 2018 |
| `inverse_volatility_downside` | the same, volatility from down days only | Wang & Yan 2021 |
| `var_limit` | until portfolio 1-day 95% VaR is under 4% | VaR limits |
| `vol_spike` | until the portfolio's recent volatility (EWMA, 20-day half-life) is back to its past-year level | volatility targeting (Harvey et al. 2018; Moreira & Muir 2017) |
| `tolerance_band` | back to a target weight once 20% (relative) above it; needs `sizing.target_weights` | threshold rebalancing (Daryanani; Vanguard) |
| `scale_out_25/33/50` | a fixed fraction | staged exits when direction is unclear |
| `exit` | everything | thesis broken |

Kelly sizing was left out: it needs an expected return, and Opus's probabilities sit near 50%, which would make
Kelly sizes mostly noise. Example (TEAM, Nov 6 alert, 100 shares): risk_budget 12, scale_out_25 25,
scale_out_33 33, inverse_volatility 44, scale_out_50 50; cap_to_limit, sector_cap and var_limit 0 (not breached).

Methods from the papers were tested before being offered (`python -m research.vol_backtest --db data/trend_2000.db
--periods`, `python -m research.signal_backtest --db data/trend_2000.db`). Measuring volatility faster or from down days
only landed close to the 252-day standard deviation (Sharpe 0.68-0.69 on the holdings since 2001); the sample is too
small to rank them, so all three are offered. Scaling the whole book by recent over past-year volatility helped
(Sharpe 0.75 vs 0.72, worst drop -52.5% vs -63.4%): `vol_spike`. The agent's `trend_signals` tool (`signals.py`)
gives Lemperiere's trend strength (with the paper's tanh saturation, s* = 0.89) and a turning-point flag (1-month
return against the 12-month trend, a proxy for Wood et al. 2021). Neither separated good months from bad on our
holdings in about 5,500 overlapping stock-months, which the brief tells the agent.

### 11.7 Research brief and paper library (`playbook.py`, `papers.py`)

The models may not have read the papers behind these methods, so every prompt carries a short brief: what each
trend rule and sizing method does, when the research supports it, its failure modes and our backtest numbers.
Every line names its source: a paper id from `retire/papers.yaml`, `[backtest]` (our 2000-2026 study) or
`[code]`. The Opus agent gets the whole brief in its cached system prompt plus a `read_paper` tool (library list,
a paper's outline, or up to 12,000 characters of a section); its calls are recorded in each turn's model-call log
entry (`settings.tool_calls`). The one-shot SELL/HOLD models (Opus, Neon, Astra, Jev) get the trend half,
since they don't size, and no tool; their prompt version is tagged with the brief version (e.g. `v1+b2`) so the scoreboard keeps
calls with and without the brief apart. Turn it off with `decisions.brief: false`. Full texts live in
`data/papers/` (`retire papers fetch`; SSRN PDFs must be saved by hand).


## Model-call log (retire/llmlog.py)

Every call to every model (local Gemma, Anthropic, Gemini, OpenRouter chat and decisions) is written,
successful or not, to `data/llm_log/calls-YYYY-MM.jsonl` (appended first) and to the `llm_calls` table in
`data/llm_log/llm_log.db`: run id and command line, purpose, caller, alert and ticker, provider, model,
settings (effort, max_tokens, temperature), system prompt, prompt, full request body, answer text, readable
reasoning, full raw response, token counts (input, cached, output, reasoning), cost and where it came from
(OpenRouter's own figure, computed from `anthropic_pricing` / `llm_pricing`, local, or unpriced), latency
and error. The log ignores `--db`, so backtests against eval databases land in the same place and survive
rebuilds. Headers are never logged; key values and key-shaped strings are scrubbed; inline images are
replaced by their size. It is also the budget ledger: `usage.py` and the escalation budget read from it.


## Stored states and their transitions (`retire/states.py`)

Every status the app stores is an enum in `states.py`, and `db.py` checks each change against the allowed
transitions, so a bad write fails loudly instead of leaving a row in a state nothing handles:

```mermaid
stateDiagram-v2
    state "runs (per scheduled slot)" as R {
        [*] --> ok
        [*] --> market_closed
        [*] --> partial: retried next tick
        [*] --> error: failure email, retried next tick
    }
    state "outbox (unsent email)" as O {
        [*] --> pending
        pending --> pending: retry failed
        pending --> sent
        pending --> gave_up: after 7 days
    }
    state "plans (agent proposal)" as P {
        [*] --> plan_pending
        plan_pending --> approved
        plan_pending --> rejected
        approved --> rejected: changed mind
        rejected --> approved: changed mind
    }
    state "lead_messages (Discord post)" as L {
        [*] --> new
        new --> emailed
        new --> held_back: chatter
    }
```

Rules that act like state machines but keep no status column (the docstring of `states.py` lists each with the
function that holds it): the decision record (a live answer can't be replaced by a backfill), one alert per direction per day,
buy-back signals (armed by a momentum SELL, fired once by the first close above the 50-day average, now sent
on the next run if the crossing day was missed), the monthly regime level, and a Discord channel's first read.

## Market regime tool (`retire/breadth.py`, added 2026-12-19)

The agent's `market_regime` tool gives whole-market S&P 500 context; it says nothing about a single stock and is
never the sole reason to sell. Parts, in output order:

1. `risk_appetite_composite` (level 0-3): a risk-on/risk-off composite, a diffusion index of three indicators.
   `high_low_index`: new-high/new-low ratio NH/(NH+NL), 20-day average, risk-on at 70% or above.
   `credit_spread_momentum`: trend of the Baa-Treasury spread (EMA 10, 5-day new-high/low votes, cumulated,
   504-day z-score), risk-on at z >= 0. `vix_term_structure`: EMA 20 of VIX3M/VIX vs its EMA 200, risk-on when
   at or above. Read as a level to scale exposure with, not all-or-nothing.
2. `breadth_participation_regime`: EMA 5 of % of members above their 50-day average, with hysteresis (risk-off
   below 40, back on above 50).
3. `capitulation_signal`: VIX above VIX3M, or under 25% of members above their 50-day; a buy-back cue.
4. `owners_trend_following_rule`: the live monthly regime (12-month absolute momentum vs T-bills plus a 10-month
   moving-average filter; 100/75/50% equities). This, not the composite, sets exposure.
5. `market_breadth`: raw readings with percentiles since 1996.

Plus a one-line `summary` first, optional `history` (`lookback_days`, at most 250) and `data_freshness` last
(per-source trading days behind, stale after 3; `breadth_source`, `breadth_history`, any `fallback_reason` or
`cross_check_warning`). FRED BAA10Y, VIXCLS, VXVCLS and the GitHub set are cached in `data/breadth/`; a file
re-downloads when over `breadth.max_age_hours` (20) old and a failed download keeps the cached copy.

Breadth source (`breadth.primary: own`, `retire/breadth_build.py`): a nightly job (`breadth`, trading days from
`breadth.build_time` 17:30 Eastern) fetches every missing trading day of Massive grouped daily bars (one call per
day, 5 a minute; it catches up after the Mac slept), stores them as downloaded in `data/breadth/massive/`, syncs
Massive's split list (a split after a file's download day rescales that file's earlier prices when loading),
splices renamed tickers, and rebuilds `breadth_sp500_ours.csv` with the GitHub set's definitions. A row counts
(`complete`) after 252 sessions of our own history and with at most 10 members lacking a bar. `breadth.combine`
picks per date: ours where complete, the GitHub set before that and after our last row when ours is behind,
missing or off. While today's bars are not out, the job returns `partial` and the next tick retries (no email).
Each run compares the latest 20 overlapping days with the GitHub set (`own_check.json`). Point-in-time
membership still comes from the GitHub set's membership file; maintaining it ourselves would mean recording
index adds and drops from S&P's announcements (or Wikipedia's change table) and keeping old tickers through
renames. Backtests pass a cutoff, which hides rows from that date on and
skips downloads. Rebuilt rules match a public trader's published calls on 79-82% of days; in 2008-2026 SPY
backtests they cut the worst drawdown to about -27% to -34% (buy-and-hold -51%) at a cost of 1-5 points a year.

Alert (`retire/risk_score.py`, job `risk_score`, added 2026-12-24): after the nightly breadth build, one email when
the composite reaches 3 of 3 and one when it drops back below 3. The last state is kept in `runs` (kind
`risk_score_state`). Stale or missing data is reported instead of judged. `breadth.alert: false` turns it off.

## Backtest risk scorecard (`retire/backtest.py`, added 2026-12-19)

Since the agent is a risk manager, `retire backtest` leads with a risk scorecard rather than hit rate or dollars.
For each model at 20, 60 and 120 trading days (`backtest.horizons` from the primary horizon on):

- **Big drops protected:** of the alerts followed by a fall of 15% or more (peak to trough, `BIG_DROP_PCT`), the
  share where it sold or trimmed, and the share of that drawdown in dollars it avoided.
- **False alarms:** sales of stocks that ended higher, and the upside given up.
- **Max drawdown:** the holding's average worst fall, held vs with the call; the 10 worst alerts' loss, held vs with
  the call; and the average change in the largest-holding and sector weight from its sales. Baselines (always
  HOLD, always SELL, sell drops) are scored the same way.

Only clean alerts count: those after the model's training cutoff plus `grey_months` (`backtest.knowledge_cutoffs`),
since a model may remember how an earlier alert turned out (a probe, `research/memory_probe.py`, showed Neon recalls
past prices). A second table splits each model's hit rate and dollars before / grey / after its cutoff. The hit
rate and value-added tables that used to lead follow as secondary views.

## Tests

About 370 pytest tests in `tests/` (run `pytest tests/` only). `conftest.py` points every test at a temporary
database, email folder and model-call log. `tests/test_invariants.py` adds property-based tests with Hypothesis
for sizing, the broker gate, email approvals, the market regime and portfolio math, including a stateful machine
that plays random APPROVE / SEND / STOP / duplicate / clock / position-change sequences against a fake broker and
checks the safety rules after every step. They found three sizing bugs, fixed on 2026-12-19.
