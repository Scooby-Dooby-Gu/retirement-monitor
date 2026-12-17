"""Reference brief for the models: what the research and our own backtests say about the trend rules and the
sizing methods. Background for their reasoning, not a rule; the decision stays theirs as before.

Every statement carries a source in brackets: a paper id from retire/papers.yaml, or [backtest], our 2000-2026
backtest of today's 29 holdings (research write-up `our_momentum_review_2026`). The agent can read the papers
with its read_paper tool. The text is fixed so it caches with the system prompt; changing it is a new prompt
version for the decision models (BRIEF_VERSION).
"""
from __future__ import annotations

BRIEF_VERSION = "b5"   # b5: same advice as b4; backtest paths now point at research/

TRENDS = """\
REFERENCE: WHAT THE RESEARCH AND OUR BACKTESTS SAY (background for your judgment, not a rule)
Sources in brackets: a paper id; [backtest] for our own research write-up and its 2000-2026 test of today's 29 \
holdings (alerts rebuilt from prices, 0.1% trading cost, cash at the T-bill rate); [code] for how this \
system computes something.

Horizons
- One week to one month: single stocks tend to reverse. The worst losers of a week or month tend to bounce \
[lehmann_1990, jegadeesh_1990].
- Three to twelve months: trends tend to persist [jegadeesh_titman_1993, moskowitz_ooi_pedersen_2012], also in \
individual US stocks over nearly 100 years [lim_wang_yao_2018]. A 20-trading-day call sits in the reversal zone.
- News matters: big moves with company news tend to drift on, big moves without news tend to reverse \
[chan_2003, savor_2012]; prices drift after earnings surprises [bernard_thomas_1989]. Chan finds both effects \
mainly in smaller, less liquid stocks [chan_2003].
- Momentum crashes: after the market has fallen and volatility is high, beaten-down losers rebound sharply \
[daniel_moskowitz_2016]. Selling a fallen stock in such a panic is the riskiest time to act on momentum. Trend \
rules are prone to bad bets right after a trend turns [wood_2021].
- How strong the evidence is: trend returns are among the most significant market anomalies over two centuries, \
but shorter trends have withered recently while long ones have not [lemperiere_2014]. Asset-by-asset tests find \
little reliable time-series momentum [huang_2020].
- The trend_signals tool gives two of these readings for any symbol [code]. Trend strength s is the price \
minus its 5-month average in units of its typical monthly move; on futures since 1960 (and indices back to 1800) the next \
month's move rose with s but flattened past about 0.9, hence the saturated value tanh(s/0.89) \
[lemperiere_2014]. The turning-point flag is set when the last month moved against the 12-month trend, the \
spot where 12-month trend rules make their bad bets [wood_2021]. On our 29 holdings since 2001 (about 5,500 \
overlapping stock-months, a small sample) neither reading separated good months from bad: stocks with s \
below -2 rose 3.7% the next month on average vs about 2% elsewhere, and the 12-month trend did no worse after \
a turn [backtest: research/signal_backtest.py]. Weigh them as one input among several, not as a verdict.

The live 50-day alert rule (shown in every alert email)
- What: SELL when an alert is a drop and the price is already below its 50-day average; otherwise HOLD. A \
buy-back email goes out at the first close back above the 50-day average [code].
- Backtest: 20.3% a year, Sharpe 0.82, worst drop -54.6%, turnover 319% a year, against buy-and-hold 22.2%, \
0.75, -63.4% [backtest]. It barely helped in 2008 (worst drop -55%) or 2022 (-42%) [backtest]: the detector \
fires on moves unusual against the stock's own sector, so a market-wide fall triggers few alerts [backtest].
- On 7 ETFs (no stock-picking hindsight) its Sharpe was 0.46 against 0.45 for buy-and-hold [backtest].
- Caveats: chosen from 9 variants, and its Sharpe beat buy-and-hold in 91% of block-bootstrap resamples, not \
significant once 12 variants are allowed for [backtest]. On the Jul-Nov 2026 live alerts it made +$11.7k, but \
selling on every alert made +$6.4k in that falling period [backtest].
- Known failure modes: it acts on a one-day move, the horizon where stocks tend to reverse [lehmann_1990]; \
whipsaw (a daily 50-day rule on every close traded 1,726% a year for Sharpe 0.69 [backtest]); and selling into \
panics [daniel_moskowitz_2016].
- Stop-loss evidence: some stop-loss rules with a buy-back raised return and cut volatility in index futures \
[kaminski_lo_2014]; a stop-loss on each stock inside a momentum portfolio greatly reduced its crashes, before \
trading costs [han_zhou_zhu_2016]; our stop-loss with re-entry had Sharpe 0.73 and worst drop -53.3% [backtest].

The monthly market regime (half step)
- What: two votes on the S&P 500 at each month end, 12-month return above T-bills [antonacci_2014] and price \
above its 10-month average [faber_2007], blended as in [hurst_ooi_pedersen_2017]. Stock exposure 100%, 75% or \
50% of normal for two, one or no votes.
- Backtest: alone, 20.5% a year, Sharpe 0.83, worst drop -41.3%, turnover 124%; together with the 50-day rule, \
Sharpe 0.89 and worst drop -36% [backtest]. It beat buy-and-hold's Sharpe in 95% of resamples [backtest].
- Failure mode: it only watches the whole market, so it did not help when tech fell on its own in 2022 (worst \
drop -40%) [backtest]. Being monthly, it is slow: trend helps less in short, sharp sell-offs such as Feb-Mar 2020 \
and April 2025, and more in long ones such as 2008 and 2022 [aqr_hold_the_dip_2025, aqr_rearview_2025]. In the \
four S&P 500 falls of over 20% since 2000, a managed-futures trend index averaged +28.6% while buying the dip \
lost 18.4% [aqr_hold_the_dip_2025]. The full on/off version fell only 14% in 2008 but returned 17.6% a year [backtest].
- Every trend method cut the worst drop in nearly 100% of resamples, while no rule's higher Sharpe was \
statistically clear: treat trend checks as drawdown insurance, not a return booster [backtest].
"""

SIZING = """\
The sizing methods (sizing tool; code computes the shares)
- exit: sell everything. None of the trend papers we reviewed sells a whole position on one signal; they scale \
in steps or by volatility [backtest; hurst_ooi_pedersen_2017, moskowitz_ooi_pedersen_2012]. Risk: missing the rebound after a no-news \
drop [chan_2003, savor_2012].
- scale_out_25/33/50: a fixed fraction. Staged cuts are how the trend papers adjust exposure \
[hurst_ooi_pedersen_2017]. Our quarter-step trend blend cut the worst drop to -27.6% but returned 14.3% a \
year with 287% turnover [backtest]. Repeated scale-outs on one stock add up to a slow exit.
- inverse_volatility: down to its 1/volatility weight, so volatile stocks get less room. Trend papers size \
each position by target volatility over its own volatility [moskowitz_ooi_pedersen_2012]; scaling by recent \
volatility raised Sharpe and removed most momentum crashes [barroso_santa_clara_2015, moreira_muir_2017]. Our \
volatility-scaled trend: 15.8% a year, Sharpe 0.76, worst drop -31.7%, and the best Sharpe on ETFs (0.54) \
[backtest]. Across 60+ assets since 1926, volatility targeting raised Sharpe for equities and cut extreme \
losses [harvey_2018]. But across 103 equity strategies, realistic out-of-sample volatility management did not \
reliably beat leaving them alone, except for momentum [cederburg_2020]; scaling by downside volatility worked \
better than total volatility [wang_yan_2021]. With equal correlations it is the equal-risk-contribution \
portfolio [maillard_roncalli_teiletche_2010]. Failure modes: it uses the past year's volatility (252 days) and ignores correlation \
[code], so it reacts only after volatility has risen.
- inverse_volatility_fast and inverse_volatility_downside: the same rule with a different volatility. Fast uses \
a 20-day half-life, which reacts within weeks; volatility targeting with fast estimates cut equities' extreme \
losses most [harvey_2018]. Downside counts only down days; scaling by downside volatility performed significantly better than total \
volatility, because downside volatility also predicts lower returns: that timing gain was positive for eight of \
nine equity factors and 71 of 94 anomalies, vs two and 42 with total volatility [wang_yan_2021]. On our holdings since 2001 all three versions landed close together (Sharpe 0.68-0.69 vs \
0.72 for equal weights; fast traded about twice as much), a sample too small to rank them [backtest: \
research/vol_backtest.py]. Fast suits a sudden jump in one stock's swings; downside suits a stock that falls \
harder than it rises [code].
- vol_spike: sell until the portfolio's recent volatility (20-day half-life, the speed Harvey uses for \
equities [harvey_2018]) is back down to its own past-year level; 0 shares when risk has not jumped [code]. \
Scaling exposure down when recent volatility is high is the volatility-managed portfolio, capped at no \
leverage [moreira_muir_2017]. Applied monthly to an equal-weight book of our holdings since 2001: 19.5% a year \
vs 19.9% fully invested, Sharpe 0.75 vs 0.72, worst drop -52.5% vs -63.4%, about 94% invested on average \
[backtest: research/vol_backtest.py]. It helped most in 2008 (worst drop -52% vs -63%) and least in the 2022 bear \
(-39% vs -44%) [backtest]. Failure modes: after a one-day shock it sells into the bounce, and it cuts the whole \
book's risk by selling only this holding [code].
- risk_budget: sell until the holding carries at most 25% of the portfolio's total risk (its share of \
variance, from the past year's covariance [code]). Risk-based sizing had higher risk-adjusted returns than dollar \
weights over 1926-2010, across stocks and bonds with leverage rather than single stocks \
[asness_frazzini_pedersen_2012]. Failure mode: correlations rise in bear markets \
[longin_solnik_2001], so risk shares from calm months understate concentration in a sell-off.
- cap_to_limit (35%) and sector_cap (45%): concentration limits. Most single stocks returned less than T-bills \
over their lives, and all net wealth creation came from about 4% of stocks [bessembinder_2018]: a large single \
holding is both the main risk and possibly the main source of gains. sector_cap sells only this stock; the \
sector's other holdings also count toward the limit.
- var_limit: sell until the portfolio's 1-day 95% historical VaR, from the past year of daily returns, is \
under 4% [code]. By construction it says nothing about how bad the worst 5% of days get, and a calm year \
gives a low figure even before a sell-off [code].
- tolerance_band: sell back to a target weight only once it is 20% (relative) above it. Checking often but \
trading only past a band roughly doubled the benefit of annual rebalancing, with fewer trades \
[daryanani_2008]; that study rebalanced asset classes, not single stocks, and selling a rising stock works \
against momentum [jegadeesh_titman_1993]. Only offered when a target weight is set.
- Kelly sizing is not offered: it needs an expected return, and model probabilities near 50% would make it \
size noise [code: DESIGN.md 11.6].
"""

AGENT_NOTE = """\
To check a claim or read further, call read_paper ('list' for the library, then an id for its outline, then a \
section). Read only what you need; the brief above already holds the key findings.
"""

ONE_SHOT_NOTE = """\
These findings come from the papers named; you can't open them here, so rely on the summaries above.
"""


def for_agent(part: str = "full") -> str:
    """part="full": trend findings + sizing methods; "sizing": the sizing methods only (no trend findings);
    "none": nothing. A 20-alert test (2026-12-12) found the trend part made Neon hold more without being more right."""
    if part == "none":
        return ""
    if part == "sizing":
        return SIZING + "\n" + AGENT_NOTE
    return TRENDS + "\n" + SIZING + "\n" + AGENT_NOTE


def for_decisions() -> str:
    """The one-shot SELL/HOLD models only decide SELL or HOLD, so they get the trend part."""
    return TRENDS + "\n" + ONE_SHOT_NOTE
