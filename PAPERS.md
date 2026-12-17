# Research library

The papers behind the sizing methods, trend rules and the research brief every model reads
(`retire/playbook.py`, which cites them by id). The agent opens them with its `read_paper` tool.

The PDFs are not stored here: they belong to their authors and publishers. Each entry links to the paper,
and where there is a free, legal copy, `python -m retire papers fetch` downloads it into `data/papers/`
(git-ignored) and extracts the text for the agent. The source list is `retire/papers.yaml`.

31 papers. *Cited in the brief* means the brief's text quotes this paper's finding.

### Jegadeesh, N. (1990). Evidence of predictable behavior of security returns. Journal of Finance 45(3).

[paper](https://doi.org/10.1111/j.1540-6261.1990.tb05110.x) · id `jegadeesh_1990` · cited in the brief

Individual stocks' one-month returns tend to reverse the next month.

### Lehmann, B. (1990). Fads, martingales, and market efficiency. Quarterly Journal of Economics 105(1).

[paper](https://doi.org/10.2307/2937816) · id `lehmann_1990` · cited in the brief

Stocks with the worst (best) returns over one week tend to rebound (fall back) the following week.

### Jegadeesh, N. & Titman, S. (1993). Returns to buying winners and selling losers. Journal of Finance 48(1).

[paper](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x) · id `jegadeesh_titman_1993` · cited in the brief

Stocks that rose most over the past 3-12 months keep beating those that fell, for about a year.

### Moskowitz, T., Ooi, Y.H. & Pedersen, L. (2012). Time series momentum. Journal of Financial Economics 104(2).

[paper](https://papers.ssrn.com/abstract=2089463) · [free copy](https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=2089463) · id `moskowitz_ooi_pedersen_2012` · cited in the brief

An asset's own past 12-month excess return predicts its next month, in 58 markets; positions are sized by 40% divided by the asset's volatility.

### Hurst, B., Ooi, Y.H. & Pedersen, L. (2017). A century of evidence on trend-following investing. Journal of Portfolio Management 44(1).

[paper](https://www.aqr.com/Insights/Research/Journal-Article/A-Century-of-Evidence-on-Trend-Following-Investing) · [free copy](https://www.aqr.com/Insights/Research/Journal-Article/A-Century-of-Evidence-on-Trend-Following-Investing?aqrPDF=1) · id `hurst_ooi_pedersen_2017` · cited in the brief

An equal blend of 1-, 3- and 12-month trend signals made money in every decade since 1880 and did best in big market sell-offs.

### Lim, B.Y., Wang, J. & Yao, Y. (2018). Time-series momentum in nearly 100 years of stock returns. Journal of Banking & Finance 97.

[paper](https://eprints.lancs.ac.uk/id/eprint/128366) · id `lim_wang_yao_2018` · cited in the brief

Time-series momentum also works on individual US stocks over nearly 100 years.

### Faber, M. (2007). A quantitative approach to tactical asset allocation. Journal of Wealth Management 9(4).

[paper](https://papers.ssrn.com/abstract=962461) · [free copy](https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=962461) · id `faber_2007` · cited in the brief

Holding an asset only when its price is above its 10-month average gave similar returns with much smaller drawdowns.

### Antonacci, G. (2013). Absolute momentum: a simple rule-based strategy and universal trend-following overlay. SSRN working paper.

[paper](https://papers.ssrn.com/abstract=2244633) · [free copy](https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=2244633) · id `antonacci_2014` · cited in the brief

Holding stocks only while their 12-month return beats T-bills cut drawdowns while keeping most of the return.

### Daniel, K. & Moskowitz, T. (2016). Momentum crashes. Journal of Financial Economics 122(2).

[paper](https://www.nber.org/papers/w20439) · [free copy](https://www.nber.org/system/files/working_papers/w20439/w20439.pdf) · id `daniel_moskowitz_2016` · cited in the brief

Momentum crashes come in panic states, after the market has fallen and volatility is high, when beaten-down losers rebound sharply; the crashes are partly forecastable.

### Barroso, P. & Santa-Clara, P. (2015). Momentum has its moments. Journal of Financial Economics 116(1).

[paper](https://papers.ssrn.com/abstract=2041429) · [free copy](https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=2041429) · id `barroso_santa_clara_2015` · cited in the brief

Scaling momentum by its recent (6-month) realised volatility nearly doubled its Sharpe ratio and removed most crashes.

### Moreira, A. & Muir, T. (2017). Volatility-managed portfolios. Journal of Finance 72(4).

[paper](https://www.nber.org/papers/w22208) · [free copy](https://amoreira2.github.io/alan-moreira.github.io/VolPortfolios_published.pdf) · id `moreira_muir_2017` · cited in the brief

Portfolios that take less risk when volatility is high produce large alphas and higher Sharpe ratios, though they cut risk in recessions and crises.

### Kaminski, K. & Lo, A. (2014). When do stop-loss rules stop losses? Journal of Financial Markets 18.

[paper](https://dspace.mit.edu/handle/1721.1/114876) · [free copy](https://dspace.mit.edu/bitstreams/0ac4d64e-37c1-48e4-9dac-04b657804f64/download) · id `kaminski_lo_2014` · cited in the brief

In daily index-futures data, some stop-loss rules (sell after a loss, buy back after a recovery) raised expected return while cutting volatility, at longer sampling frequencies.

### Chan, W. (2003). Stock price reaction to news and no-news: drift and reversal after headlines. Journal of Financial Economics 70(2).

[paper](https://dspace.mit.edu/handle/1721.1/28248) · id `chan_2003` · cited in the brief

Prices drift after bad news; extreme moves without public news tend to reverse. Both effects are mainly in smaller, less liquid stocks.

### Savor, P. (2012). Stock returns after major price shocks: the impact of information. Journal of Financial Economics 106(3).

[paper](https://repository.upenn.edu/handle/20.500.14332/34495) · id `savor_2012` · cited in the brief

Big price moves that come with information (analyst reports) drift on; moves without information reverse.

### Bernard, V. & Thomas, J. (1989). Post-earnings-announcement drift: delayed price response or risk premium? Journal of Accounting Research 27.

[paper](https://doi.org/10.2307/2491062) · id `bernard_thomas_1989` · cited in the brief

Prices keep drifting in the direction of an earnings surprise for weeks after the announcement.

### Maillard, S., Roncalli, T. & Teiletche, J. (2010). The properties of equally weighted risk contribution portfolios. Journal of Portfolio Management 36(4).

[paper](https://papers.ssrn.com/abstract=1271972) · [free copy](https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=1271972) · id `maillard_roncalli_teiletche_2010` · cited in the brief

The equal-risk-contribution portfolio (each holding carries the same share of total risk) is unique and sits between the minimum-variance and equal-weight portfolios; with equal correlations it is the inverse-volatility portfolio.

### Asness, C., Frazzini, A. & Pedersen, L. (2012). Leverage aversion and risk parity. Financial Analysts Journal 68(1).

[paper](https://www.aqr.com/Insights/Research/Journal-Article/Leverage-Aversion-and-Risk-Parity) · [free copy](https://www.aqr.com/-/media/AQR/Documents/Insights/Journal-Article/Leverage-Aversion-and-Risk-Parity.pdf) · id `asness_frazzini_pedersen_2012` · cited in the brief

Risk-parity portfolios (sized by risk, not dollars) had higher risk-adjusted returns than market-weight ones, 1926-2010; the authors run risk-parity funds.

### Longin, F. & Solnik, B. (2001). Extreme correlation of international equity markets. Journal of Finance 56(2).

[paper](https://econpapers.repec.org/RePEc:bla:jfinan:v:56:y:2001:i:2:p:649-676) · [free copy](https://repec.cepr.org/repec/cpr/ceprdp/Dp2538.pdf) · id `longin_solnik_2001` · cited in the brief

Correlation between markets rises in bear markets but not in bull markets.

### Bessembinder, H. (2018). Do stocks outperform Treasury bills? Journal of Financial Economics 129(3).

[paper](https://papers.ssrn.com/abstract=2900447) · [free copy](https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=2900447) · id `bessembinder_2018` · cited in the brief

Most US stocks since 1926 returned less than T-bills over their lives; all the net wealth stocks created came from about 4% of them.

### Daryanani, G. (2008). Opportunistic rebalancing: a new paradigm for wealth managers. Journal of Financial Planning 21(1).

[paper](https://www.financialplanningassociation.org/journal/Pages/Opportunistic%20Rebalancing%20A%20New%20Paradigm%20for%20Wealth%20Managers.aspx) · [free copy](https://www.financialplanningassociation.org/sites/default/files/2020-05/9%20Opportunistic%20Rebalancing%20A%20New%20Paradigm%20for%20Wealth%20Managers.pdf) · id `daryanani_2008` · cited in the brief

Checking often but rebalancing only when a holding drifts past a band (about 20% relative) roughly doubled the benefit of annual rebalancing, with fewer trades. Tested on asset classes, not single stocks.

### Cederburg, S., O'Doherty, M., Wang, F. & Yan, X. (2020). On the performance of volatility-managed portfolios. Journal of Financial Economics 138(1).

[paper](https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117) · [free copy](https://www.lehigh.edu/~xuy219/research/COWY.pdf) · id `cederburg_2020` · cited in the brief

Across 103 equity strategies, volatility-managed versions do not systematically beat the unmanaged ones; realistic out-of-sample versions usually earn lower Sharpe ratios. The in-sample gains come from unstable regression estimates. Volatility management did help momentum.

### Wang, F. & Yan, X. (2021). Downside risk and the performance of volatility-managed portfolios. Journal of Banking & Finance 131.

[paper](https://www.lehigh.edu/~xuy219/research/Downside.pdf) · [free copy](https://www.lehigh.edu/~xuy219/research/Downside.pdf) · id `wang_yan_2021` · cited in the brief

Scaling by downside volatility works significantly better than scaling by total volatility, across nine equity factors and 94 anomaly portfolios.

### Harvey, C., Hoyle, E., Korgaonkar, R., Rattray, S., Sargaison, M. & Van Hemert, O. (2018). The impact of volatility targeting. Journal of Portfolio Management 45(1). (Man AHL authors.)

[paper](https://www.pm-research.com/content/iijpormgmt/45/1/14) · [free copy](https://people.duke.edu/~charvey/Research/Published_Papers/P135_The_impact_of.pdf) · id `harvey_2018` · cited in the brief

Over 60+ assets back to 1926, volatility scaling raised Sharpe ratios for equities, credit and a risk-parity portfolio, had little effect for bonds, currencies and commodities, and reduced extreme left-tail returns in all asset classes.

### Huang, D., Li, J., Wang, L. & Zhou, G. (2020). Time series momentum: is it there? Journal of Financial Economics 135(3).

[paper](https://ink.library.smu.edu.sg/lkcsb_research/6550) · id `huang_2020` · cited in the brief

Asset-by-asset regressions show little evidence of time-series momentum, in or out of sample; the pooled evidence is not statistically reliable under bootstrap tests.

### Lemperiere, Y., Deremble, C., Seager, P., Potters, M. & Bouchaud, J.-P. (2014). Two centuries of trend following. Journal of Investment Strategies 3(3). (Capital Fund Management authors.)

[paper](https://arxiv.org/abs/1404.3274) · [free copy](https://arxiv.org/pdf/1404.3274) · id `lemperiere_2014` · cited in the brief

Trend excess returns have a t-statistic of about 5 since 1960 and about 10 since 1800, stable across time and asset classes; long trends show no degradation, but shorter trends have significantly withered.

### Han, Y., Zhou, G. & Zhu, Y. (2016). Taming momentum crashes: a simple stop-loss strategy. SSRN working paper 2407199.

[paper](https://papers.ssrn.com/abstract=2407199) · [free copy](https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=2407199) · id `han_zhou_zhu_2016` · cited in the brief

Applying a stop-loss to each stock inside a momentum portfolio greatly reduced its crash risk and gave a much higher average return and Sharpe ratio than plain momentum, before trading costs.

### AQR Portfolio Solutions Group (2025). Hold the dip. AQR Alternative Thinking 2025, issue 4.

[paper](https://www.aqr.com/-/media/AQR/Documents/Alternative-Thinking/AQR-Alternative-Thinking---Hold-the-Dip.pdf) · [free copy](https://www.aqr.com/-/media/AQR/Documents/Alternative-Thinking/AQR-Alternative-Thinking---Hold-the-Dip.pdf) · id `aqr_hold_the_dip_2025` · cited in the brief

In the four S&P 500 drawdowns over 20% from 2000 to Sep 2025, the SG Trend Index (managed futures, net of fees) averaged +28.6% while the average buy-the-dip strategy lost 18.4%; trend did poorly in the short Feb-Mar 2020 crash and the March-April 2025 sell-off. AQR sells trend strategies.

### AQR (2025). Diversifying alternatives and the rearview mirror. AQR whitepaper, November 2025.

[paper](https://www.aqr.com/-/media/AQR/Documents/Whitepapers/Diversifying-Alternatives-and-the-Rearview-Mirror.pdf) · [free copy](https://www.aqr.com/-/media/AQR/Documents/Whitepapers/Diversifying-Alternatives-and-the-Rearview-Mirror.pdf) · id `aqr_rearview_2025` · cited in the brief

Trend following has tended to help less in short-lived volatility episodes such as April 2025, and more in prolonged ones such as 2008 and the 2022 inflation shock.

### Wood, K., Roberts, S. & Zohren, S. (2022). Slow momentum with fast reversion: a trading strategy using deep learning and changepoint detection. Journal of Financial Data Science 4(1). (Oxford-Man Institute.)

[paper](https://arxiv.org/abs/2105.13727) · [free copy](https://arxiv.org/pdf/2105.13727) · id `wood_2021` · cited in the brief

Time-series momentum is prone to bad bets right after a trend turns (as in the 2020 crash); adding changepoint detection to a deep-learning momentum model raised its Sharpe ratio by a third over 1995-2020 on futures. Machine learning research; not used by our rules.

### Wood, K., Kessler, S., Roberts, S. & Zohren, S. (2023). Few-shot learning patterns in financial time-series for trend-following strategies (X-Trend). arXiv 2310.10500. (Oxford-Man Institute.)

[paper](https://arxiv.org/abs/2310.10500) · [free copy](https://arxiv.org/pdf/2310.10500) · id `wood_2023`

A few-shot deep-learning trend model raised the Sharpe ratio 18.9% over a neural forecaster and about 10-fold over plain time-series momentum on futures in 2018-2023. Machine learning research; not used by our rules.

### Our own research: Momentum and trend-following, review of the sell rule (2026-12-12), backtest 2000-2026 on today's 29 holdings, research/trend_alt.py and research/trend_backtest.py.

[paper](https://claude.ai/artifact/8iNbsEUoxcartteg9C9StG) · id `our_momentum_review_2026` · cited in the brief

The live 50-day rule and the half-step market regime were chosen from this backtest; numbers in the brief.
