# riskkit: risk-management tools from the research

Research only: nothing here changes alerts, emails or config. A library of portfolio risk tools. Each tool is one small, tested Python module tied to the paper it comes
from, and every tool runs through the same backtest harness so results compare fairly. It reads prices from
the retirement monitor's own database (`retire.db`, opened read-only), so tests use the same data as the
live alerts. Nothing here trades or sends email; tools graduate into the monitor only after a backtest and an
explicit decision.

## Layout

```
research/riskkit/
  base.py              Strategy interface + PaperRef (where each tool comes from)
  registry.py          @register; the CLI and contract tests find every strategy automatically
  harness.py           the one backtest loop (equal base weights, rebalance, costs, cash rate)
  metrics.py           CAGR, vol, Sharpe, worst drawdown, Calmar, CVaR, turnover, block bootstrap,
                       deflated Sharpe (Bailey & Lopez de Prado 2014: is the best of N variants luck?)
  data.py              load_retire_db (ohlc + prices tables), load_csv, synthetic test prices
  cli.py               python -m research.riskkit list | run
  strategies/
    vol_target.py        Moreira & Muir (2017), Volatility-Managed Portfolios
    drawdown_control.py  Grossman & Zhou (1993), Controlling Drawdowns
    trend_ensemble.py    Hurst, Ooi & Pedersen (2017), 1/3/12-month trend blend, per stock
    turbulence.py        Kritzman & Li (2010), Mahalanobis turbulence as a stress flag
    absorption.py        Kritzman, Li, Page & Rigobon (2011), absorption ratio spikes
  papers/
    index.yaml           every paper used: link, topic, ranking (recency, evidence, citations), replications
    *.pdf                local copies only, git-ignored (copyright)
tests/ (the repo's own tests folder)
  test_riskkit_contract.py     every strategy: paper listed, no lookahead, exposure in [0, 1], runs end to end
  test_riskkit_harness.py      the harness and the retire.db loader
  test_riskkit_strategies.py   each strategy's own math and behaviour
```

## The strategy contract

A strategy answers one question: given prices up to today's close (and its own NAV so far), how much of the
base weights should we hold? It returns an exposure from 0 (all cash) to 1 (fully invested), either one
number for the whole book (`scope = "portfolio"`) or one per holding (`scope = "asset"`). The cap is 1.0
because the accounts are long-only IRAs with no margin. The harness does everything else: trades, costs,
cash, and the numbers.

```python
@register
@dataclass
class MyTool(Strategy):
    name = "my_tool"
    paper = PaperRef(key="author_2024", title=..., authors=..., year=2024, url=..., finding=...)
    lookback: int = 63          # the paper's default; variants are MyTool(lookback=...)

    def warmup(self): return self.lookback
    def exposure(self, prices, nav): ...
```

Then add the module to `strategies/__init__.py`, the paper to `papers/index.yaml`, and a test of the
strategy's own logic to `tests/test_riskkit_strategies.py`. The contract tests cover the rest.

## Running

```
.venv/bin/python -m pytest -q tests/test_riskkit_*.py
.venv/bin/python -m research.riskkit list
.venv/bin/python -m research.riskkit run --start 2015-01-01 --rf 0.03      # data/retire.db, read-only
.venv/bin/python -m research.riskkit run --db data/trend_2000.db --start 2000-01-01
.venv/bin/python -m research.riskkit run --synthetic                       # no data needed
```

`data/trend_2000.db` has history back to 1998 and is the best file for long tests.

## How papers become tools

1. The research threads collect papers into the project's `risk-papers/` folder, ranked by recency,
   evidence strength and citations.
2. A paper with a clear, testable rule gets an entry in `papers/index.yaml` and a strategy module.
3. The strategy is backtested against buy-and-hold on the monitor's prices, with the block bootstrap to
   check whether any edge is more than luck.
4. Only then is it proposed for the live monitor.

## Backtest rules (the same for every tool)

- Equal base weights across symbols that have a price, reset each rebalance; a symbol joins on its first price.
- Exposure is decided at the rebalance close and trades at that close, paying `cost_bps` per side.
- Uninvested money earns `rf_annual`. Weights drift between rebalances.
- Known limit: today's holdings are tested back in time, so results carry survivorship bias.
