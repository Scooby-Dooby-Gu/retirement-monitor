"""python -m research.riskkit list | run [--db PATH | --csv PATH | --synthetic] [--strategy NAME ...] [--start YYYY-MM-DD]

With no source given, `run` reads the monitor's data/retire.db (read-only)."""
from __future__ import annotations

import argparse

import pandas as pd

from . import data, harness
from .registry import all_strategies


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m research.riskkit")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="every strategy and its paper")
    r = sub.add_parser("run", help="backtest strategies against buy-and-hold")
    src = r.add_mutually_exclusive_group()
    src.add_argument("--db", help="a retire.db-style database (default: the monitor's data/retire.db, read-only)")
    src.add_argument("--csv", help="wide CSV of closes")
    src.add_argument("--synthetic", action="store_true", help="random test prices")
    r.add_argument("--symbols", nargs="*")
    r.add_argument("--strategy", nargs="*", help="default: all")
    r.add_argument("--start"); r.add_argument("--end")
    r.add_argument("--rebalance", default="monthly", choices=["daily", "weekly", "monthly"])
    r.add_argument("--cost-bps", type=float, default=5.0)
    r.add_argument("--rf", type=float, default=0.0, help="annual cash rate, e.g. 0.04")
    a = p.parse_args(argv)

    reg = all_strategies()
    if a.cmd == "list":
        for name, cls in reg.items():
            pr = cls.paper
            print(f"{name:20s} {pr.authors} ({pr.year}), {pr.title}\n{'':20s} {pr.url}")
        return

    if a.synthetic:
        prices = data.synthetic()
    elif a.csv:
        prices = data.load_csv(a.csv)
    else:
        from retire.config import DB_PATH
        prices = data.load_retire_db(a.db or DB_PATH, a.symbols)
    names = a.strategy or list(reg)
    table = harness.compare([reg[n]() for n in names], prices, start=a.start, end=a.end,
                            rebalance=a.rebalance, cost_bps=a.cost_bps, rf_annual=a.rf)
    with pd.option_context("display.width", 200):
        print(table)


if __name__ == "__main__":
    main()
