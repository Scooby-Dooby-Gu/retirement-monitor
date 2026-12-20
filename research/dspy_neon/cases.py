"""The alerts the optimiser may learn from: post-cutoff only, split dev/test by date, each with what happened next.

Why post-cutoff only: Neon remembers prices from before its training cutoff (research/memory_probe.py found
pre-cutoff recall within 1%), so a prompt tuned on those alerts would be rewarded for the model's memory. Cases
start at the end of the grey month after config backtest.knowledge_cutoffs.neon (backtest.clean_from).

Why split by date: the test cases are all later than the dev cases, so an optimised prompt is checked on alerts it
could not have been shaped by, the way it would meet them live. Dev is what the optimiser sees; test is scored
once, at the end (see __main__.py, which records each use of it).

Each case carries the outcome the backtest uses (execution price, the next HORIZON closes, the position and
portfolio weights), so any sell fraction can be scored without another model call: `row_for` gives the same row
shape as backtest.evaluate, so backtest.risk_scorecard scores a list of them directly.

Limitation shared with the backtest: positions and weights are today's holdings (portfolio.yaml) at past prices.
"""
from __future__ import annotations

import contextlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from retire import analytics, backtest, db
from retire.config import DATA_DIR, Settings
from retire.config import DB_PATH as LIVE_DB
from retire.portfolio import combined_holdings

HORIZON = 20                      # trading days, the agent's own horizon
DEV_SHARE = 0.6                   # earliest 60% of clean cases are dev, the rest test
SOURCE_DB = DATA_DIR / "evalset.db"
WORK_DB = DATA_DIR / "dspy" / "work.db"   # copy the agent's tools read from; never the live database


@dataclass
class Case:
    alert_id: int
    date: str
    ticker: str
    move_pct: float
    split: str                    # dev | test
    exec_price: float
    path: list[float]             # the next HORIZON closes after the alert day
    position_usd: float
    book: dict = field(repr=False)
    alert: dict = field(repr=False)

    @property
    def loss_below_alert_pct(self) -> float:
        """Worst close below the alert's execution price while held, in % (0 if it never fell below)."""
        return 100 * max(0.0, 1 - min(self.path) / self.exec_price)


@contextlib.contextmanager
def use_db(path: Path):
    """Point the app's database at `path` for the duration (as evalset.build does)."""
    if Path(path).resolve() == Path(LIVE_DB).resolve():
        raise ValueError("refusing to run against the live database; use a test database such as data/evalset.db")
    prev, db.DB_PATH = db.DB_PATH, Path(path)
    try:
        yield
    finally:
        db.DB_PATH = prev


def work_db(source: Path = SOURCE_DB, work: Path = WORK_DB, fresh: bool = False) -> Path:
    """A private copy of the test database for agent runs (its tools may cache regime months there)."""
    work.parent.mkdir(parents=True, exist_ok=True)
    if fresh or not work.exists():
        shutil.copyfile(source, work)
    return work


def clean_start(settings: Settings, model: str = "neon") -> str:
    cutoffs = ((settings.raw or {}).get("backtest") or {}).get("knowledge_cutoffs") or {}
    cut = backtest.cutoff_for(model, cutoffs)
    if not cut:
        raise ValueError(f"no knowledge cutoff for {model} in config backtest.knowledge_cutoffs")
    return backtest.clean_from(cut)[1]


def load(settings: Settings, source: Path = SOURCE_DB, model: str = "neon", sent_only: bool = True) -> list[Case]:
    """Clean, complete cases from `source` (alerts whose HORIZON days have passed), oldest first, split by date."""
    start = clean_start(settings, model)
    with use_db(source):
        with db.connect() as conn:
            alerts = [dict(a) for a in db.all_alerts(conn)]
        bars = analytics.load_ohlc()
    holdings = combined_holdings(settings)
    out = []
    for a in alerts:
        if a["date"] < start or (sent_only and not a.get("sent")):
            continue
        b = bars.get(a["ticker"])
        if b is None:
            continue
        ex = backtest._execution(b, a["date"], a["created_at"], settings.tz)
        after = b.loc[b.index > pd.Timestamp(a["date"])]
        if ex is None or len(after) < HORIZON:
            continue
        ex_date, ex_price, _ = ex
        out.append(Case(alert_id=a["id"], date=a["date"], ticker=a["ticker"], move_pct=a["raw_pct"], split="",
                        exec_price=ex_price, path=[float(x) for x in after["close"].iloc[:HORIZON]],
                        position_usd=holdings.get(a["ticker"], {}).get("qty", 0) * ex_price,
                        book=backtest._book(settings, bars, holdings, a["ticker"], ex_date, ex_price), alert=a))
    return assign_splits(out)


def assign_splits(cases: list[Case], dev_share: float = DEV_SHARE) -> list[Case]:
    """Earliest `dev_share` of cases (by date, then id) are dev; the rest test. Same-day alerts stay together."""
    cases = sorted(cases, key=lambda c: (c.date, c.alert_id))
    if not cases:
        return cases
    cut_date = cases[min(int(len(cases) * dev_share), len(cases) - 1)].date
    for c in cases:
        c.split = "dev" if c.date < cut_date else "test"
    return cases


def row_for(case: Case, settings: Settings, model: str, decision: str, sell_fraction: float,
            p_lower: float | None = None) -> dict:
    """The backtest row (backtest.evaluate's shape, horizon HORIZON) for one call on one case."""
    f = max(0.0, min(1.0, float(sell_fraction)))
    r = case.path[-1] / case.exec_price - 1
    row = {"alert_id": case.alert_id, "date": case.date, "ticker": case.ticker, "move_pct": case.move_pct,
           "model": model, "decision": decision, "p_sell": p_lower, "horizon": HORIZON, "complete": True,
           "fwd_return_pct": round(100 * r, 2), "sell_fraction": f, "repeat_sell": False,
           "loss_below_alert_pct": round(case.loss_below_alert_pct, 2)}
    row |= backtest._risk(pd.Series(case.path), case.exec_price, f, case.position_usd, case.book, settings,
                          case.ticker)
    if row.get("cap_breached"):   # could selling this holding fix the broken limit at all?
        full = backtest._risk(pd.Series(case.path), case.exec_price, 1.0, case.position_usd, case.book, settings,
                              case.ticker)
        row["cap_fixable"] = bool(full.get("cap_fixed"))
    return row


def summary(cases: list[Case], big_drop_pct: float = backtest.BIG_DROP_PCT) -> dict:
    """Counts per split; big_drops = cases that fell big_drop_pct or more below the alert price while held."""
    out = {}
    for s in ("dev", "test"):
        cs = [c for c in cases if c.split == s]
        out[s] = {"n": len(cs), "from": cs[0].date if cs else None, "to": cs[-1].date if cs else None,
                  "drops": sum(c.move_pct < 0 for c in cs),
                  "big_drops": sum(c.loss_below_alert_pct >= big_drop_pct for c in cs)}
    return out
