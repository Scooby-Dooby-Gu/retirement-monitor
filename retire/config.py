from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "out"
DB_PATH = DATA_DIR / "retire.db"


@dataclass(frozen=True)
class Position:
    account: str
    owner: str
    ticker: str
    qty: float
    cost_basis: float


@dataclass(frozen=True)
class Settings:
    raw: dict
    positions: list[Position]
    cash: dict[str, float]

    @property
    def llm(self) -> dict:
        return self.raw["llm"]

    @property
    def securities(self) -> dict[str, dict]:
        return self.raw["securities"]

    @property
    def detector(self) -> dict:
        return self.raw["detector"]

    @property
    def triage(self) -> dict:
        return self.raw["triage"]

    @property
    def schedule(self) -> dict:
        return self.raw["schedule"]

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.schedule["timezone"])

    @property
    def tickers(self) -> list[str]:
        return sorted({p.ticker for p in self.positions})

    @property
    def owners(self) -> dict[str, str]:
        """{account id: owner name}."""
        return {p.account: p.owner for p in self.positions}

    @property
    def market_benchmarks(self) -> list[str]:
        return self.raw["market_benchmarks"]

    def benchmark(self, ticker: str) -> str:
        return self.securities.get(ticker, {}).get("benchmark", "SPY")

    def name(self, ticker: str) -> str:
        return self.securities.get(ticker, {}).get("name", ticker)

    @property
    def all_symbols(self) -> list[str]:
        syms = set(self.tickers) | set(self.market_benchmarks)
        syms |= {self.benchmark(t) for t in self.tickers}
        return sorted(syms)


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def load_settings(root: Path = ROOT) -> Settings:
    load_dotenv(root / ".env")
    raw = yaml.safe_load((root / "config.yaml").read_text())
    pf = yaml.safe_load((root / "portfolio.yaml").read_text())

    positions: list[Position] = []
    cash: dict[str, float] = {}
    for acct_id, acct in pf["accounts"].items():
        cash[acct_id] = float(acct.get("cash") or 0)
        for ticker, p in (acct.get("positions") or {}).items():
            positions.append(
                Position(acct_id, acct.get("owner", acct_id), ticker.upper(), float(p["qty"]), float(p["cost_basis"]))
            )

    missing = {p.ticker for p in positions} - set(raw["securities"])
    if missing:
        raise ValueError(f"Add these tickers to config.yaml securities: {sorted(missing)}")

    DATA_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    return Settings(raw=raw, positions=positions, cash=cash)
