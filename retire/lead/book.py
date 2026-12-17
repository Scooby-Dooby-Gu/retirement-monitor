"""The lead trader's equity book and the share deltas that would match it. Pure arithmetic, no advice."""
from __future__ import annotations

import math
from pathlib import Path

import yaml

from ..config import Settings
from ..portfolio import combined_holdings
from . import LEAD_DIR

BOOK_PATH = LEAD_DIR / "book.yaml"


def load(path: Path | None = None) -> dict:
    """{"as_of", "weights": {ticker: % of NAV}, "baskets", "restricted", "not_mirrored"}. Baskets are split
    equally over their names and added to any single-name weight."""
    raw = yaml.safe_load((path or BOOK_PATH).read_text()) or {}
    weights: dict[str, float] = {}
    for b in (raw.get("baskets") or {}).values():
        for t in b["names"]:
            weights[t] = weights.get(t, 0.0) + float(b["weight"]) / len(b["names"])
    for t, w in (raw.get("names") or {}).items():
        weights[t] = weights.get(t, 0.0) + float(w)
    return {"as_of": str(raw.get("as_of", "")), "weights": weights, "baskets": raw.get("baskets") or {},
            "restricted": {t.upper() for t in raw.get("restricted") or []},
            "not_mirrored": {t.upper() for t in raw.get("not_mirrored") or []}}


def basket(name: str, path: Path | None = None) -> list[str]:
    try:
        return list(load(path)["baskets"].get(name, {}).get("names", []))
    except FileNotFoundError:
        return []


def account_navs(settings: Settings, prices: dict[str, float]) -> dict[str, float]:
    """Each account's value: cash plus positions at `prices`."""
    return {acct: cash + sum(p.qty * prices.get(p.ticker, 0) for p in settings.positions if p.account == acct)
            for acct, cash in settings.cash.items()}


def why_not(ticker: str, weight: float | None, price: float | None, restricted: set[str],
            instrument: str = "stock") -> str | None:
    """Why a weight can't be turned into shares, or None if it can."""
    if instrument not in ("stock", "etf"):
        return f"{instrument}: not mirrored"
    if ticker in restricted:
        return "can't be bought in your accounts"
    if weight is not None and weight < 0:
        return "short: not possible in these accounts"
    if weight is None:
        return "no weight given"
    if not price:
        return "no price"
    return None


def target_shares(weight_pct: float, nav: float, price: float) -> int:
    """Whole shares worth weight_pct of nav, rounded down."""
    return math.floor(weight_pct / 100 * nav / price)


def delta_rows(settings: Settings, weights: dict[str, float | None], prices: dict[str, float],
               restricted: set[str], instruments: dict[str, str] | None = None, extra: dict | None = None) -> list[dict]:
    """One row per (ticker, account): shares now, shares at the trader's weight, the difference."""
    held = combined_holdings(settings)
    navs = account_navs(settings, prices)
    rows = []
    for t, w in weights.items():
        t = t.upper()
        px = prices.get(t)
        why = why_not(t, w, px, restricted, (instruments or {}).get(t, "stock"))
        for acct, nav in navs.items():
            cur = held.get(t, {}).get("by_account", {}).get(acct, 0)
            r = {"ticker": t, "account": acct, "to": w, "price": px, "shares_now": cur,
                 "weight_now": cur * px / nav * 100 if px and nav else None,
                 "target": None, "delta": None, "why": why, **((extra or {}).get(t, {}))}
            if why is None:
                r["target"] = target_shares(w, nav, px)
                r["delta"] = int(round(r["target"] - cur))
            rows.append(r)
    return rows


def book_deltas(settings: Settings, prices: dict[str, float], book: dict | None = None) -> list[dict]:
    """Delta for every name in the trader's book, plus your holdings that aren't in it (target 0)."""
    book = book or load()
    rows = delta_rows(settings, dict(book["weights"]), prices, book["restricted"])
    # Your holdings the trader doesn't have: listed, but no delta, since you chose to keep them.
    others = {t: None for t in settings.tickers if t not in book["weights"]}
    for r in delta_rows(settings, others, prices, set()):
        r["why"] = "not in their book"
        rows.append(r)
    return rows
