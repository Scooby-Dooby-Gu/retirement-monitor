"""Who the portfolio is for, from the `owners` section of config.yaml. Every model prompt describes the owners
with these phrases, so a change of circumstances is a config edit, not a code edit.

Read once per process (cached), always from the repo's config.yaml. Every prompt is built by a function that
takes an optional profile, so a test or a what-if run can pass a different one. Names never appear: the prompts
say "a couple" (`owners.who` in config) and "Account A/B".
"""
from __future__ import annotations

import re
from functools import lru_cache

import yaml

from .config import ROOT

DEFAULTS = {"who": "a couple", "years_to_retirement": 30, "accounts": "IRA", "goal": "growth", "new_money_here": False}
TAX_FREE = {"ira", "roth ira", "401k", "403b"}          # selling inside these costs no tax
GOALS = ("growth", "balanced", "income")


@lru_cache(maxsize=1)
def profile() -> dict:
    try:
        raw = yaml.safe_load((ROOT / "config.yaml").read_text()) or {}
    except FileNotFoundError:
        raw = {}
    p = dict(DEFAULTS, **(raw.get("owners") or {}))
    if p["goal"] not in GOALS:
        raise ValueError(f"config.yaml owners.goal must be one of {GOALS}, not {p['goal']!r}")
    p["years_to_retirement"] = int(p["years_to_retirement"])
    return p


def _p(p: dict | None) -> dict:
    return p if p is not None else profile()


def retired(p: dict | None = None) -> bool:
    return _p(p)["years_to_retirement"] <= 0


def tax_free(p: dict | None = None) -> bool:
    return str(_p(p)["accounts"]).strip().lower() in TAX_FREE


def who(p: dict | None = None) -> str:
    """Who the owners are, with an article: "a couple", "a family", "an investor"."""
    return str(_p(p)["who"])


def whose(p: dict | None = None) -> str:
    """ "a couple's" """
    return who(p) + "'s"


def the_owners(p: dict | None = None) -> str:
    """ "the couple" (who, with "the" for its article)."""
    return re.sub(r"^(a|an)\s+", "the ", who(p))


def portfolio(p: dict | None = None, *, n_accounts: str = "", whose: str | None = None) -> str:
    """e.g. "a couple's long-term growth portfolio of stocks, held in two IRAs"."""
    p = _p(p)
    whose = whose or (who(p) + "'s")
    kind = {"growth": "long-term growth", "balanced": "balanced", "income": "income"}[p["goal"]]
    acct = str(p["accounts"])
    where = f"{acct}s" if acct[:1].isupper() else f"{acct} accounts"     # IRAs, Roth IRAs; taxable accounts
    return f"{whose} {kind} portfolio of stocks, held in {(n_accounts + ' ') if n_accounts else ''}{where}"


def stage(p: dict | None = None) -> str:
    """e.g. "They are about 30 years from retirement." """
    p = _p(p)
    if retired(p):
        return "They are retired and draw on this money."
    return f"They are about {p['years_to_retirement']} years from retirement."


def facts(p: dict | None = None) -> str:
    """Stage, new money and tax, as sentences."""
    p = _p(p)
    out = [stage(p)]
    if not retired(p):
        out.append("They add new savings to these accounts." if p["new_money_here"]
                   else "They add new savings elsewhere, not here.")
    out.append("Selling inside these accounts costs no tax." if tax_free(p)
               else "Selling at a gain triggers capital-gains tax.")
    return " ".join(out)


def tradeoff(p: dict | None = None) -> str:
    """How a missed rebound weighs against a deeper loss, for the decision prompts (risk manager framing:
    a deep or lasting loss counts for more)."""
    p = _p(p)
    weigh = ("A deep or lasting loss costs more than a missed rebound: they can buy back later, but a large "
             "drawdown takes years to recover. Trimming a holding that later recovers is an acceptable cost of "
             "protection. Selling on noise is not.")
    if p["goal"] == "income" or retired(p):
        return "They rely on this money, so avoiding a large loss matters more than catching every rebound. " + weigh
    if p["goal"] == "growth":
        return (f"The goal is long-term growth over {p['years_to_retirement']} years, so ordinary dips need no "
                "action. " + weigh)
    return weigh


def cut_rule(p: dict | None = None) -> str:
    """The agent's rule for when to cut exposure."""
    p = _p(p)
    if p["goal"] == "growth" and not retired(p):
        return ("Cut exposure when the evidence points to lasting damage or risk that is too concentrated, not "
                "just to avoid volatility.")
    if p["goal"] == "income" or retired(p):
        return "Cut exposure early when a loss would be hard to recover from; volatility itself is a cost here."
    return "Cut exposure when the evidence points to lasting damage, concentration, or volatility well above normal."
