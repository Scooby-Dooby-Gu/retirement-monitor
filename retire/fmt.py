"""Number formatting shared by emails and LLM prompts, so the model quotes exactly what the email shows."""
from __future__ import annotations

import re


def money(x: float, cents: bool = False) -> str:
    s = f"${abs(x):,.2f}" if cents else f"${abs(x):,.0f}"
    return f"-{s}" if x < 0 else s


def signed_money(x: float) -> str:
    return ("+" if x >= 0 else "-") + money(abs(x))


def pct(x: float, digits: int = 1) -> str:
    return f"{x:+.{digits}f}%"


def kmoney(x: float) -> str:
    return f"${x / 1000:,.1f}K"


NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    return {m.replace(",", "") for m in NUMBER_RE.findall(text)}
