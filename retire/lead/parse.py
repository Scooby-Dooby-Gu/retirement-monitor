"""The lead trader's posts, read by plain Python: does a batch look like a trade, and what weights does the text
state? No models (list_moves reads the last recorded book for the weights before), so it is cheap to run on
every batch and easy to test."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from . import book

# ------------------------------------------------------------------------------------------ trade rule
# Trade wording: a trade verb, a price after "@", "% weight", "bps", an option strike ("7250p"), a stop.
# Checked on 2026-12-17 against a hand-made trade log: it caught 73 of 74 logged trades from 18 Jun to 17 Dec (the one
# miss was a plan, not a trade). It is loose on purpose: a missed trade costs more than an extra email.
TRADE_RX = re.compile(r"""(?ix)
 \b(bought|sold|buying|selling|added|adding|add(?:ed)?\s+to|upped|trimm?(?:ed|ing)?|cut(?:ting)?|exit(?:ed|ing)?|closed|
    short(?:ed|ing)?|cover(?:ed|ing)?|went\s+long|gone|got\s+(?:long|short|filled)|filled|paid|took\s+profit|
    taking\s+profit|averag(?:ed|ing)\s+down|doubl(?:ed|ing)|risked|rolled|rolling|sell\s+to\s+open|stop\s+(?:at|to|on)|
    stopped\s+out|out\s+of\s+(?:my\s+|all\s+(?:of\s+)?)?(?-i:[A-Z]{2,5})\b|put(?:ting)?\s+on|opened|assigned)\b
 |@\s*\d|\d\s*%\s*weight|\d+\s*bps\b|\b\d{3,5}\s*[cp]\b
""")


def looks_like_trade(msgs: list[dict], list_channels=()) -> bool:
    """Python's trade rule: any post in a list channel, or trade wording in any post. No model involved."""
    return any(m.get("channel") in list_channels or TRADE_RX.search(m.get("text") or "") for m in msgs)


class _Move(BaseModel):
    ticker: str
    action: Literal["buy", "add", "trim", "sell", "short", "cover", "hold", "other"]
    instrument: Literal["stock", "etf", "option", "future", "fx", "other"]
    weight_from_pct: float | None
    weight_to_pct: float | None
    note: str


class _Read(BaseModel):
    summary: str
    full_list: bool
    moves: list[_Move]


# ------------------------------------------------------------------------------- weights from the text
# Gemma names the stock and the side; the weight comes only from what the trader wrote (tested 2026-12-17: Gemma's own
# weights were wrong on about half of the sized trades). No stated weight means no share count.
_PCT = re.compile(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*%(?!\s*(?:notional|ytd|wtd|mtd|from|off|up|down|gain|loss|return))", re.I)
_EXIT = re.compile(r"(?i)\b(sold|exit(?:ed)?|out\s+of|closed|cut\s+(?:it|all|the\s+lot)|covered\s+all|stopped\s+out|sold\s+in\s+full)\b")
_PARTIAL = re.compile(r"(?i)\b(half|partial|some|a\s+bit|third|quarter|doubl\w*|to\s+cover\s+costs)\b")
_LIST_LINE = re.compile(r"^\s*([A-Z][A-Z0-9./]{0,9})\s+(-?\d+(?:\.\d+)?)\s*%\s*$")


def _sentences(text: str) -> list[str]:
    return [p for p in re.split(r"(?<=[.!?])\s+|\n+", text or "") if p.strip()]


def stated_weight(text: str, ticker: str, action: str) -> float | None:
    """The % of portfolio the trader states for `ticker` in `text`, or None. Short and sell sides come out negative
    or zero. Only a single unambiguous % in a sentence naming the ticker counts."""
    t = re.escape(ticker.upper())
    hits = [s for s in _sentences(text) if re.search(rf"(?<![A-Za-z]){t}(?![A-Za-z])", s, re.I)]
    # a sentence naming several names ("AAA 2% @120, BBB 2%..."): use the clause with the ticker
    hits = [c for s in hits for c in ([s] if len({*_PCT.findall(s)}) <= 1 else
            [c for c in re.split(r"[,;]|\band\b", s) if re.search(rf"(?<![A-Za-z]){t}(?![A-Za-z])", c, re.I)])]
    for s in hits:
        pcts = {float(x) for x in _PCT.findall(s)}
        if len(pcts) == 1 and not re.search(r"(?i)\bdoubl", s):
            w = pcts.pop()
            if action == "short" or re.search(r"(?i)\bshort", s):
                w = -abs(w)
            return w
        if not pcts and action in ("sell", "cover") and _EXIT.search(s) and not _PARTIAL.search(s):
            return 0.0
    return None


def list_moves(text: str) -> list[dict]:
    """A posted portfolio list ("AAA 9%" per line) read by code, compared with book.yaml: a move per change."""
    stated = {}
    for line in (text or "").splitlines():
        m = _LIST_LINE.match(line)
        if m:
            stated[m.group(1).upper()] = float(m.group(2))
    if len(stated) < 3:
        return []
    try:
        names = (__import__("yaml").safe_load(book.BOOK_PATH.read_text()) or {}).get("names") or {}
    except FileNotFoundError:
        names = {}
    before = {k.upper(): float(v) for k, v in names.items()}
    moves = []
    for t in sorted(set(stated) | set(before)):
        a, b = before.get(t), stated.get(t, 0.0)
        if a is not None and abs(a - b) < 1e-9:
            act = "hold"
        elif a is None:
            act = "short" if b < 0 else "buy"
        elif b == 0:
            act = "cover" if a < 0 else "sell"
        else:
            act = "add" if abs(b) > abs(a) else "trim"
        moves.append({"ticker": t, "action": act, "instrument": "stock", "weight_from_pct": a,
                      "weight_to_pct": b, "note": "from the posted list"})
    return moves


def names_ticker(text: str, ticker: str) -> bool:
    """Is `ticker` in `text` as a whole word? An option also counts by its strike: "SPX 4100C" is named by "4100c"."""
    words = [ticker, *re.findall(r"\b\d{3,5}[cp]\b", ticker, re.I)]
    return any(re.search(rf"(?<![A-Za-z0-9]){re.escape(w)}(?![A-Za-z0-9])", text or "", re.I) for w in words if w)


def apply_stated_weights(msgs: list[dict], ex: dict, list_channels=(), known=(), recent: str = "") -> dict:
    """Replace the model's weights with what the posts state, and keep only names the posts back up.

    A move stays if its ticker is in a post, or in the message that post replies to (then it never gets a weight:
    the quoted message's weight is the old one). Any other move is dropped and the read is marked `unclear`; if the
    ticker is at least in his `recent` posts, it is offered in `maybe`. The model's summary goes to the email's
    subject, so it is replaced too when it rests on a dropped move or names a `known` ticker the posts don't."""
    text = "\n".join(m.get("text") or "" for m in msgs)
    quoted = "\n".join((m.get("reply_to") or {}).get("text") or "" for m in msgs)
    lists = [mv for m in msgs if m.get("channel") in list_channels for mv in list_moves(m.get("text") or "")]
    if lists:
        return dict(ex, full_list=True, moves=lists, weights_from="the posted list (code)")
    out, maybe, unclear = [], [], False
    for mv in ex.get("moves") or []:
        tk = (mv.get("ticker") or "").upper()
        if not names_ticker(text, tk):
            if names_ticker(quoted, tk):
                out.append(dict(mv, weight_from_pct=None, weight_to_pct=None, from_reply=True,
                                note=(mv.get("note") or "") + " (named in the message he replied to, no share count)"))
                continue
            unclear = True     # the model named a ticker the posts don't mention
            if names_ticker(recent, tk) and tk not in maybe:
                maybe.append(tk)
            continue
        w = stated_weight(text, tk, mv.get("action", ""))
        act = mv.get("action")
        if w is not None and w < 0 and act in ("trim", "sell", "add", "buy", "other"):
            act = "short"                       # "Selling BBB short -5%" is a new short, not a trim
        elif w == 0 and act in ("trim", "other"):
            act = "cover" if act == "cover" else "sell"
        out.append(dict(mv, action=act, weight_from_pct=None, weight_to_pct=w,
                        note=(mv.get("note") or "") + ("" if w is not None else " (no weight stated, no share count)")))
    summary = ex.get("summary")
    stray = any(re.search(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])", summary or "")
                and not names_ticker(text + "\n" + quoted, t) for t in known)
    unclear = unclear or (stray and not out)
    if unclear or stray:
        summary = unclear_summary(msgs, out, maybe) if unclear else None
    return dict(ex, summary=summary, full_list=False, moves=out, weights_from="the post text (code)",
                unclear=unclear, maybe=maybe)


def unclear_summary(msgs: list[dict], moves: list[dict], maybe: list[str]) -> str:
    """The headline, written by code, when the posts don't say which name was traded."""
    lead = "Ticker unclear" if not moves else ", ".join(m["ticker"].upper() for m in moves) + ", plus a ticker that's unclear"
    if maybe:
        lead += f" (maybe {', '.join(maybe)})"
    posts = [m for m in msgs if TRADE_RX.search(m.get("text") or "")] or msgs
    said = " ".join((posts[-1].get("text") or "").split()) if posts else ""
    return f"{lead}: {said[:140]}" if said else lead
