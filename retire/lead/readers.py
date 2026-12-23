"""The models that read the lead trader's posts. Each returns None when it can't answer (no key, over budget, or a
failed call), and the watcher then sends the email anyway (fail open).

  extract        Claude Opus reads posts and pictures: the moves, and trade / view_change / chatter
  extract_gemma  the local Gemma reads trade posts for ticker, action and weight (text only)
  classify_jev   Jev (OpenRouter's Decisions API) sorts a batch into trade / view_change / chatter
"""
from __future__ import annotations

import base64
import json
import logging
from datetime import datetime, timezone

from .. import providers
from ..config import Settings
from . import book, cfg, context
from .parse import _Read, apply_stated_weights


def reply_line(settings: Settings, m: dict) -> str:
    """The message a post replies to, as a line to put above the post ("" if it isn't a reply). Other members of the
    server are not named to the models."""
    r = m.get("reply_to")
    if not r:
        return ""
    c = cfg(settings)
    own = (r.get("author") or "").lower() in {a.lower() for a in c["authors"]}
    who = f"{c['display_name']}'s own earlier message" if own else "another member's message"
    return f'[in reply to {who}: "{" ".join((r.get("text") or "(not shown)").split())[:600]}"]\n'

log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------ Opus
EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": ["trade", "view_change", "chatter"],
                     "description": "trade = he changed a position; view_change = a stance that differs from his "
                                    "recent posts and notes; chatter = anything else."},
        "category_reason": {"type": "string", "description": "One plain sentence. For view_change, say what he "
                            "thought before (with its date) and what he thinks now."},
        "view_changes": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "subject": {"type": "string", "description": "Index, sector, stock or macro driver, e.g. S&P 500, consumer staples, software"},
                "before": {"type": "string", "description": "His earlier stance with its date, or 'no stated view'"},
                "now": {"type": "string"},
            },
            "required": ["subject", "before", "now"], "additionalProperties": False}},
        "is_portfolio_change": {"type": "boolean"},
        "summary": {"type": "string", "description": "One or two plain sentences: what the trader did or said."},
        "full_list": {"type": "boolean", "description": "True if a whole portfolio list with weights was posted."},
        "moves": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "action": {"type": "string", "enum": ["buy", "add", "trim", "sell", "short", "cover", "hold", "other"]},
                "instrument": {"type": "string", "enum": ["stock", "etf", "option", "future", "fx", "other"]},
                "weight_from_pct": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                "weight_to_pct": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                "note": {"type": "string"},
            },
            "required": ["ticker", "action", "instrument", "weight_from_pct", "weight_to_pct", "note"],
            "additionalProperties": False}},
    },
    "required": ["category", "category_reason", "view_changes", "is_portfolio_change", "summary", "full_list", "moves"],
    "additionalProperties": False,
}

def extract_system(settings: Settings) -> str:
    name = cfg(settings)["display_name"]
    phase3 = ", ".join(book.basket("phase3")) or "(see background)"
    return f"""You read posts by "{name}", a portfolio manager, in his trading Discord, and record exactly what \
he says about his own portfolio. You do not give advice or opinions.

For each position he changes, return one move: the ticker as listed on a US exchange, the action, the \
instrument, and the weight as a % of his portfolio before and after when he states or clearly implies it \
(e.g. "adding 2% AAA, now 7%" = from 5 to 7; "out of BBB" = to 0; "half off" of a 4% position = to 2). \
Leave a weight null when it isn't given. Negative weights are shorts.
His "Phase 3" basket is {phase3}, equal weight. If he changes the basket as a whole, return one move \
per name with the basket weight split equally.
If he posts a whole portfolio list (often as an image), set full_list and return every line as a move with \
action "hold" unless it is new or changed. Futures (e.g. an SOFR future), FX and options use those instruments.
Commentary without a change: is_portfolio_change false and no moves.

Then sort the new posts, taken together, into one category. The reader only gets an email for trade and \
view_change, so be strict: they are busy and want what they could act on.
- trade: he bought, sold, added, trimmed, shorted, covered, rolled or hedged anything (stocks, ETFs, options, \
futures, FX), changed a stop or target on a position ("stop moved to entry", "target hit, still holding"), posted a \
portfolio list, or says he is about to act at a stated level ("adding at 4,500"). Any move above means trade.
- view_change: no trade, but he states a view on an index, sector, stock, factor, rates, FX or the market's \
direction that is NEW or DIFFERENT from his posts and call notes in the background: he turns bullish or \
bearish, drops or reverses a thesis, sets or moves a price target or level, names a new trade idea or a \
name he is now looking at ("CCC looks buyable", "getting closer to shorting DDD"), or says the reason for a \
position has changed. Compare with the background, and name the earlier view in view_changes.
- chatter: greetings, sign-offs, jokes, links to his articles, replies to members, comments on price action \
or news that don't change his stance, how a position is doing ("the DDD short is working"), and restating a view \
he already holds (e.g. another mention of an index target he has held all along).
If you can't tell between view_change and chatter, choose view_change."""


def build_content(settings: Settings, msgs: list[dict], now: datetime | None = None, notes: bool = True) -> list[dict]:
    """The user turn: his last months of posts (one block per month, cached), then his latest actions and call
    notes, then the new posts. `now`/`notes` let a replay see only what was known at the time."""
    now = now or datetime.now(timezone.utc)
    first = min((m["time"] for m in msgs if m.get("time")), default=None)
    before = datetime.fromisoformat(first.replace("Z", "+00:00")) if first else now
    content = []
    name = cfg(settings)["display_name"]
    hist = context.history_blocks(before, int(cfg(settings).get("history_days", 180)))
    if hist:
        content.append({"type": "text", "text": f"Background: everything {name} posted in the months before the new "
                        "posts, oldest first. Use it to judge whether a view is new; record moves only from the new posts."})
        content += [{"type": "text", "text": h} for h in hist]
        # cache everything up to the last complete month; the current month keeps growing
        content[max(1, len(content) - 2)]["cache_control"] = {"type": "ephemeral"}
    ctx = context.context_text(settings, now=now, notes=notes)
    if ctx:
        content.append({"type": "text", "text": f"Background on {name}'s process and recent views, for interpreting "
                        "his jargon only (record only what the posts below say):\n\n" + ctx})
    content.append({"type": "text", "text": "NEW POSTS to read and sort:"})
    for m in msgs:
        when = (m["time"] or "")[:16].replace("T", " ")
        content.append({"type": "text", "text": f"[#{m['channel']}] {m['author']} at {when} UTC:\n{reply_line(settings, m)}{m['text'] or '(no text)'}"})
        for mime, data in m.get("img_data", [])[:4]:
            content.append({"type": "image", "source": {"type": "base64", "media_type": mime,
                                                        "data": base64.b64encode(data).decode()}})
    return content


def extract(settings: Settings, msgs: list[dict], *, now: datetime | None = None, notes: bool = True,
            budget: bool = True, purpose: str = "leadwatch") -> dict | None:
    """Ask Opus what moves the new messages contain and whether they're worth an email. None if not
    configured, over budget, or failed."""
    from .. import escalate

    if not cfg(settings)["extract_with_opus"] or not providers.has_key("anthropic"):
        return None
    block = escalate.budget_block(settings) if budget else None
    if block and "monthly" in block:
        log.info("leadwatch: skipping Opus read (%s)", block)
        return None
    content = build_content(settings, msgs, now=now, notes=notes)
    try:
        # This call is always Claude; agent.model may be a Gemini/OpenRouter model.
        reply = providers.anthropic_message(model="claude-opus-5-5", system=extract_system(settings), content=content,
                                            purpose=purpose, effort="medium", schema=EXTRACT_SCHEMA, timeout=180,
                                            ref=",".join(m["id"] for m in msgs))
        text = reply.text
        return json.loads(text)
    except Exception:  # noqa: BLE001
        log.exception("leadwatch: Opus read failed")
        return None


def extract_gemma(settings: Settings, msgs: list[dict]) -> dict | None:
    """The local Gemma reads trade posts for ticker, action and weight (text only). Python computes the shares."""
    from .. import llm

    c = cfg(settings)
    try:
        b = book.load()
        known = set(b["weights"]) | set(settings.tickers)
        book_line = f"Stocks he held on {b['as_of']}, for spelling tickers only: {', '.join(sorted(b['weights']))}."
    except FileNotFoundError:
        known, book_line = set(settings.tickers), ""
    first = min((m["time"] for m in msgs if m.get("time")), default=None)
    before = datetime.fromisoformat(first.replace("Z", "+00:00")) if first else datetime.now(timezone.utc)
    recent = "\n".join(f"{p['time'][:16].replace('T', ' ')}: {' '.join(p['text'].split())[:300]}"
                       for p in context.recent_posts(before, days=14)[-20:] if p["text"])
    posts = "\n\n".join(f"[#{m['channel']}] {c['display_name']} at {(m['time'] or '')[:16].replace('T', ' ')} UTC:\n"
                         f"{reply_line(settings, m)}{m['text'] or '(no text)'}" + (" [image attached, not shown]" if m.get("imgs") else "")
                         for m in msgs)
    system = (extract_system(settings) + "\n\nAlso give a one or two sentence plain summary of what he did. "
              "Leave a weight null when the post doesn't give the number.\n"
              "Take the ticker only from the new post or the message it replies to. If neither names it, use his earlier "
              "posts only if one of them is clearly the trade he means. Otherwise the ticker is UNCLEAR: write UNCLEAR as "
              "the ticker and say in the summary that he didn't name it. Never pick a name because he holds it. For an "
              "option, write the ticker as he does, with the strike (e.g. 4100c).\n" + book_line)
    if recent:
        posts = ("EARLIER POSTS, already handled (context only, record no moves from them):\n" + recent
                 + "\n\nNEW POSTS to read:\n" + posts)
    cfg_llm = dict(settings.llm, max_tokens=max(2000, int(settings.llm.get("max_tokens", 1200))))
    try:
        r, _meta = llm.structured(cfg_llm, system, posts, _Read, purpose="leadwatch_gemma")
    except Exception:  # noqa: BLE001
        log.exception("leadwatch: Gemma read failed")
        return None
    d = r.model_dump()
    d["read_by"] = "gemma"
    d = apply_stated_weights(msgs, d, c["list_channels"], known=known, recent=recent)
    d["is_portfolio_change"] = bool(d["moves"]) or bool(d.get("unclear"))
    return d


# ------------------------------------------------------------------------------------------------- Jev
JEV_INSTRUCTIONS = ("Sort the NEW POSTS at the end of the state, taken together. The reader gets an email only for "
                    "trade and view_change, so be strict: they want only what they could act on. Compare with the trader's "
                    "earlier posts and latest actions in the background to judge whether a view is new.")
JEV_CRITERIA = {
    "trade": "He bought, sold, added, trimmed, shorted, covered, rolled or hedged anything (stocks, ETFs, options, "
             "futures, FX), changed a stop or target on a position, posted a portfolio list, or says he is about to "
             "act at a stated level.",
    "view_change": "No trade, but he states a view on an index, sector, stock, factor, rates, FX or market direction "
                   "that is new or different from his earlier posts: turns bullish or bearish, drops or reverses a "
                   "thesis, sets or moves a target or level, names a new trade idea or a name he is now looking at, "
                   "or says the reason for a position has changed.",
    "chatter": "Greetings, sign-offs, jokes, links to his articles, replies to members, comments on price action or "
               "news that don't change his stance, how a position is doing, or restating a view he already holds.",
}


def jev_state(settings: Settings, msgs: list[dict], now: datetime | None = None, notes: bool = True,
              history_days: int | None = None) -> str:
    """Jev takes one plain-text state: background months, latest actions and notes, then the new posts."""
    now = now or datetime.now(timezone.utc)
    first = min((m["time"] for m in msgs if m.get("time")), default=None)
    before = datetime.fromisoformat(first.replace("Z", "+00:00")) if first else now
    c = cfg(settings)
    days = int(history_days or c.get("jev_history_days", 180))
    name = c["display_name"]
    chans = ", ".join(f"#{k}" for k in c["channels"]) or "its channels"
    parts = [f"{name} is a portfolio manager posting in his trading Discord ({chans})."]
    hist = context.history_blocks(before, days)
    if hist:
        parts.append(f"BACKGROUND: everything {name} posted in the {days} days before the new posts, oldest first.")
        parts += hist
    ctx = context.context_text(settings, now=now, notes=notes)
    if ctx:
        parts.append("BACKGROUND: his latest trades and stated views (newest actions override older views).\n\n" + ctx)
    parts.append("NEW POSTS to sort:")
    for m in msgs:
        when = (m["time"] or "")[:16].replace("T", " ")
        img = f" [{len(m.get('imgs') or [])} image(s) not shown]" if m.get("imgs") else ""
        parts.append(f"[#{m['channel']}] {name} at {when} UTC: {reply_line(settings, m)}{m['text'] or '(no text)'}{img}")
    return "\n\n".join(parts)


def classify_jev(settings: Settings, msgs: list[dict], *, now: datetime | None = None, notes: bool = True,
                 history_days: int | None = None, purpose: str = "leadwatch_jev") -> dict | None:
    """Jev's label for a batch: {category, probabilities, confidence}. None if no key or the call failed."""
    if not providers.has_key("openrouter_decisions"):
        return None
    c = cfg(settings)
    state = jev_state(settings, msgs, now=now, notes=notes, history_days=history_days)
    questions = {"category": {"type": "choice", "instructions": JEV_INSTRUCTIONS, "criteria": JEV_CRITERIA}}
    try:
        data, _cost = providers.openrouter_decision(c["jev_model"], state, questions, purpose=purpose, timeout=120,
                                                    ref=",".join(m["id"] for m in msgs))
        a = (data.get("answers", data) or {}).get("category") or {}
        if "choice" not in a:
            raise RuntimeError(f"no choice returned: {json.dumps(a)[:300]}")
        probs = {k: float(v) for k, v in (a.get("probabilities") or {a["choice"]: 1.0}).items()}
        return {"category": a["choice"], "probabilities": probs, "confidence": a.get("confidence"),
                "state_bytes": len(state.encode()), "cost": (data.get("usage") or {}).get("cost")}
    except Exception:  # noqa: BLE001
        log.exception("leadwatch: Jev classify failed")
        return None


def jev_verdict(j: dict | None, c: dict) -> str:
    """trade / view_change / chatter from Jev's odds; 'unread' if Jev didn't answer (email anyway)."""
    if not j:
        return "unread"
    p = j["probabilities"]
    if p.get("chatter", 0.0) >= float(c.get("chatter_threshold", 0.5)):
        return "chatter_emailed" if c.get("email_chatter") else "chatter"
    return max(("trade", "view_change"), key=lambda k: p.get(k, 0.0))
