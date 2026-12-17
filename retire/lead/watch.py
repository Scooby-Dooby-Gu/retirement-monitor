"""Watch the lead trader's Discord channels and email their moves, with the share deltas for each account.

How it works (every tick while enabled, see data/lead/watch.yaml):
  1. A headless Chrome, using its own saved Discord sign-in (data/discord-profile), reads the latest
     messages in the channels named in LEAD_DISCORD_CHANNELS. Nothing is ever typed or posted in Discord.
  2. New messages are stored in the `lead_messages` table. The first run only records what is there.
  3. New messages from the trader (watch.yaml `authors`) go through Python's trade rule; trades are always
     emailed, and the rest are sorted by Jev (see `classifier`). With classifier "opus", they are sent, with
     their pictures, to Claude Opus, which pulls out the moves
     (ticker, action, weight before/after) and sorts the batch: "trade" (a buy, sell, weight change or
     hedge), "view_change" (a view on an index, sector or stock that differs from his last 6 months of
     posts and call notes) or "chatter". Code then turns each stated weight into share counts for
     each account at the latest price.
  4. Only trades and view changes are emailed. Chatter is kept in lead_messages (alerted=2) and appended
     to data/lead/suppressed.jsonl, so nothing is lost. If Opus is unavailable or over budget, the email
     still goes out with the raw messages (fail open). Set email_chatter: true in watch.yaml to email all.

Sign in once with `retire lead login`. Reading Discord is in discord.py, the trader's context in context.py,
and the share arithmetic in book.py.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel

from .. import db, llmlog, notify, usage
from ..config import Settings, env
from . import LEAD_DIR, book, context, discord, watch_yaml

log = logging.getLogger(__name__)

SUPPRESSED_LOG = LEAD_DIR / "suppressed.jsonl"   # every batch judged chatter, one JSON line each


def env_channels() -> dict[str, str]:
    """Channels to read {name: id}, from LEAD_DISCORD_CHANNELS in .env ("name=id,name=id"; kept out of git)."""
    pairs = (p.split("=", 1) for p in env("LEAD_DISCORD_CHANNELS").split(",") if "=" in p)
    return {k.strip(): v.strip() for k, v in pairs if v.strip()}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS lead_messages (
    id TEXT PRIMARY KEY,          -- Discord message id
    channel TEXT NOT NULL,
    posted_at TEXT,
    author TEXT,
    text TEXT,
    images TEXT,                  -- JSON list of URLs
    seen_at TEXT NOT NULL,
    alerted INTEGER NOT NULL DEFAULT 0,   -- 1 emailed, 2 judged chatter and not emailed
    extraction TEXT               -- Opus's JSON read of the message batch it was in
);
"""

def cfg(settings: Settings) -> dict:
    c = {"enabled": False, "display_name": "Lead trader", "authors": [], "channels": env_channels(),
         "list_channels": [],          # channels whose posts are portfolio lists: every post there counts as a trade "every_minutes": 15,
         "hours": ["06:00", "22:00"], "extract_with_opus": True, "headless": True,
         "email_chatter": False, "history_days": 180,
         "digest": True, "digest_at": "21:45",   # one evening email (ET) listing the day's held-back posts
         # Routing (classifier "jev", the default): Python's trade rule (looks_like_trade) catches trades and they
         # are always emailed; the local Gemma reads them for tickers and weights (extract_with "gemma"), and
         # Python turns weights into shares. Every other batch goes to TypeSafe Jev on OpenRouter's Decisions API,
         # which labels it trade / view_change / chatter; chatter is logged, not emailed.
         # classifier "opus" is the older single Opus call that reads and sorts everything.
         "classifier": "jev", "extract_with": "gemma", "jev_model": "typesafe/jev-1.14", "jev_history_days": 180,
         "chatter_threshold": 0.5}     # suppress only when Jev gives chatter at least this probability
    c.update(watch_yaml())                              # data/lead/watch.yaml (git-ignored)
    c.update(settings.raw.get("leadwatch") or {})        # a config.yaml section, if any, wins
    return c


# ------------------------------------------------------------------------------------------------- store
def _store(channel: str, msgs: list[dict]) -> list[dict]:
    """Save messages, fill in grouped authors, return the ones not seen before."""
    new = []
    with db.connect() as conn:
        conn.executescript(SCHEMA_SQL)
        prev_author = None
        if msgs:
            row = conn.execute("SELECT author FROM lead_messages WHERE channel=? AND CAST(id AS INTEGER) < ? "
                               "ORDER BY CAST(id AS INTEGER) DESC LIMIT 1", (channel, int(msgs[0]["id"]))).fetchone()
            prev_author = row["author"] if row else None
        for m in msgs:
            m["author"] = m["author"] or prev_author
            prev_author = m["author"]
            if conn.execute("SELECT 1 FROM lead_messages WHERE id=?", (m["id"],)).fetchone():
                continue
            conn.execute("INSERT INTO lead_messages(id, channel, posted_at, author, text, images, seen_at) "
                         "VALUES (?,?,?,?,?,?,?)", (m["id"], channel, m["time"], m["author"], m["text"],
                                                   json.dumps(m["imgs"]), db.now_iso()))
            new.append({**m, "channel": channel})
    return new


def read_channels(settings: Settings) -> dict[str, list[dict]]:
    c = cfg(settings)
    return discord.read_channels(c["channels"], headless=c["headless"])


def login(settings: Settings) -> bool:
    return discord.login(next(iter(cfg(settings)["channels"].values())))


def _is_seeded(channel: str) -> bool:
    with db.connect() as conn:
        conn.executescript(SCHEMA_SQL)
        return conn.execute("SELECT 1 FROM lead_messages WHERE channel=? LIMIT 1", (channel,)).fetchone() is not None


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
        content.append({"type": "text", "text": f"[#{m['channel']}] {m['author']} at {when} UTC:\n{m['text'] or '(no text)'}"})
        for mime, data in m.get("img_data", [])[:4]:
            content.append({"type": "image", "source": {"type": "base64", "media_type": mime,
                                                        "data": base64.b64encode(data).decode()}})
    return content


def extract(settings: Settings, msgs: list[dict], *, now: datetime | None = None, notes: bool = True,
            budget: bool = True, purpose: str = "leadwatch") -> dict | None:
    """Ask Opus what moves the new messages contain and whether they're worth an email. None if not
    configured, over budget, or failed."""
    from .. import escalate

    if not cfg(settings)["extract_with_opus"] or not env("ANTHROPIC_API_KEY"):
        return None
    block = escalate.budget_block(settings) if budget else None
    if block and "monthly" in block:
        log.info("leadwatch: skipping Opus read (%s)", block)
        return None
    content = build_content(settings, msgs, now=now, notes=notes)
    try:
        import anthropic

        model = "claude-opus-5-5"  # this call uses the Anthropic client; agent.model may be a Gemini/OpenRouter model
        client = anthropic.Anthropic(api_key=env("ANTHROPIC_API_KEY"), timeout=180)
        t0 = time.monotonic()
        body = dict(model=model, max_tokens=16000, system=extract_system(settings), thinking={"type": "adaptive"},
                    output_config={"effort": "medium", "format": {"type": "json_schema", "schema": EXTRACT_SCHEMA}},
                    messages=[{"role": "user", "content": content}])
        with llmlog.call("anthropic", model, purpose, system=body["system"], prompt=content, request=body,
                         ref=",".join(m["id"] for m in msgs),
                         settings={"effort": "medium", "max_tokens": 16000, "thinking": "adaptive"}) as lc:
            resp = client.messages.create(**body)
            lc.anthropic(resp)
        usage.record(resp.model, resp.usage, purpose, ref=",".join(m["id"] for m in msgs),
                     seconds=time.monotonic() - t0)
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return json.loads(text)
    except Exception:  # noqa: BLE001
        log.exception("leadwatch: Opus read failed")
        return None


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


def apply_stated_weights(msgs: list[dict], ex: dict, list_channels=()) -> dict:
    """Replace the model's weights with what the posts state. Drops moves whose ticker isn't in the posts."""
    text = "\n".join(m.get("text") or "" for m in msgs)
    lists = [mv for m in msgs if m.get("channel") in list_channels for mv in list_moves(m.get("text") or "")]
    if lists:
        return dict(ex, full_list=True, moves=lists, weights_from="the posted list (code)")
    out = []
    for mv in ex.get("moves") or []:
        tk = (mv.get("ticker") or "").upper()
        if not tk or not re.search(rf"(?<![A-Za-z]){re.escape(tk)}(?![A-Za-z])", text, re.I):
            continue   # the model named a ticker the posts don't mention
        w = stated_weight(text, tk, mv.get("action", ""))
        act = mv.get("action")
        if w is not None and w < 0 and act in ("trim", "sell", "add", "buy", "other"):
            act = "short"                       # "Selling BBB short -5%" is a new short, not a trim
        elif w == 0 and act in ("trim", "other"):
            act = "cover" if act == "cover" else "sell"
        out.append(dict(mv, action=act, weight_from_pct=None, weight_to_pct=w,
                        note=(mv.get("note") or "") + ("" if w is not None else " (no weight stated, no share count)")))
    return dict(ex, full_list=False, moves=out, weights_from="the post text (code)")


def extract_gemma(settings: Settings, msgs: list[dict]) -> dict | None:
    """The local Gemma reads trade posts for ticker, action and weight (text only). Python computes the shares."""
    from .. import llm

    c = cfg(settings)
    try:
        b = book.load()
        held = ", ".join(f"{t} {w:.4g}%" for t, w in sorted(b["weights"].items(), key=lambda x: -abs(x[1])))
        book_line = f"His weights as last recorded ({b['as_of']}): {held}."
    except FileNotFoundError:
        book_line = ""
    posts = "\n\n".join(f"[#{m['channel']}] {c['display_name']} at {(m['time'] or '')[:16].replace('T', ' ')} UTC:\n"
                         f"{m['text'] or '(no text)'}" + (" [image attached, not shown]" if m.get("imgs") else "")
                         for m in msgs)
    system = (extract_system(settings) + "\n\nAlso give a one or two sentence plain summary of what he did. "
              "Use his current weight below to work out weight_from_pct and a stated cut (\"half off\") when the "
              "post doesn't give the numbers.\n" + book_line)
    cfg_llm = dict(settings.llm, max_tokens=max(2000, int(settings.llm.get("max_tokens", 1200))))
    try:
        r, _meta = llm.structured(cfg_llm, system, posts, _Read, purpose="leadwatch_gemma")
    except Exception:  # noqa: BLE001
        log.exception("leadwatch: Gemma read failed")
        return None
    d = r.model_dump()
    d["read_by"] = "gemma"
    d = apply_stated_weights(msgs, d, c["list_channels"])
    d["is_portfolio_change"] = bool(d["moves"])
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
        parts.append(f"[#{m['channel']}] {name} at {when} UTC: {m['text'] or '(no text)'}{img}")
    return "\n\n".join(parts)


def classify_jev(settings: Settings, msgs: list[dict], *, now: datetime | None = None, notes: bool = True,
                 history_days: int | None = None, purpose: str = "leadwatch_jev") -> dict | None:
    """Jev's label for a batch: {category, probabilities, confidence}. None if no key or the call failed."""
    if not env("OPENROUTER_API_KEY"):
        return None
    import httpx

    c = cfg(settings)
    state = jev_state(settings, msgs, now=now, notes=notes, history_days=history_days)
    body = {"model": c["jev_model"], "state": state,
            "questions": {"category": {"type": "choice", "instructions": JEV_INSTRUCTIONS, "criteria": JEV_CRITERIA}}}
    try:
        with llmlog.call("openrouter_decisions", c["jev_model"], purpose, prompt=state, request=body,
                         ref=",".join(m["id"] for m in msgs)) as lc:
            resp = httpx.post("https://openrouter.ai/api/alpha/decisions", json=body, timeout=120,
                              headers={"Authorization": f"Bearer {env('OPENROUTER_API_KEY')}"})
            lc.http(resp)
            resp.raise_for_status()
            data = resp.json()
            lc.openrouter_decisions(data)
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


# ----------------------------------------------------------------------------------------------- deltas
def deltas(settings: Settings, moves: list[dict], prices: dict[str, float]) -> list[dict]:
    """Per move and account: shares now, shares at the trader's new weight, and the difference (book.delta_rows)."""
    try:
        restricted = book.load()["restricted"]
    except FileNotFoundError:
        restricted = set()
    restricted |= {t.upper() for t in cfg(settings).get("restricted", [])}
    weights, instruments, extra = {}, {}, {}
    for mv in moves:
        t = mv["ticker"].upper()
        to = mv.get("weight_to_pct")
        weights[t] = 0.0 if to is None and mv["action"] == "sell" else to
        instruments[t] = mv["instrument"]
        extra[t] = {"action": mv["action"], "from": mv.get("weight_from_pct")}
    return book.delta_rows(settings, weights, prices, restricted, instruments, extra)


def _prices(tickers: list[str]) -> dict[str, float]:
    import yfinance as yf

    if not tickers:
        return {}
    try:
        df = yf.download(sorted(set(tickers)), period="5d", auto_adjust=False, progress=False)["Close"]
        last = df.ffill().iloc[-1]
        return {k: float(v) for k, v in last.items() if v == v}
    except Exception:  # noqa: BLE001
        log.exception("leadwatch: price fetch failed")
        return {}


# ------------------------------------------------------------------------------------------------- job
def run(settings: Settings, *, dry_run: bool = False, seed: bool = False, now: datetime | None = None) -> dict:
    summary = _run(settings, dry_run=dry_run, seed=seed)
    try:
        d = maybe_digest(settings, now=now, dry_run=dry_run)
        if d:
            summary["digest"] = d
    except Exception:  # noqa: BLE001  the digest must never break the watcher
        log.exception("leadwatch: digest failed")
    return summary


def _run(settings: Settings, *, dry_run: bool = False, seed: bool = False) -> dict:
    c = cfg(settings)
    authors = {a.lower() for a in c["authors"]}
    pages = read_channels(settings)
    summary = {"status": "ok", "new": 0, "from_lead": 0, "emailed": None}
    fresh = []
    for ch, msgs in pages.items():
        first_time = not _is_seeded(ch)
        new = _store(ch, msgs)
        summary["new"] += len(new)
        if seed or first_time:
            continue  # first run: record what's there without alerting
        fresh += [m for m in new if (m["author"] or "").lower() in authors]
    summary["from_lead"] = len(fresh)
    if not fresh:
        return summary
    fresh.sort(key=lambda m: m["time"] or "")

    if c.get("classifier") == "jev":
        j = None
        if looks_like_trade(fresh, c["list_channels"]):
            verdict = "trade"            # Python's rule: trades are always emailed, no model decides
            reason = "Trade wording or a portfolio-list post (Python rule), so always sent."
        else:
            j = classify_jev(settings, fresh)
            verdict = jev_verdict(j, c)
            reason = ("Jev: " + _odds(j)) if j else "Jev didn't answer, so this was sent anyway."
        summary["category"], summary["jev"] = verdict, j
        if verdict == "chatter":
            _suppress(fresh, {"classifier": "jev", "jev": j, "category": "chatter",
                              "category_reason": _odds(j), "summary": None}, dry_run)
            summary["emailed"] = "suppressed (chatter): " + _odds(j)
            return summary
        ex = None
        if verdict in ("trade", "unread"):   # read tickers and weights for the share table
            ex = extract(settings, fresh) if c.get("extract_with") == "opus" else extract_gemma(settings, fresh)
        ex = dict(ex or {"summary": None, "is_portfolio_change": verdict == "trade", "full_list": False, "moves": []},
                  category=verdict if verdict != "unread" else "trade", category_reason=reason,
                  view_changes=(ex or {}).get("view_changes", []))
    else:
        ex = extract(settings, fresh)
        verdict = worth_email(ex, c)
        summary["category"] = verdict
        if verdict == "chatter":
            _suppress(fresh, ex, dry_run)
            summary["emailed"] = "suppressed (chatter): " + (ex.get("category_reason") or "")
            return summary
    moves = (ex or {}).get("moves", [])
    changed = [m for m in moves if m["action"] != "hold"] if (ex or {}).get("full_list") else moves
    prices = _prices(list({m["ticker"].upper() for m in moves} | set(settings.tickers)))
    rows = deltas(settings, changed, prices)
    full_rows = deltas(settings, moves, prices) if (ex or {}).get("full_list") else []

    tickers = ", ".join(dict.fromkeys(m["ticker"].upper() for m in changed)) if changed else ""
    name = c["display_name"]
    prefix = f"{name} view: " if verdict == "view_change" and not tickers else f"{name}: "
    subject = prefix + (tickers or ((ex or {}).get("summary") or fresh[-1]["text"] or "new post")[:70])
    html = notify.render("leadwatch.html", name=name, msgs=fresh, ex=ex, rows=rows, full_rows=full_rows,
                         when=datetime.now(settings.tz).strftime("%a %b %-d, %-I:%M %p ET"),
                         to_et=lambda iso: _to_et(settings, iso))
    summary["emailed"] = notify.deliver(subject, html, kind="leadwatch", dry_run=dry_run)
    if not dry_run:
        with db.connect() as conn:
            for m in fresh:
                conn.execute("UPDATE lead_messages SET alerted=1, extraction=? WHERE id=?", (json.dumps(ex), m["id"]))
    return summary


def _odds(j: dict | None) -> str:
    if not j:
        return ""
    p = j["probabilities"]
    return ", ".join(f"{k.replace('_', ' ')} {p.get(k, 0):.0%}" for k in ("trade", "view_change", "chatter")) + "."


def worth_email(ex: dict | None, c: dict) -> str:
    """'trade', 'view_change', 'chatter', or 'unread' (Opus didn't answer: email anyway, nothing is dropped)."""
    if not ex:
        return "unread"
    cat = ex.get("category") or "view_change"
    if ex.get("moves") or ex.get("is_portfolio_change"):
        cat = "trade"
    if cat == "chatter" and c.get("email_chatter"):
        return "chatter_emailed"
    return cat


def _suppress(msgs: list[dict], ex: dict, dry_run: bool) -> None:
    """Keep chatter out of the inbox but on record: lead_messages.alerted=2 plus a line in suppressed.jsonl."""
    rec = {"logged_at": db.now_iso(), "reason": ex.get("category_reason"), "summary": ex.get("summary"),
           "posts": [{"id": m["id"], "channel": m["channel"], "time": m["time"], "text": m["text"],
                      "images": m.get("imgs", [])} for m in msgs]}
    log.info("leadwatch: not emailing %d chatter post(s): %s", len(msgs), rec["reason"])
    if dry_run:
        return
    SUPPRESSED_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SUPPRESSED_LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    with db.connect() as conn:
        for m in msgs:
            conn.execute("UPDATE lead_messages SET alerted=2, extraction=? WHERE id=?", (json.dumps(ex), m["id"]))


# ----------------------------------------------------------------------------------------------- digest
DIGEST_HTML = """{% extends "base.html" %}
{% block kicker %}{{ name }}'s Discord · {{ day }}{% endblock %}
{% block title %}{{ n }} post{{ 's' if n != 1 }} held back today{% endblock %}
{% block body %}
<tr><td style="padding:12px 24px 4px 24px;font-size:13px;color:#6b6760;">These weren't emailed because Jev read them as
chatter (not a trade, no change in his view). Listed so nothing is lost; reply-worthy ones mean the filter needs a look.</td></tr>
{% for b in batches %}
<tr><td style="padding:10px 24px 2px 24px;font-size:12px;color:#6b6760;">{{ b.when }} · {{ b.reason }}</td></tr>
{% for p in b.posts %}
<tr><td style="padding:2px 24px 2px 36px;font-size:14px;line-height:1.45;white-space:pre-wrap;">{{ p.text or '(image only)' }}{% if p.images %} <a href="{{ p.images[0] }}">[image]</a>{% endif %}</td></tr>
{% endfor %}
{% endfor %}
{% endblock %}"""


def maybe_digest(settings: Settings, now: datetime | None = None, dry_run: bool = False) -> str | None:
    """Once a day at digest_at (ET): one email listing the posts held back as chatter since the last digest."""
    c = cfg(settings)
    if not c.get("digest") or not SUPPRESSED_LOG.exists():
        return None
    now = (now or datetime.now(timezone.utc)).astimezone(settings.tz)
    if now.strftime("%H:%M") < c.get("digest_at", "21:45"):
        return None
    day = now.strftime("%Y-%m-%d")
    with db.connect() as conn:
        if db.run_done(conn, "leadwatch_digest", day):
            return None
        last = conn.execute("SELECT MAX(created_at) FROM runs WHERE kind='leadwatch_digest' AND status='ok'").fetchone()[0]
    recs = [json.loads(l) for l in SUPPRESSED_LOG.read_text().splitlines() if l.strip()]
    recs = [r for r in recs if not last or r["logged_at"] > last]
    if recs:
        batches = [{"when": _to_et(settings, (r["posts"] or [{}])[0].get("time")), "reason": r.get("reason") or "",
                    "posts": r["posts"]} for r in recs]
        n = sum(len(b["posts"]) for b in batches)
        html = notify._jinja.from_string(DIGEST_HTML).render(name=c["display_name"], day=now.strftime("%a %b %-d"),
                                                             n=n, batches=batches)
        out = notify.deliver(f"{c['display_name']}: {n} post{'s' if n != 1 else ''} held back today", html,
                             kind="leadwatch_digest", dry_run=dry_run)
    else:
        out = "nothing held back"
    if not dry_run:
        with db.connect() as conn:
            db.record_run(conn, "leadwatch_digest", day, "ok", out[:200])
    return out


def _to_et(settings: Settings, iso: str | None) -> str:
    if not iso:
        return ""
    t = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(settings.tz)
    return t.strftime("%a %b %-d, %-I:%M %p ET")


def due_slot(settings: Settings, now: datetime) -> str | None:
    """The run slot for this tick, or None outside the configured hours."""
    c = cfg(settings)
    if not c["enabled"]:
        return None
    start, end = c["hours"]
    hhmm = now.strftime("%H:%M")
    if not (start <= hhmm <= end):
        return None
    step = max(5, int(c["every_minutes"]))
    minute = (now.hour * 60 + now.minute) // step * step
    return f"{now:%Y-%m-%d}T{minute // 60:02d}:{minute % 60:02d}"
