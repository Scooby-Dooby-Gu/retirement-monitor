"""Peer news for the agent: how a holding's closest peers moved today, whether any reported earnings in the last
two days, and what their latest news says.

A stock often moves on a peer's news (SanDisk after Micron's earnings), and the holding's own headlines may not
say so. This module adds that, from free sources:

- the peer list: your own list in config `peers.lists` first, then Finnhub's peers lookup (same sub-industry,
  cached for a week in data/peers_cache.json), the stock itself left out, cut to `peers.max_peers`;
- each peer's move today (Finnhub quote) and any earnings in the last `peers.earnings_days` days (Finnhub's
  earnings calendar, with EPS and revenue against estimates);
- each peer's headlines since the previous trading day (Finnhub company news), condensed by the local model
  (Gemma) into one short line per peer. Figures in the brief come from code, never from the model.

`brief_lines` gives the "Peers" block for the alert brief; `lookup` backs the agent's peer_news tool, which returns
the headlines themselves. Every part fails soft: a missing key, a source that is down or a local model that
doesn't answer only leaves that part out.
"""
from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field

from . import llm, market, news
from .config import DATA_DIR, Settings, env

log = logging.getLogger(__name__)

CACHE_PATH = DATA_DIR / "peers_cache.json"
DEFAULTS = {"enabled": True, "max_peers": 4, "earnings_days": 2, "headlines_per_peer": 6, "cache_days": 7,
            "summarize": True, "summary_timeout_seconds": 60, "grouping": "subIndustry", "lists": {}}
FIGURE_RE = re.compile(r"\d")   # no figures at all in the model's lines; code supplies them
TIMEOUT = 8
NY = ZoneInfo("America/New_York")


def cfg(settings: Settings) -> dict:
    return DEFAULTS | (settings.raw.get("peers") or {})


# --------------------------------------------------------------------------------------------
# Peer list
# --------------------------------------------------------------------------------------------

def _load_cache() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _finnhub_peers(ticker: str, grouping: str, cache_days: int) -> list[str]:
    """Finnhub's peers for `ticker` (same country and sub-industry), cached on disk. [] without a key."""
    cache = _load_cache()
    hit = cache.get(ticker)
    if hit and time.time() - hit.get("at", 0) < cache_days * 86400:
        return hit["peers"]
    key = env("FINNHUB_API_KEY")
    if not key:
        return []
    out: list[str] = []
    for g in dict.fromkeys([grouping, "industry"]):   # sub-industry first; widen if it finds nobody
        r = httpx.get("https://finnhub.io/api/v1/stock/peers", params={"symbol": ticker, "grouping": g},
                      headers={"X-Finnhub-Token": key}, timeout=TIMEOUT)
        r.raise_for_status()
        out = [p.upper() for p in (r.json() or []) if isinstance(p, str) and p.upper() != ticker]
        if out:
            break
    cache[ticker] = {"at": time.time(), "peers": out}
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache, indent=1, sort_keys=True))
    except OSError as exc:
        log.warning("peers cache not saved: %s", exc)
    return out


def peer_list(settings: Settings, ticker: str) -> list[str]:
    """Your list first, then Finnhub's, without the stock itself or repeats, cut to max_peers."""
    c = cfg(settings)
    ticker = ticker.upper()
    mine = [p.upper() for p in (c["lists"] or {}).get(ticker, [])]
    try:
        theirs = _finnhub_peers(ticker, c["grouping"], c["cache_days"])
    except Exception as exc:  # noqa: BLE001  (Finnhub down or no plan for this symbol)
        log.warning("finnhub peers failed for %s: %s", ticker, exc)
        theirs = []
    return [p for p in dict.fromkeys(mine + theirs) if p != ticker][: int(c["max_peers"])]


# --------------------------------------------------------------------------------------------
# Facts per peer
# --------------------------------------------------------------------------------------------

def prev_trading_day(d: date) -> date:
    d -= timedelta(days=1)
    while not market.nyse_open(d):
        d -= timedelta(days=1)
    return d


def quote(sym: str) -> dict | None:
    """Finnhub's quote: today's % change and the time of the last trade (New York date)."""
    key = env("FINNHUB_API_KEY")
    if not key:
        return None
    r = httpx.get("https://finnhub.io/api/v1/quote", params={"symbol": sym}, headers={"X-Finnhub-Token": key}, timeout=TIMEOUT)
    r.raise_for_status()
    q = r.json()
    if not q.get("t") or q.get("dp") is None:
        return None
    when = datetime.fromtimestamp(q["t"], timezone.utc).astimezone(NY)
    return {"pct": round(float(q["dp"]), 2), "price": q.get("c"), "date": when.date().isoformat()}


def earnings(sym: str, d: date, days: int) -> list[dict]:
    """Earnings reports for `sym` from `days` calendar days before `d` through `d` (Finnhub calendar)."""
    key = env("FINNHUB_API_KEY")
    if not key:
        return []
    r = httpx.get("https://finnhub.io/api/v1/calendar/earnings",
                  params={"from": (d - timedelta(days=days)).isoformat(), "to": d.isoformat(), "symbol": sym},
                  headers={"X-Finnhub-Token": key}, timeout=TIMEOUT)
    r.raise_for_status()
    rows = [x for x in r.json().get("earningsCalendar") or [] if x.get("date")]
    return sorted(({k: x.get(k) for k in ("date", "hour", "epsActual", "epsEstimate", "revenueActual",
                                          "revenueEstimate", "quarter", "year")} for x in rows),
                  key=lambda x: x["date"], reverse=True)


def _money(v: float) -> str:
    a = abs(v)
    return f"${v / 1e9:.2f}B" if a >= 1e9 else f"${v / 1e6:.0f}M" if a >= 1e6 else f"${v:,.0f}"


def describe_earnings(e: dict, today: date) -> str:
    """'reported Dec 17 after the close: EPS $4.78 vs $3.95 expected (beat); revenue $13.60B vs $12.90B (beat)'."""
    d = date.fromisoformat(e["date"])
    when = {"bmo": " before the open", "amc": " after the close", "dmh": " during the day"}.get(e.get("hour") or "", "")
    day = "today" if d == today else d.strftime("%b %-d")
    if e.get("epsActual") is None and e.get("revenueActual") is None:
        return f"reports {day}{when} (no results yet)"
    parts = []
    for label, act, est, f in (("EPS", e.get("epsActual"), e.get("epsEstimate"), lambda v: f"${v:.2f}"),
                               ("revenue", e.get("revenueActual"), e.get("revenueEstimate"), _money)):
        if act is None:
            continue
        if est is None:
            parts.append(f"{label} {f(act)}")
        else:
            verdict = "beat" if act > est else "miss" if act < est else "in line"
            parts.append(f"{label} {f(act)} vs {f(est)} expected ({verdict})")
    return f"reported {day}{when}: " + "; ".join(parts)


def _headlines(sym: str, since: date, limit: int, as_of: datetime | None = None) -> list[news.Item]:
    days = max(1, ((as_of.date() if as_of else date.today()) - since).days)
    items = news.finnhub(sym, days, as_of) if as_of else news.finnhub(sym, days)
    seen, out = set(), []
    for it in sorted(items, key=lambda i: i.published, reverse=True):
        k = it.title.lower()[:80]
        if k not in seen and it.published[:10] >= since.isoformat():
            seen.add(k)
            out.append(it)
    return out[:limit]


def facts(settings: Settings, ticker: str, d: str, *, peers: list[str] | None = None, headlines: int | None = None,
          as_of: datetime | None = None, closes=None) -> list[dict]:
    """For each peer: today's move, recent earnings and headlines since the previous trading day.

    Live (as_of None): moves from Finnhub quotes. A past moment (as_of): moves from `closes` where the peer is in
    them, and only news published before as_of.
    """
    c = cfg(settings)
    peers = peer_list(settings, ticker) if peers is None else peers
    day = date.fromisoformat(d)
    since = prev_trading_day(day)
    held = set(settings.tickers)
    n = headlines or int(c["headlines_per_peer"])

    def one(p: str) -> dict:
        row: dict = {"ticker": p, "name": settings.name(p) if p in settings.securities else None, "held": p in held}
        for part, fn in (
                ("move", lambda: (_past_move(closes, p, day) if as_of else quote(p))),
                ("earnings", lambda: earnings(p, day if not as_of else day - timedelta(days=1), int(c["earnings_days"]))),
                ("headlines", lambda: [i.to_dict() for i in _headlines(p, since, n, as_of)])):
            try:
                row[part] = fn()
            except Exception as exc:  # noqa: BLE001
                log.warning("peer %s %s failed: %s", p, part, exc)
                row[part] = None
        return row

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(one, peers))


def _past_move(closes, sym: str, day: date) -> dict | None:
    """The peer's last full-day move before `day`, from saved closes (None if we don't track it)."""
    import pandas as pd
    if closes is None or sym not in closes.columns:
        return None
    px = closes[sym].loc[:pd.Timestamp(day) - pd.Timedelta(days=1)].dropna()
    if len(px) < 2:
        return None
    return {"pct": round((px.iloc[-1] / px.iloc[-2] - 1) * 100, 2), "price": float(px.iloc[-1]),
            "date": px.index[-1].strftime("%Y-%m-%d")}


# --------------------------------------------------------------------------------------------
# The local model's one line per peer
# --------------------------------------------------------------------------------------------

class PeerLine(BaseModel):
    ticker: str
    line: str = Field(description="what the peer's news says, at most 20 words, no figures")


class PeerDigest(BaseModel):
    peers: list[PeerLine]


SYSTEM = """You condense news about a company's peers for an analyst who owns the company.
For each peer with headlines, write one line of at most 20 words: what happened (earnings, guidance, analyst \
moves, deals, products, demand or pricing) and what it may say about the industry. Use only the headlines given.
- No figures at all (no prices, percentages, dollar amounts or other numbers); the analyst sees verified figures \
separately.
- Skip peers that have no headlines, and headlines that are only market recaps or lists of movers.
- Plain words. No advice about buying or selling."""


def _digest_prompt(ticker: str, name: str, rows: list[dict]) -> str:
    blocks = []
    for r in rows:
        hs = r.get("headlines") or []
        if not hs:
            continue
        lines = "\n".join(f"- ({h['published'][:16]}, {h['source']}) {h['title']}"
                          + (f" | {h['summary'][:200]}" if h.get("summary") else "") for h in hs)
        blocks.append(f"Peer {r['ticker']}{' (' + r['name'] + ')' if r.get('name') else ''}:\n{lines}")
    return f"The company: {name} ({ticker}).\n\n" + "\n\n".join(blocks)


def _check(rows: list[dict]):
    allowed = {r["ticker"] for r in rows if r.get("headlines")}

    def check(dg: PeerDigest) -> str | None:
        bad = [p.ticker for p in dg.peers if p.ticker.upper() not in allowed]
        if bad:
            return f"tickers {bad} are not peers with headlines; use only {sorted(allowed)}."
        for p in dg.peers:
            if FIGURE_RE.search(p.line):
                return f"the line for {p.ticker} contains a figure; leave all numbers out."
            if len(p.line.split()) > 30:
                return f"the line for {p.ticker} is too long; at most 20 words."
        return None
    return check


def digest(settings: Settings, ticker: str, rows: list[dict]) -> dict[str, str]:
    """{peer: one line} from the local model. {} if there are no headlines or the model fails."""
    c = cfg(settings)
    if not c["summarize"] or not any(r.get("headlines") for r in rows):
        return {}
    llm_cfg = settings.llm | {"timeout_seconds": c["summary_timeout_seconds"]}
    try:
        dg, _meta = llm.structured(llm_cfg, SYSTEM, _digest_prompt(ticker, settings.name(ticker), rows), PeerDigest,
                                   check=_check(rows), purpose="peer_digest", ticker=ticker)
    except Exception as exc:  # noqa: BLE001  (local model down or no valid answer)
        log.warning("peer digest failed for %s: %s", ticker, exc)
        return {}
    return {p.ticker.upper(): p.line.strip().rstrip(".") for p in dg.peers if p.line.strip().rstrip(".")}


# --------------------------------------------------------------------------------------------
# Brief and tool
# --------------------------------------------------------------------------------------------

def _move_text(m: dict | None, d: str) -> str:
    if not m:
        return "move n/a"
    when = "today" if m["date"] == d else f"on {date.fromisoformat(m['date']).strftime('%b %-d')}"
    return f"{m['pct']:+.1f}% {when}"


def brief_lines(settings: Settings, c: dict) -> str | None:
    """The 'Peers' block for the alert brief (live only). None when peer news is off or no peers are found."""
    if not cfg(settings)["enabled"]:
        return None
    rows = facts(settings, c["ticker"], c["date"])
    if not rows:
        return None
    lines_by = digest(settings, c["ticker"], rows)
    today = date.fromisoformat(c["date"])
    out = [f"Peers of {c['ticker']} (today's move, earnings in the last {cfg(settings)['earnings_days']} days, "
           "news since the previous trading day condensed by the local model; call peer_news for the headlines):"]
    for r in rows:
        bits = [_move_text(r.get("move"), c["date"])]
        if r.get("held"):
            bits.append("you hold it")
        for e in (r.get("earnings") or [])[:1]:
            bits.append(describe_earnings(e, today))
        if r["ticker"] in lines_by:
            bits.append("news: " + lines_by[r["ticker"]])
        elif r.get("headlines"):
            bits.append(f"{len(r['headlines'])} headlines, not condensed")
        elif r.get("headlines") is not None:
            bits.append("no news")
        name = f" ({r['name']})" if r.get("name") else ""
        out.append(f"- {r['ticker']}{name}: " + "; ".join(bits) + ".")
    return "\n".join(out)


def lookup(settings: Settings, ticker: str, peer: str | None, days: int, *, cutoff: str | None = None,
           closes=None) -> dict:
    """The peer_news tool: one peer (any symbol) or the holding's peer list, with moves, earnings and headlines.

    `cutoff` (YYYY-MM-DD, a past alert): only news published before that day, moves from saved closes.
    """
    days = max(1, min(int(days), 14))
    d = cutoff or datetime.now(NY).date().isoformat()
    as_of = datetime.combine(date.fromisoformat(cutoff), datetime.min.time(), NY) if cutoff else None
    peers = [peer.upper().strip()] if peer else peer_list(settings, ticker)
    rows = facts(settings, ticker, d, peers=peers, headlines=20 if peer else int(cfg(settings)["headlines_per_peer"]),
                 as_of=as_of, closes=closes)
    if days > 1:   # facts() reads since the previous trading day; widen on request
        since = date.fromisoformat(d) - timedelta(days=days)
        for r in rows:
            try:
                r["headlines"] = [i.to_dict() for i in _headlines(r["ticker"], since, 20 if peer else 10, as_of)]
            except Exception as exc:  # noqa: BLE001
                log.warning("peer %s headlines failed: %s", r["ticker"], exc)
    today = date.fromisoformat(d)
    out = {"ticker": ticker.upper(), "peers": [
        {"ticker": r["ticker"], **({"name": r["name"]} if r.get("name") else {}), "you_hold_it": r["held"],
         "move": r.get("move"),
         "earnings": [describe_earnings(e, today) for e in (r.get("earnings") or [])],
         "headlines": [{"published_utc": h["published"][:16], "source": h.get("source"), "title": h.get("title"),
                        "summary": h.get("summary"), "url": h.get("url")} for h in (r.get("headlines") or [])]}
        for r in rows]}
    if cutoff:
        out["note"] = "past alert: only news published before the alert day; moves only for symbols we track"
    if not peers:
        out["note"] = "no peers found (add some under peers.lists in config.yaml)"
    return out
