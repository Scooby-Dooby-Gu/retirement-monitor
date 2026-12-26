"""News and filings for a ticker, from free sources. Each source is optional and fails soft."""
from __future__ import annotations

import logging
import urllib.parse
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache

import feedparser
import httpx

from .config import env

log = logging.getLogger(__name__)
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X) retirement-monitor/0.1"


@dataclass
class Item:
    kind: str          # headline | filing
    title: str
    source: str
    published: str     # ISO timestamp
    url: str
    summary: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def google_news(ticker: str, name: str, days: int) -> list[Item]:
    q = urllib.parse.quote(f'"{name}" OR {ticker} stock when:{days}d')
    feed = feedparser.parse(f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en", agent=UA)
    items = []
    for e in feed.entries:
        try:
            published = parsedate_to_datetime(e.published).astimezone(timezone.utc).isoformat()
        except (AttributeError, TypeError, ValueError):   # no or unreadable date on this entry
            published = ""
        src = getattr(e, "source", {}).get("title", "Google News")
        items.append(Item("headline", e.title, src, published, e.link))
    return items


def finnhub(ticker: str, days: int, as_of: datetime | None = None) -> list[Item]:
    """Company news over the last `days`. With `as_of` (a past moment), only what was published before it:
    Finnhub's free plan keeps about a year of company news."""
    key = env("FINNHUB_API_KEY")
    if not key:
        return []
    today = as_of.date() if as_of else date.today()
    resp = httpx.get(
        "https://finnhub.io/api/v1/company-news",
        params={"symbol": ticker, "from": (today - timedelta(days=days)).isoformat(), "to": today.isoformat()},
        headers={"X-Finnhub-Token": key},
        timeout=20,
    )
    resp.raise_for_status()
    return [
        Item("headline", n["headline"], n.get("source", "Finnhub"),
             datetime.fromtimestamp(n["datetime"], timezone.utc).isoformat(), n["url"], (n.get("summary") or "")[:400])
        for n in resp.json() if not as_of or n["datetime"] < as_of.timestamp()
    ]


@lru_cache(maxsize=1)
def _sec_cik_map(contact: str) -> dict[str, int]:
    resp = httpx.get("https://www.sec.gov/files/company_tickers.json", headers={"User-Agent": contact}, timeout=20)
    resp.raise_for_status()
    return {v["ticker"].upper(): int(v["cik_str"]) for v in resp.json().values()}


def sec_filings(ticker: str, days: int, as_of: datetime | None = None) -> list[Item]:
    """Recent 8-K (US) / 6-K (foreign) filings: the most reliable 'something happened' signal.
    With `as_of`, only filings accepted by EDGAR before that moment, from the `days` before it."""
    contact = env("SEC_CONTACT")
    if not contact:
        return []
    cik = _sec_cik_map(contact).get(ticker.upper())
    if not cik:
        return []
    resp = httpx.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", headers={"User-Agent": contact}, timeout=20)
    resp.raise_for_status()
    recent = resp.json()["filings"]["recent"]
    cutoff = ((as_of.date() if as_of else date.today()) - timedelta(days=days)).isoformat()
    items = []
    for form, fdate, acc, doc, items_desc, accepted in zip(
        recent["form"], recent["filingDate"], recent["accessionNumber"], recent["primaryDocument"],
        recent.get("items", [""] * len(recent["form"])), recent.get("acceptanceDateTime", [""] * len(recent["form"])),
    ):
        if fdate < cutoff:
            break
        if as_of and (not accepted or datetime.fromisoformat(accepted.replace("Z", "+00:00")) >= as_of):
            continue
        if form in ("8-K", "6-K", "8-K/A"):
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"
            title = f"{form} filed {fdate}" + (f" (items {items_desc})" if items_desc else "")
            items.append(Item("filing", title, "SEC EDGAR", fdate, url, _explain_8k_items(items_desc)))
    return items


_8K_ITEMS = {
    "1.01": "material agreement", "1.02": "termination of material agreement", "2.01": "acquisition/disposition",
    "2.02": "earnings results", "2.05": "restructuring/layoffs", "2.06": "impairment", "3.01": "delisting notice",
    "4.02": "restatement", "5.02": "executive/director change", "7.01": "Reg FD disclosure", "8.01": "other events",
}


def _explain_8k_items(items_desc: str) -> str:
    parts = [_8K_ITEMS[i.strip()] for i in (items_desc or "").split(",") if i.strip() in _8K_ITEMS]
    return ", ".join(parts)


def gather(ticker: str, name: str, days: int, limit: int, as_of: datetime | None = None) -> list[Item]:
    """Filings first, then the newest headlines. With `as_of`, a past moment: only what was out by then
    (Google News has no history, so it is left out)."""
    items: list[Item] = []
    fetches = [lambda: sec_filings(ticker, days, as_of), lambda: finnhub(ticker, days, as_of)]
    if as_of is None:
        fetches.append(lambda: google_news(ticker, name, days))
    for fetch in fetches:
        try:
            items.extend(fetch())
        except Exception as exc:  # noqa: BLE001
            log.warning("news source failed for %s: %s", ticker, exc)

    seen, unique = set(), []
    for it in items:
        key = it.title.lower()[:80]
        if key not in seen:
            seen.add(key)
            unique.append(it)
    filings = [i for i in unique if i.kind == "filing"]
    headlines = sorted((i for i in unique if i.kind == "headline"), key=lambda i: i.published, reverse=True)
    return filings + headlines[: max(0, limit - len(filings))]
