"""The text behind a headline: download a news page or SEC filing, keep the article, and say how much of it was free.

Used by the `read_article` tool of the news agent (newsagent.py) and of the risk agent (agent.py). The models name an
item from the headline list, never an address, so they can only open pages the news sources gave us.

How a page is read:
  1. A plain download, following redirects. SEC filings also bring their press release (exhibit 99).
  2. If that gives no article (Google News links, pages built by scripts), a headless Chromium with no profile and no
     sign-ins (needs playwright).
  3. trafilatura drops menus, ads and scripts, and keeps the text and the publish time.

No logins and no way around paywalls: a page we can't read is reported as such. `status`:
  full      the article's text
  partial   only a preview (short text, or the site marks it as subscriber-only)
  blocked   the site refused (401, 403, 429, a robot check), or there was no text
  failed    network error, timeout, bad address
"""
from __future__ import annotations

import ipaddress
import json
import logging
import re
import socket
import time
from dataclasses import asdict, dataclass
from urllib.parse import urljoin, urlsplit

import httpx

from .config import env

log = logging.getLogger(__name__)
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X) retirement-monitor/0.1"
MAX_BYTES = 4_000_000
MAX_CHARS = 12_000          # about 3,000 tokens
MIN_FULL_CHARS = 700        # shorter than this is a preview, not an article
PAYWALL_RE = re.compile(
    r"subscribe (now )?to (continue|read|unlock)|to continue reading|subscribers? only|already a (subscriber|member)\?"
    r"|(sign|log) in to (continue|read)|create (a )?free account to|unlock (this|the full) (article|story)", re.I)
ROBOT_RE = re.compile(r"are you a robot|verify you are (a )?human|enable javascript and cookies|access (is )?denied"
                      r"|unusual traffic|press & hold|you('re| are) not a (ro)?bot|confirm you are (a )?human"
                      r"|security service to protect|^\W*403\b", re.I)
MIN_CHARS = 100             # shorter than this is an error or an empty page, not even a preview
ROBOT_NOTE = "the site refused or asked for a robot check"
PUBLISHED_RE = (
    re.compile(r'"datePublished"\s*:\s*"([^"]{10,40})"'),
    re.compile(r'<meta[^>]+(?:property|name|itemprop)=["\'](?:article:published_time|datePublished|pubdate|date)["\']'
               r'[^>]+content=["\']([^"\']{10,40})', re.I),
    re.compile(r'<meta[^>]+content=["\']([^"\']{10,40})["\'][^>]+(?:property|name|itemprop)='
               r'["\'](?:article:published_time|datePublished)["\']', re.I),
)


@dataclass
class Article:
    status: str
    url: str                   # where the text came from, after redirects
    title: str = ""
    published: str = ""        # as the page states it
    text: str = ""
    note: str = ""             # why it isn't full
    via: str = "download"      # download | browser
    seconds: float = 0.0

    @property
    def readable(self) -> bool:
        return self.status in ("full", "partial")

    def to_dict(self) -> dict:
        return asdict(self)


class NotAllowed(ValueError):
    pass


def _check_address(url: str) -> None:
    """Only public web pages: a redirect must not lead to this Mac or the home network."""
    u = urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise NotAllowed("not a web address")
    try:
        found = {a[4][0] for a in socket.getaddrinfo(u.hostname, None)}
    except OSError as exc:
        raise httpx.ConnectError(f"can't find {u.hostname}") from exc
    if not all(ipaddress.ip_address(a.split("%")[0]).is_global for a in found):
        raise NotAllowed(f"{u.hostname} is not a public address")


def _download(url: str, timeout: float, client=None) -> tuple[int, str, str]:
    """(HTTP status, final address, page). Follows up to 8 redirects, checking each address."""
    own = client is None
    client = client or httpx.Client(timeout=timeout)
    deadline = time.monotonic() + 2 * timeout
    try:
        for _ in range(9):
            _check_address(url)
            sec = (urlsplit(url).hostname or "").endswith("sec.gov")
            headers = {"User-Agent": (env("SEC_CONTACT") or UA) if sec else UA, "Accept": "text/html,*/*;q=0.8",
                       "Accept-Language": "en-US,en;q=0.9"}
            with client.stream("GET", url, headers=headers) as r:
                if r.is_redirect and r.headers.get("location"):
                    url = urljoin(url, r.headers["location"])
                    continue
                kind = r.headers.get("content-type", "text/html")
                if r.status_code < 400 and not re.search(r"html|xml|text|json", kind):
                    raise NotAllowed(f"not a text page ({kind.split(';')[0]})")
                body = b""
                for chunk in r.iter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES or time.monotonic() > deadline:
                        break
                return r.status_code, url, body.decode(r.encoding or "utf-8", "replace")
        raise httpx.TooManyRedirects("too many redirects")
    finally:
        if own:
            client.close()


def _browse(url: str, timeout: float) -> tuple[int, str, str]:
    """The page after its scripts ran, from a headless browser with an empty profile."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_context(accept_downloads=False).new_page()
            page.route("**/*", lambda r: r.abort() if r.request.resource_type in ("image", "media", "font")
                       else r.continue_())
            resp = page.goto(url, wait_until="domcontentloaded", timeout=timeout * 1000)
            if urlsplit(url).hostname == "news.google.com":     # its page sends the reader on to the publisher
                try:
                    page.wait_for_url(lambda u: "google.com" not in (urlsplit(u).hostname or ""),
                                      wait_until="domcontentloaded", timeout=timeout * 1000)
                    resp = None
                except Exception:  # noqa: BLE001
                    log.info("Google News didn't forward %s", url[:80])
            page.wait_for_timeout(1500)
            _check_address(page.url)
            return (resp.status if resp else 200), page.url, page.content()[:MAX_BYTES]
        finally:
            browser.close()


def published(html: str) -> str:
    for rx in PUBLISHED_RE:
        if m := rx.search(html):
            return m[1]
    return ""


def extract(html: str, url: str) -> Article:
    """The article in a page. Status is full, partial or blocked."""
    import trafilatura

    trafilatura_log = logging.getLogger("trafilatura")
    trafilatura_log.setLevel(logging.CRITICAL)      # it reports every page without an article as an error
    d = trafilatura.bare_extraction(html, url=url, with_metadata=True, include_comments=False)
    d = d.as_dict() if hasattr(d, "as_dict") else (d or {})
    text = re.sub(r"\n{2,}", "\n", (d.get("text") or "").strip())
    a = Article("full", url, title=(d.get("title") or "")[:300], published=published(html) or d.get("date") or "",
                text=text[:MAX_CHARS])
    if len(text) < MIN_FULL_CHARS and ROBOT_RE.search(f"{text}\n{a.title}"):
        a.status, a.note, a.text = "blocked", ROBOT_NOTE, ""
    elif len(text) < MIN_CHARS:
        a.status, a.note, a.text = "blocked", "no article text on the page", ""
    elif re.search(r'"isAccessibleForFree"\s*:\s*"?false', html, re.I) or PAYWALL_RE.search(text[-600:]):
        a.status, a.note = "partial", "subscriber-only: this is the free preview"
    elif len(text) < MIN_FULL_CHARS:
        a.status, a.note = "partial", "only a short text is available"
    elif len(text) > MAX_CHARS:
        a.note = "cut to the first part of a long page"
    return a


def _sec_press_release(url: str, timeout: float, client=None) -> str:
    """The text of exhibit 99 (the press release) filed with an 8-K or 6-K, or ""."""
    folder = url.rsplit("/", 1)[0]
    code, _, body = _download(folder + "/index.json", timeout, client)
    if code != 200:
        return ""
    names = [f["name"] for f in json.loads(body)["directory"]["item"]]
    ex = [n for n in names if re.search(r"ex[-_]?(hibit)?[-_]?99", n, re.I) and n.lower().endswith((".htm", ".html", ".txt"))]
    if not ex:
        return ""
    code, final, body = _download(f"{folder}/{sorted(ex)[0]}", timeout, client)
    return extract(body, final).text if code == 200 else ""


def read(url: str, *, timeout: float = 10, browser: bool = True, client=None) -> Article:
    """Read one page. Never raises: a page that can't be read comes back as blocked or failed, with the reason."""
    t0 = time.monotonic()
    host = urlsplit(url or "").hostname or ""
    a = Article("failed", url or "", note="no address")
    if url and host != "news.google.com":               # a plain download of those only gives Google's own page
        try:
            code, final, html = _download(url, timeout, client)
            if code >= 400:
                a = Article("blocked" if code in (401, 402, 403, 429) else "failed", final, note=f"HTTP {code}")
            else:
                a = extract(html, final)
                if host.endswith("sec.gov"):
                    try:
                        release = _sec_press_release(final, timeout, client)
                    except Exception as exc:  # noqa: BLE001
                        release = ""
                        log.info("no press release for %s: %s", final, exc)
                    if release:
                        a.text = f"PRESS RELEASE (exhibit 99):\n{release}\n\nFILING:\n{a.text}"[:MAX_CHARS]
                        a.status, a.note = "full", ""
        except Exception as exc:  # noqa: BLE001
            a = Article("failed", url, note=f"{type(exc).__name__}: {str(exc)[:150]}")
            if isinstance(exc, NotAllowed):
                browser = False
    # A refusal (HTTP 403, a robot check) is the site's answer; the browser is only for pages that need scripts.
    if browser and url and not a.text and a.note != ROBOT_NOTE and not a.note.startswith("HTTP 4"):
        try:
            _check_address(a.url or url)
            code, final, html = _browse(a.url or url, 2 * timeout)
            b = (Article("blocked", final, note=f"HTTP {code}") if code >= 400 else extract(html, final))
            b.via = "browser"
            a = b
        except Exception as exc:  # noqa: BLE001  (playwright missing, timeout)
            a.note = (a.note + "; " if a.note else "") + f"browser: {type(exc).__name__}"
    a.seconds = round(time.monotonic() - t0, 1)
    return a
