"""Market data: daily closes from Yahoo Finance (yfinance), Massive (formerly Polygon) as backup when
MASSIVE_API_KEY is set. During market hours, today's price is replaced by Finnhub's real-time quote when
FINNHUB_API_KEY is set (Yahoo's is ~15 minutes late)."""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from datetime import date, timedelta

import httpx
import pandas as pd
import yfinance as yf

from . import db
from .config import env

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------------
# NYSE trading days (regular holidays only; one-off closures such as a national day of mourning
# show up as "stale data" and cost one failure email)
# --------------------------------------------------------------------------------------------

def _easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    return date(year, month, (h + l - 7 * m + 114) % 31 + 1)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th weekday (Mon=0) of a month; n=-1 for the last one."""
    if n > 0:
        d = date(year, month, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    d = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: date) -> date | None:
    """Saturday holidays move to Friday, Sunday ones to Monday. (NYSE skips a Saturday New Year's Day.)"""
    if d.weekday() == 5:
        return None if (d.month, d.day) == (1, 1) else d - timedelta(days=1)
    return d + timedelta(days=1) if d.weekday() == 6 else d


def nyse_holidays(year: int) -> set[date]:
    days = [_observed(date(year, 1, 1)),
            _nth_weekday(year, 1, 0, 3),                      # Martin Luther King Jr. Day
            _nth_weekday(year, 2, 0, 3),                      # Washington's Birthday
            _easter(year) - timedelta(days=2),                # Good Friday
            _nth_weekday(year, 5, 0, -1),                     # Memorial Day
            _observed(date(year, 6, 19)) if year >= 2022 else None,   # Juneteenth
            _observed(date(year, 7, 4)),
            _nth_weekday(year, 9, 0, 1),                      # Labor Day
            _nth_weekday(year, 11, 3, 4),                     # Thanksgiving
            _observed(date(year, 12, 25))]
    return {d for d in days if d}


def nyse_open(d: date) -> bool:
    """True if the NYSE has a regular session on this date."""
    return d.weekday() < 5 and d not in nyse_holidays(d.year)


def _from_yfinance(symbols: list[str], period: str | None = "2y", start: str | None = None) -> pd.DataFrame:
    """Adjusted daily closes, one column per symbol. Give `period` (e.g. "2y") or `start` (YYYY-MM-DD)."""
    kw = {"start": start} if start else {"period": period}
    df = yf.download(symbols, interval="1d", auto_adjust=True, progress=False, threads=True, **kw)
    if df.empty:
        return df
    closes = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]].rename(columns={"Close": symbols[0]})
    closes.index = pd.to_datetime(closes.index).tz_localize(None).normalize()
    return closes


MASSIVE_API = "https://api.massive.com/v2/aggs"
MASSIVE_CALLS_PER_MINUTE = 5        # the free plan's limit
MASSIVE_FILL_DAYS = 14              # saved prices newer than this are topped up a day at a time
_massive_calls: deque[float] = deque()
_massive_lock = threading.Lock()


def massive_request(url: str, params: dict | None, key: str, timeout: float = 60) -> httpx.Response:
    """GET from Massive with the key in a header: a key in the address ends up in error messages and logs.
    Only Massive's own API gets the key (`next_url` comes from a response), and redirects aren't followed.
    For a `next_url` pass params=None, because params would replace its page marker."""
    u = httpx.URL(url)
    if u.scheme != "https" or u.host != httpx.URL(MASSIVE_API).host:
        raise ValueError(f"not Massive's API: {u.scheme}://{u.host}")
    return httpx.get(url, params=params, headers={"Authorization": f"Bearer {key}"}, timeout=timeout,
                     follow_redirects=False)


def _massive_wait() -> None:
    """Block until another call fits in the free plan's 5 calls a minute."""
    with _massive_lock:
        while len(_massive_calls) >= MASSIVE_CALLS_PER_MINUTE:
            wait = 60.5 - (time.monotonic() - _massive_calls[0])
            if wait > 0:
                log.info("Massive rate limit: waiting %.0fs", wait)
                time.sleep(wait)
            _massive_calls.popleft()
        _massive_calls.append(time.monotonic())


def _massive_get(path: str) -> list[dict]:
    """One Massive call (rate-limited; a 429 waits a minute and tries once more). Returns its `results`."""
    key = env("MASSIVE_API_KEY")
    if not key:
        raise RuntimeError("MASSIVE_API_KEY is not set")
    for attempt in range(2):
        _massive_wait()
        resp = massive_request(f"{MASSIVE_API}/{path}", {"adjusted": "true", "sort": "asc", "limit": 50000}, key,
                               timeout=30)
        if resp.status_code == 429 and attempt == 0:     # over the limit anyway (another process): wait once
            time.sleep(61)
            continue
        resp.raise_for_status()
        return resp.json().get("results") or []
    return []


def _ny_date(ms: pd.Series) -> pd.DatetimeIndex:
    """Massive's bar timestamps (ms, UTC) as New York calendar dates."""
    return pd.DatetimeIndex(pd.to_datetime(ms, unit="ms", utc=True).dt.tz_convert("America/New_York")
                            .dt.tz_localize(None).dt.normalize())


def period_start(period: str, today: date | None = None) -> str:
    """yfinance-style period ("2y", "6mo", "5d") as a start date, YYYY-MM-DD."""
    m = re.fullmatch(r"(\d+)(d|wk|mo|y)", period)
    if not m:
        raise ValueError(f"unknown period {period!r}")
    n, unit = int(m.group(1)), m.group(2)
    step = pd.DateOffset(**{{"d": "days", "wk": "weeks", "mo": "months", "y": "years"}[unit]: n})
    return (pd.Timestamp(today or date.today()) - step).strftime("%Y-%m-%d")


def _massive(symbol: str, start: str) -> pd.DataFrame:
    """Massive's daily bars for one US symbol from `start`, indexed by New York date. Split-adjusted only
    (not for dividends, unlike Yahoo's closes). Free plan: 2 years of history, 5 calls a minute."""
    rows = _massive_get(f"ticker/{symbol}/range/1/day/{start}/{date.today().isoformat()}")
    if not rows:
        raise RuntimeError(f"Massive returned no bars for {symbol}")
    df = pd.DataFrame(rows)
    df.index = _ny_date(df["t"])
    return df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})[
        ["open", "high", "low", "close", "volume"]]


def _massive_day(d: date) -> dict[str, float]:
    """{symbol: close} for every US stock and ETF on one date, in one call (Massive's grouped daily bars)."""
    return {r["T"]: float(r["c"]) for r in _massive_get(f"grouped/locale/us/market/stocks/{d.isoformat()}")
            if r.get("T") and r.get("c")}


def _backup(symbols: list[str], period: str, today: date | None = None) -> tuple[dict[str, pd.Series], list[str]]:
    """Prices for symbols Yahoo couldn't give: our saved prices topped up from Massive.

    Saved history that is recent gets the missing days from Massive's grouped call (one call per day for all
    the symbols together); a symbol without it gets its whole history in one call per symbol. Returns
    ({symbol: closes}, symbols whose latest closing price is still missing, i.e. only stale saved prices)."""
    today = today or date.today()
    out: dict[str, pd.Series] = {}
    cached = {s: _from_cache(s) for s in symbols}
    fill = [s for s, c in cached.items()
            if len(c) >= 250 and c.index[-1] >= pd.Timestamp(today - timedelta(days=MASSIVE_FILL_DAYS))]
    for s in [s for s in symbols if s not in fill]:
        try:
            out[s] = _massive(s, period_start(period, today))["close"].rename(s)
        except Exception as exc:  # noqa: BLE001
            log.warning("Massive history failed for %s: %s", s, exc)
    if fill:
        first = min(cached[s].index[-1] for s in fill).date() + timedelta(days=1)
        days = [first + timedelta(days=i) for i in range((today - first).days)]   # up to yesterday
        got: dict[date, dict[str, float]] = {}
        for d in [d for d in days if nyse_open(d)]:
            try:
                got[d] = _massive_day(d)
            except Exception as exc:  # noqa: BLE001
                log.warning("Massive grouped bars failed for %s: %s", d, exc)
        for s in fill:
            new = {pd.Timestamp(d): px[s] for d, px in got.items() if s in px and pd.Timestamp(d) > cached[s].index[-1]}
            out[s] = pd.concat([cached[s], pd.Series(new, dtype=float)]).rename(s) if new else cached[s].rename(s)
    stale = []
    last_day = max((d for d in (today - timedelta(days=i) for i in range(1, 8)) if nyse_open(d)), default=None)
    for s in symbols:
        if s not in out or out[s].dropna().empty:
            if not cached[s].empty:
                out[s] = cached[s].rename(s)
            else:
                out.pop(s, None)
                continue
        if last_day and out[s].dropna().index[-1] < pd.Timestamp(last_day):
            stale.append(s)
    return out, stale


def _from_cache(symbol: str) -> pd.Series:
    with db.connect() as conn:
        rows = conn.execute("SELECT date, close FROM prices WHERE symbol = ? ORDER BY date", (symbol,)).fetchall()
    return pd.Series({pd.Timestamp(r["date"]): r["close"] for r in rows}, dtype=float)


def finnhub_quotes(symbols: list[str], timeout: float = 10) -> dict[str, tuple[pd.Timestamp, float]]:
    """{symbol: (quote time in New York, last price)} from Finnhub's real-time quote. Empty without a key.
    Free tier: 60 calls a minute, so one call per symbol per check is fine for ~40 symbols."""
    key = env("FINNHUB_API_KEY")
    if not key:
        return {}
    from concurrent.futures import ThreadPoolExecutor

    def one(sym):
        try:
            r = httpx.get("https://finnhub.io/api/v1/quote", params={"symbol": sym},
                          headers={"X-Finnhub-Token": key}, timeout=timeout)
            r.raise_for_status()
            q = r.json()
            if q.get("t") and q.get("c"):
                return sym, (pd.Timestamp(q["t"], unit="s", tz="UTC").tz_convert("America/New_York"), float(q["c"]))
        except Exception as exc:  # noqa: BLE001
            log.warning("finnhub quote failed for %s: %s", sym, exc)
        return sym, None

    with ThreadPoolExecutor(max_workers=8) as pool:
        return {s: v for s, v in pool.map(one, symbols) if v}


def overlay_live(closes: pd.DataFrame, quotes: dict[str, tuple[pd.Timestamp, float]],
                 today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Put today's real-time prices into the last row (adding today's row if Yahoo hasn't got one yet).
    Only quotes stamped today (New York) are used, so a weekend or holiday quote never fakes a new day."""
    today = (today or pd.Timestamp.now(tz="America/New_York")).tz_localize(None).normalize() \
        if (today is None or today.tzinfo) else today.normalize()
    fresh = {s: px for s, (t, px) in quotes.items() if t.tz_localize(None).normalize() == today and s in closes.columns}
    if not fresh:
        return closes
    out = closes.copy()
    if today not in out.index:
        # New row: symbols without a fresh quote carry yesterday's close (a 0% day), so a stale move
        # from yesterday can't look like today's.
        out.loc[today] = out.ffill().iloc[-1]
        out = out.sort_index()
    for s, px in fresh.items():
        out.loc[today, s] = px
    return out


def _put(closes: pd.DataFrame, series: pd.Series) -> pd.DataFrame:
    if closes.empty:
        return series.to_frame()
    return closes.drop(columns=[series.name], errors="ignore").join(series, how="outer")


def fetch_closes(symbols: list[str], period: str = "2y") -> pd.DataFrame:
    """Daily closes (split/dividend adjusted). During market hours the last row is today's delayed price.

    Symbols still missing their latest close after every source (only our own stale saved prices) are listed
    in the result's attrs["from_cache"]."""
    closes = _from_yfinance(symbols, period)
    missing = [s for s in symbols if s not in closes.columns or closes[s].dropna().empty]
    # Yahoo occasionally drops a symbol from a batch: retry it alone, then Massive on top of our saved prices.
    still = []
    for sym in missing:
        try:
            series = _from_yfinance([sym], period)[sym].dropna()
        except Exception as exc:  # noqa: BLE001
            log.warning("Yahoo retry failed for %s: %s", sym, exc)
            series = pd.Series(dtype=float)
        if series.empty:
            still.append(sym)
        else:
            closes = _put(closes, series.rename(sym))
    got, from_cache = _backup(still, period) if still else ({}, [])
    for sym in still:
        if sym not in got:
            raise RuntimeError(f"No price data for {sym} from any source")
        closes = _put(closes, got[sym])
    closes = closes.sort_index()
    quotes = finnhub_quotes(list(closes.columns))
    if quotes:
        closes = overlay_live(closes, quotes)

    with db.connect() as conn:
        rows = [
            (sym, d.strftime("%Y-%m-%d"), float(v))
            for sym in closes.columns
            for d, v in closes[sym].dropna().items()
        ]
        db.save_prices(conn, rows)
    closes.attrs["from_cache"] = from_cache
    return closes


def adjusted_closes(symbols: list[str], start: str) -> pd.DataFrame:
    """Split/dividend-adjusted closes from `start`, straight from Yahoo (no cache, no live overlay)."""
    return _from_yfinance(symbols, start=start)


def latest_prices(symbols: list[str]) -> dict[str, float]:
    """The last price for each symbol: Finnhub's real-time quote where there is one, else Yahoo's latest
    unadjusted close. Never raises; a symbol with no price is left out."""
    symbols = sorted(set(symbols))
    if not symbols:
        return {}
    out = {s: px for s, (_t, px) in finnhub_quotes(symbols).items()}
    rest = [s for s in symbols if s not in out]
    if rest:
        try:
            df = yf.download(rest, period="5d", auto_adjust=False, progress=False)["Close"]
            last = df.ffill().iloc[-1]
            if not isinstance(last, pd.Series):   # one symbol: a scalar
                last = pd.Series({rest[0]: last})
            out |= {k: float(v) for k, v in last.items() if v == v}
        except Exception:  # noqa: BLE001
            log.exception("latest price fetch failed for %s", rest)
    return out


# --------------------------------------------------------------------------------------------
# Daily open / high / low / close history (for backtests; stored by analytics.update_prices)
# --------------------------------------------------------------------------------------------

def _ohlc_yfinance(symbols: list[str], start: str) -> dict[str, pd.DataFrame]:
    # auto_adjust=False: real traded open/close prices (what a sell would actually have filled at),
    # plus Adj Close for total-return math.
    df = yf.download(symbols, start=start, interval="1d", auto_adjust=False, progress=False,
                     threads=True, group_by="ticker")
    out = {}
    if df.empty:
        return out
    for sym in symbols:
        try:
            sub = df[sym] if isinstance(df.columns, pd.MultiIndex) else df
        except KeyError:
            continue
        sub = sub.dropna(subset=["Open", "Close"])
        if sub.empty:
            continue
        sub.index = pd.to_datetime(sub.index).tz_localize(None).normalize()
        out[sym] = pd.DataFrame({
            "open": sub["Open"], "high": sub["High"], "low": sub["Low"], "close": sub["Close"],
            "adj_close": sub.get("Adj Close", sub["Close"]), "volume": sub["Volume"],
        })
    return out


def _ohlc_massive(symbol: str, start: str) -> pd.DataFrame:
    df = _massive(symbol, start)
    return df.assign(adj_close=df["close"])[["open", "high", "low", "close", "adj_close", "volume"]]


def fetch_ohlc(symbols: list[str], start: str) -> dict[str, pd.DataFrame]:
    """Daily OHLC from `start`, per symbol: Yahoo first, Massive for any symbol Yahoo didn't return."""
    data = _ohlc_yfinance(symbols, start)
    for sym in [s for s in symbols if s not in data]:
        try:
            log.warning("yfinance had no OHLC for %s; trying Massive", sym)
            data[sym] = _ohlc_massive(sym, start)
        except Exception as exc:  # noqa: BLE001
            log.error("no OHLC for %s from any source: %s", sym, exc)
    return data
