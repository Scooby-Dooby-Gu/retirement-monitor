"""Market data: daily closes from Yahoo Finance (yfinance), Stooq as backup. During market hours, today's
price is replaced by Finnhub's real-time quote when FINNHUB_API_KEY is set (Yahoo's is ~15 minutes late)."""
from __future__ import annotations

import io
import logging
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


def _stooq(symbol: str, start: str | None = None) -> pd.DataFrame:
    """Stooq's daily CSV for a US symbol (unadjusted), indexed by date."""
    url = f"https://stooq.com/q/d/l/?s={symbol.lower()}.us&i=d" + (f"&d1={start.replace('-', '')}" if start else "")
    resp = httpx.get(url, timeout=20)
    resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text), parse_dates=["Date"]).set_index("Date")


def _from_stooq(symbol: str) -> pd.Series:
    return _stooq(symbol)["Close"].rename(symbol)


def _from_cache(symbol: str) -> pd.Series:
    log.warning("using cached prices for %s (may be stale)", symbol)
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
            r = httpx.get("https://finnhub.io/api/v1/quote", params={"symbol": sym, "token": key}, timeout=timeout)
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


def fetch_closes(symbols: list[str], period: str = "2y") -> pd.DataFrame:
    """Daily closes (split/dividend adjusted). During market hours the last row is today's delayed price."""
    closes = _from_yfinance(symbols, period)
    missing = [s for s in symbols if s not in closes.columns or closes[s].dropna().empty]
    # Yahoo occasionally drops a symbol from a batch; retry it alone, then Stooq, then our own cache.
    for sym in missing:
        series = None
        for source in (lambda: _from_yfinance([sym], period)[sym], lambda: _from_stooq(sym), lambda: _from_cache(sym)):
            try:
                s = source().dropna()
                if not s.empty:
                    series = s.rename(sym)
                    break
            except Exception as exc:  # noqa: BLE001
                log.warning("price source failed for %s: %s", sym, exc)
        if series is None:
            raise RuntimeError(f"No price data for {sym} from any source")
        closes = closes.drop(columns=[sym], errors="ignore").join(series, how="outer") if not closes.empty else series.to_frame()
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


def _ohlc_stooq(symbol: str, start: str) -> pd.DataFrame:
    df = _stooq(symbol, start)
    return pd.DataFrame({"open": df["Open"], "high": df["High"], "low": df["Low"], "close": df["Close"],
                         "adj_close": df["Close"], "volume": df.get("Volume", 0)})


def fetch_ohlc(symbols: list[str], start: str) -> dict[str, pd.DataFrame]:
    """Daily OHLC from `start`, per symbol: Yahoo first, Stooq for any symbol Yahoo didn't return."""
    data = _ohlc_yfinance(symbols, start)
    for sym in [s for s in symbols if s not in data]:
        try:
            log.warning("yfinance had no OHLC for %s; trying Stooq", sym)
            data[sym] = _ohlc_stooq(sym, start)
        except Exception as exc:  # noqa: BLE001
            log.error("no OHLC for %s from any source: %s", sym, exc)
    return data
