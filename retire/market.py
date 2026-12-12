"""Market data: daily closes from Yahoo Finance (yfinance), Stooq as backup. During market hours, today's
price is replaced by Finnhub's real-time quote when FINNHUB_API_KEY is set (Yahoo's is ~15 minutes late)."""
from __future__ import annotations

import io
import logging

import httpx
import pandas as pd
import yfinance as yf

from . import db
from .config import env

log = logging.getLogger(__name__)


def _from_yfinance(symbols: list[str], period: str) -> pd.DataFrame:
    df = yf.download(symbols, period=period, interval="1d", auto_adjust=True, progress=False, threads=True)
    if df.empty:
        return df
    closes = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]].rename(columns={"Close": symbols[0]})
    closes.index = pd.to_datetime(closes.index).tz_localize(None).normalize()
    return closes


def _from_stooq(symbol: str) -> pd.Series:
    url = f"https://stooq.com/q/d/l/?s={symbol.lower()}.us&i=d"
    resp = httpx.get(url, timeout=20)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), parse_dates=["Date"])
    return df.set_index("Date")["Close"].rename(symbol)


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
