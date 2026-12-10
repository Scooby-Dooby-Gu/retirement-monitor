"""Market data: free, delayed prices from Yahoo Finance (yfinance), Stooq as backup."""
from __future__ import annotations

import io
import logging

import httpx
import pandas as pd
import yfinance as yf

from . import db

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

    with db.connect() as conn:
        rows = [
            (sym, d.strftime("%Y-%m-%d"), float(v))
            for sym in closes.columns
            for d, v in closes[sym].dropna().items()
        ]
        db.save_prices(conn, rows)
    return closes
