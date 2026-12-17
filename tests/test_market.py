"""market.py: the one place prices come from."""
import pandas as pd

from retire import market


def test_latest_prices_prefers_finnhub_then_yahoo(monkeypatch):
    now = pd.Timestamp.now(tz="America/New_York")
    monkeypatch.setattr(market, "finnhub_quotes", lambda syms: {"AAA": (now, 101.0)})
    asked = {}

    def fake_download(syms, **kw):
        asked["syms"] = syms
        idx = pd.to_datetime(["2026-12-16", "2026-12-17"])
        return pd.concat({"Close": pd.DataFrame({"BBB": [20.0, None]}, index=idx)}, axis=1)

    monkeypatch.setattr(market.yf, "download", fake_download)
    assert market.latest_prices(["BBB", "AAA", "AAA"]) == {"AAA": 101.0, "BBB": 20.0}
    assert asked["syms"] == ["BBB"]          # only what Finnhub didn't price goes to Yahoo
    assert market.latest_prices([]) == {}


def test_latest_prices_never_raises(monkeypatch):
    monkeypatch.setattr(market, "finnhub_quotes", lambda syms: {})

    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(market.yf, "download", boom)
    assert market.latest_prices(["AAA"]) == {}


def test_fetch_ohlc_falls_back_to_stooq(monkeypatch):
    monkeypatch.setattr(market, "_ohlc_yfinance", lambda syms, start: {})
    df = pd.DataFrame({"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5], "Volume": [10]},
                      index=pd.to_datetime(["2026-12-17"]))
    monkeypatch.setattr(market, "_stooq", lambda sym, start=None: df)
    out = market.fetch_ohlc(["AAA"], "2026-12-01")
    assert out["AAA"]["close"].iloc[0] == 1.5 and out["AAA"]["adj_close"].iloc[0] == 1.5
