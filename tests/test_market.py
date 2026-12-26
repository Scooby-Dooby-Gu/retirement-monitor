"""market.py: the one place prices come from."""
from collections import deque
from datetime import date

import pandas as pd
import pytest

from retire import db, market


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


def test_fetch_ohlc_falls_back_to_massive(monkeypatch):
    monkeypatch.setattr(market, "_ohlc_yfinance", lambda syms, start: {})
    df = pd.DataFrame({"open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5], "volume": [10]},
                      index=pd.to_datetime(["2026-12-17"]))
    monkeypatch.setattr(market, "_massive", lambda sym, start: df)
    out = market.fetch_ohlc(["AAA"], "2026-12-01")
    assert out["AAA"]["close"].iloc[0] == 1.5 and out["AAA"]["adj_close"].iloc[0] == 1.5


# --- Massive backup -------------------------------------------------------------------------

def _bar(day, close):
    """A Massive bar: its timestamp is midnight New York time, in ms since the epoch (UTC)."""
    t = pd.Timestamp(day).tz_localize("America/New_York").tz_convert("UTC")
    return {"o": close, "h": close, "l": close, "c": close, "v": 1, "t": int(t.value // 10**6)}


def test_massive_bars_are_dated_in_new_york(monkeypatch):
    monkeypatch.setattr(market, "_massive_get", lambda path: [_bar("2026-12-15", 10.0), _bar("2026-12-16", 11.0)])
    df = market._massive("AAA", "2026-12-01")
    assert list(df.index) == list(pd.to_datetime(["2026-12-15", "2026-12-16"]))
    assert list(df["close"]) == [10.0, 11.0]


def test_period_start():
    assert market.period_start("2y", date(2026, 12, 17)) == "2024-12-17"
    assert market.period_start("1mo", date(2026, 12, 17)) == "2026-11-17"


def test_massive_rate_limit_waits_for_the_sixth_call(monkeypatch):
    clock = [1000.0]
    slept = []
    monkeypatch.setattr(market.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(market.time, "sleep", lambda s: (slept.append(s), clock.__setitem__(0, clock[0] + s)))
    monkeypatch.setattr(market, "_massive_calls", deque())
    for _ in range(5):
        market._massive_wait()
    assert slept == []
    market._massive_wait()
    assert len(slept) == 1 and 60 <= slept[0] <= 61


def _save(rows):
    with db.connect() as conn:
        db.save_prices(conn, rows)


def test_backup_tops_up_saved_prices_with_one_grouped_call_per_day(monkeypatch):
    # 260 saved closes ending Fri 2026-12-11; Yahoo has nothing; today is Thu 2026-12-17.
    days = pd.bdate_range(end="2026-12-11", periods=260)
    _save([(s, d.strftime("%Y-%m-%d"), 100.0) for s in ("AAA", "BBB") for d in days])
    asked = []

    def grouped(d):
        asked.append(d)
        return {"AAA": 101.0, "BBB": 51.0, "ZZZ": 1.0}

    monkeypatch.setattr(market, "_massive_day", grouped)
    monkeypatch.setattr(market, "_massive", lambda *a: pytest.fail("no per-symbol call needed"))
    out, stale = market._backup(["AAA", "BBB"], "2y", today=date(2026, 12, 17))
    assert asked == [date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16)]   # shared by both symbols
    assert out["AAA"].index[-1] == pd.Timestamp("2026-12-16") and out["AAA"].iloc[-1] == 101.0
    assert len(out["BBB"]) == 263 and stale == []


def test_backup_uses_one_history_call_without_recent_saved_prices(monkeypatch):
    bars = pd.DataFrame({"close": [5.0, 6.0]}, index=pd.to_datetime(["2026-12-15", "2026-12-16"]))
    calls = []
    monkeypatch.setattr(market, "_massive", lambda sym, start: (calls.append((sym, start)), bars)[1])
    monkeypatch.setattr(market, "_massive_day", lambda d: pytest.fail("nothing saved to top up"))
    out, stale = market._backup(["NEW"], "2y", today=date(2026, 12, 17))
    assert calls == [("NEW", "2024-12-17")] and out["NEW"].iloc[-1] == 6.0 and stale == []


def test_backup_flags_symbols_left_with_old_saved_prices(monkeypatch):
    days = pd.bdate_range(end="2026-12-11", periods=260)
    _save([("AAA", d.strftime("%Y-%m-%d"), 100.0) for d in days])

    def down(*a):
        raise RuntimeError("Massive is down")

    monkeypatch.setattr(market, "_massive_day", down)
    monkeypatch.setattr(market, "_massive", down)
    out, stale = market._backup(["AAA", "GONE"], "2y", today=date(2026, 12, 17))
    assert out["AAA"].index[-1] == pd.Timestamp("2026-12-11")    # the saved prices, as they were
    assert stale == ["AAA"] and "GONE" not in out


def test_fetch_closes_marks_stale_symbols_and_raises_when_none_at_all(monkeypatch):
    idx = pd.to_datetime(["2026-12-15", "2026-12-16"])
    monkeypatch.setattr(market, "_from_yfinance", lambda syms, period=None, start=None:
                        pd.DataFrame({"AAA": [1.0, 2.0]}, index=idx) if len(syms) > 1 else pd.DataFrame())
    monkeypatch.setattr(market, "finnhub_quotes", lambda syms: {})
    monkeypatch.setattr(market, "_backup", lambda syms, period: ({"BBB": pd.Series([3.0], index=idx[:1], name="BBB")},
                                                                 ["BBB"]))
    out = market.fetch_closes(["AAA", "BBB"])
    assert out.attrs["from_cache"] == ["BBB"] and out.loc["2026-12-15", "BBB"] == 3.0
    monkeypatch.setattr(market, "_backup", lambda syms, period: ({}, []))
    with pytest.raises(RuntimeError, match="No price data for BBB"):
        market.fetch_closes(["AAA", "BBB"])


def test_massive_key_is_in_the_header_and_not_in_the_address_or_the_error(monkeypatch):
    import httpx
    sent = []

    def fake(url, **kw):
        assert kw["follow_redirects"] is False
        sent.append(httpx.Request("GET", url, params=kw["params"], headers=kw["headers"]))
        return httpx.Response(401, request=sent[-1])

    monkeypatch.setenv("MASSIVE_API_KEY", "sekret")
    monkeypatch.setattr(market, "_massive_wait", lambda: None)
    monkeypatch.setattr(httpx, "get", fake)
    with pytest.raises(httpx.HTTPStatusError) as err:
        market._massive_get("ticker/AAA/range/1/day/2026-12-01/2026-12-02")
    assert "sekret" not in str(err.value) and "sekret" not in str(sent[0].url)
    assert sent[0].headers["Authorization"] == "Bearer sekret"


@pytest.mark.parametrize("url", ["https://example.com/v2/aggs", "http://api.massive.com/v2/aggs",
                                 "https://api.massive.com.example.com/v2/aggs"])
def test_massive_key_goes_to_no_other_host(monkeypatch, url):
    import httpx
    monkeypatch.setattr(httpx, "get", lambda *a, **k: pytest.fail("request sent"))
    with pytest.raises(ValueError, match="not Massive's API"):
        market.massive_request(url, None, "sekret")
