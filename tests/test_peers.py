"""Peer news: the peer list, Finnhub moves/earnings/headlines, the local model's lines, the brief block and the tool."""
import json
from datetime import date

import pytest

from retire import agent, config, llm, news, peers
from retire.peers import brief_lines as real_brief_lines   # conftest stubs the module attribute in every test


def _settings(**pc):
    raw = {"securities": {"SNDK": {"name": "SanDisk", "benchmark": "SMH"}, "WDC": {"name": "Western Digital"}},
           "market_benchmarks": ["SPY"], "schedule": {"timezone": "America/New_York"},
           "llm": {"base_url": "http://127.0.0.1:9/v1", "model": "none", "timeout_seconds": 1},
           "peers": pc}
    pos = [config.Position("a", "Owner A", "SNDK", 10, 8000), config.Position("a", "Owner A", "WDC", 5, 500)]
    return config.Settings(raw=raw, positions=pos, cash={"a": 0.0})


class FakeFinnhub:
    """Answers the Finnhub endpoints peers.py uses, and counts calls."""
    def __init__(self):
        self.calls = []

    def __call__(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url.rsplit("/", 1)[-1], dict(params)))
        sym = params.get("symbol")
        if url.endswith("/stock/peers"):
            data = ["SNDK", "WDC", "STX", "MU"] if params["grouping"] == "subIndustry" and sym == "SNDK" else []
        elif url.endswith("/quote"):
            data = {"c": 90.0, "dp": {"MU": -8.13, "WDC": -3.2, "STX": -2.5}.get(sym, 0.0), "t": 1797606000}  # Dec 18
        elif url.endswith("/calendar/earnings"):
            data = {"earningsCalendar": [{"date": "2026-12-17", "hour": "amc", "symbol": "MU", "epsActual": 4.78,
                                          "epsEstimate": 3.95, "revenueActual": 13.6e9, "revenueEstimate": 12.9e9,
                                          "quarter": 1, "year": 2027}] if sym == "MU" else []}
        else:
            raise AssertionError(url)
        return _Resp(data)


class _Resp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


def _items(sym, days, as_of=None):
    if sym != "MU":
        return []
    return [news.Item("headline", "Micron beats, guides above estimates on AI memory demand", "Reuters",
                      "2026-12-17T21:10:00+00:00", "u1", "Record data-center revenue."),
            news.Item("headline", "Micron downgraded on margin worries", "Barron's", "2026-12-18T12:00:00+00:00", "u2"),
            news.Item("headline", "Old Micron story", "X", "2026-12-10T12:00:00+00:00", "u3")]


@pytest.fixture
def finnhub(monkeypatch):
    fake = FakeFinnhub()
    monkeypatch.setenv("FINNHUB_API_KEY", "k")
    monkeypatch.setattr(peers.httpx, "get", fake)
    monkeypatch.setattr(peers.news, "finnhub", _items)
    return fake


def test_peer_list_puts_mine_first_drops_self_and_caches(finnhub):
    s = _settings(lists={"SNDK": ["MU", "sndk"]}, max_peers=3)
    assert peers.peer_list(s, "SNDK") == ["MU", "WDC", "STX"]
    assert peers.peer_list(s, "sndk") == ["MU", "WDC", "STX"]
    assert [c[0] for c in finnhub.calls] == ["peers"]                # second lookup came from the cache file
    assert json.loads(peers.CACHE_PATH.read_text())["SNDK"]["peers"] == ["WDC", "STX", "MU"]


def test_peer_list_widens_to_industry_and_survives_finnhub_down(monkeypatch, finnhub):
    s = _settings()
    assert peers.peer_list(s, "ZZZ") == []
    assert [c[1]["grouping"] for c in finnhub.calls] == ["subIndustry", "industry"]
    monkeypatch.setattr(peers.httpx, "get", lambda *a, **k: 1 / 0)
    assert peers.peer_list(_settings(lists={"QQQ1": ["AAA"]}), "QQQ1") == ["AAA"]


def test_describe_earnings():
    e = {"date": "2026-12-17", "hour": "amc", "epsActual": 4.78, "epsEstimate": 3.95,
         "revenueActual": 13.6e9, "revenueEstimate": 12.9e9}
    assert peers.describe_earnings(e, date(2026, 12, 18)) == (
        "reported Dec 17 after the close: EPS $4.78 vs $3.95 expected (beat); revenue $13.60B vs $12.90B expected (beat)")
    assert peers.describe_earnings({"date": "2026-12-18", "hour": "amc"}, date(2026, 12, 18)) == \
        "reports today after the close (no results yet)"
    assert "miss" in peers.describe_earnings({"date": "2026-12-18", "epsActual": 1, "epsEstimate": 2}, date(2026, 12, 18))


def test_prev_trading_day_skips_weekends_and_holidays():
    assert peers.prev_trading_day(date(2026, 12, 21)) == date(2026, 12, 18)   # Monday -> Friday
    assert peers.prev_trading_day(date(2026, 12, 28)) == date(2026, 12, 24)   # Christmas is closed


def test_brief_block_for_sndk_after_micron_earnings(monkeypatch, finnhub):
    s = _settings(lists={"SNDK": ["MU"]}, max_peers=3)
    seen = {}

    def fake_llm(cfg, system, user, schema, check=None, **kw):
        seen["user"], seen["cfg"] = user, cfg
        bad = schema(peers=[peers.PeerLine(ticker="MU", line="Beat by 20%")])
        assert "figure" in check(bad)
        assert "not peers" in check(schema(peers=[peers.PeerLine(ticker="WDC", line="x")]))   # WDC had no headlines
        good = schema(peers=[peers.PeerLine(ticker="MU", line="Beat and guided above on AI demand; one downgrade on margins.")])
        assert check(good) is None
        return good, {}

    monkeypatch.setattr(llm, "structured", fake_llm)
    text = real_brief_lines(s, {"ticker": "SNDK", "date": "2026-12-18"})
    lines = text.splitlines()
    assert lines[0].startswith("Peers of SNDK (today's move, earnings in the last 2 days")
    assert lines[1] == ("- MU: -8.1% today; reported Dec 17 after the close: EPS $4.78 vs $3.95 expected (beat); "
                        "revenue $13.60B vs $12.90B expected (beat); news: Beat and guided above on AI demand; "
                        "one downgrade on margins.")
    assert lines[2] == "- WDC (Western Digital): -3.2% today; you hold it; no news."
    assert lines[3] == "- STX: -2.5% today; no news."
    assert "Old Micron story" not in seen["user"] and "Micron downgraded" in seen["user"]   # since Dec 17 only
    assert seen["cfg"]["timeout_seconds"] == 60


def test_brief_block_without_local_model_or_when_off(monkeypatch, finnhub):
    monkeypatch.setattr(llm, "structured", lambda *a, **k: (_ for _ in ()).throw(llm.LLMError("down")))
    text = real_brief_lines(_settings(lists={"SNDK": ["MU"]}, max_peers=1), {"ticker": "SNDK", "date": "2026-12-18"})
    assert text.splitlines()[1].endswith("; 2 headlines, not condensed.")
    assert real_brief_lines(_settings(enabled=False), {"ticker": "SNDK", "date": "2026-12-18"}) is None


def test_brief_includes_peers_only_live(monkeypatch, tmpdb):
    from retire import briefing
    monkeypatch.setattr(briefing, "_regime", lambda *a: None)
    monkeypatch.setattr(briefing, "_book", lambda *a: None)
    monkeypatch.setattr(briefing, "_same_day", lambda *a: None)
    monkeypatch.setattr(briefing, "_history", lambda *a: None)
    monkeypatch.setattr(peers, "brief_lines", lambda s, c: "Peers of SNDK: ...")
    c = {"ticker": "SNDK", "date": "2026-12-18"}
    assert "Peers of SNDK" in briefing.context_lines(_settings(), c, None, [])
    assert "Peers" not in briefing.context_lines(_settings(), c, None, [], live=False)
    monkeypatch.setattr(peers, "brief_lines", lambda s, c: 1 / 0)       # a failure is left out
    assert briefing.context_lines(_settings(), c, None, []) == "Risk flags: none (an ordinary move alert)"


def test_peer_news_tool(finnhub):
    import pandas as pd
    s = _settings(lists={"SNDK": ["MU"]}, max_peers=2)
    closes = pd.DataFrame({"SNDK": [100.0] * 5, "WDC": [50, 50, 50, 50, 55.0]}, index=pd.bdate_range("2026-12-11", periods=5))
    box = agent.Toolbox(s, closes)
    out, err = box.run("peer_news", {"ticker": "SNDK", "peer": None, "days": 1})
    data = json.loads(out)
    assert not err and [p["ticker"] for p in data["peers"]] == ["MU", "WDC"]
    mu = data["peers"][0]
    assert mu["move"]["pct"] == -8.13 and mu["earnings"][0].startswith("reported Dec 17 after the close")
    assert mu["headlines"][0]["title"].startswith("Micron downgraded")
    # One peer by symbol, and a past alert: news before the alert day, moves from saved closes only.
    box = agent.Toolbox(s, closes, cutoff="2026-12-18")
    n = len(finnhub.calls)
    data = json.loads(box.run("peer_news", {"ticker": "SNDK", "peer": "wdc", "days": 3})[0])
    assert data["peers"][0]["ticker"] == "WDC" and data["peers"][0]["move"]["pct"] == 10.0
    assert "past alert" in data["note"]
    assert not any(c[0] == "quote" for c in finnhub.calls[n:])
    assert json.loads(box.run("peer_news", {"ticker": "ZZZ", "peer": None, "days": 1})[0])["error"]
    assert "peer_news" in {t["name"] for t in agent.TOOLS}
