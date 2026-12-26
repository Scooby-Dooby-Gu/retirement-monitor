"""Own breadth build (retire/breadth_build.py) and the per-date choice between it and the GitHub set."""
import gzip
import json
from datetime import date

import httpx
import numpy as np
import pandas as pd

from retire import breadth, breadth_build as bb


def _frame(days, pct50, complete=None):
    df = pd.DataFrame({"pct_above_50dma": pct50, "new_high_52w": 5, "new_low_52w": 1}, index=pd.DatetimeIndex(days, name="date"))
    if complete is not None:
        df["complete"] = complete
    return df


def test_combine_splices_repo_history_before_our_complete_rows():
    repo = _frame(pd.bdate_range("2024-01-01", periods=10), 10.0)
    ours = _frame(pd.bdate_range("2024-01-04", periods=7), 20.0, [False, False, True, True, True, True, True])
    br, src = breadth.combine(ours, repo)
    first_own = ours.index[2]
    assert (br.loc[br.index < first_own, "pct_above_50dma"] == 10).all()
    assert (br.loc[br.index >= first_own, "pct_above_50dma"] == 20).all()
    assert src == {"breadth_source": "own (Massive)", "breadth_history": f"spliced: repo before {first_own.date()}"}
    assert br.index.is_unique and len(br) == 10


def test_combine_falls_back_to_repo_when_ours_is_behind_or_missing():
    repo = _frame(pd.bdate_range("2024-01-01", periods=10), 10.0)
    ours = _frame(pd.bdate_range("2024-01-01", periods=6), 20.0, True)
    br, src = breadth.combine(ours, repo)
    assert src["breadth_source"] == "repo fallback" and "own build ends" in src["fallback_reason"]
    assert list(br["pct_above_50dma"]) == [20.0] * 6 + [10.0] * 4
    br, src = breadth.combine(None, repo)
    assert br is repo and src["breadth_source"] == "repo fallback"
    br, src = breadth.combine(ours, repo, primary="repo")
    assert br is repo and "primary" in src["fallback_reason"]


def test_days_to_fetch_skips_cached_and_old_empty_days(tmp_path):
    cache = bb.cache_dir(tmp_path)
    cache.mkdir(parents=True)
    (cache / "2026-12-14.csv.gz").write_bytes(b"")
    (cache / "_rowcounts.json").write_text(json.dumps({"2026-12-10": 0, "2026-12-17": 0}))
    days = bb.days_to_fetch(date(2026, 12, 18), tmp_path, history_days=10)
    # weekends skipped; the 14th is cached; the 10th was empty long ago; the 17th was empty but is recent
    assert [str(d) for d in days] == ["2026-12-08", "2026-12-09", "2026-12-11", "2026-12-15", "2026-12-16",
                                      "2026-12-17", "2026-12-18"]


class _Resp:
    def __init__(self, code, body=None):
        self.status_code, self._body, self.headers = code, body or {}, {}

    def json(self):
        return self._body


class _NoWait(bb.RateLimiter):
    def wait(self):
        pass


def test_fetch_days_writes_files_and_stops_on_error(tmp_path):
    answers = {"2026-12-15": _Resp(200, {"results": [{"T": "BRK.B", "o": 1, "h": 1, "l": 1, "c": 1.5, "v": 9}]}),
               "2026-12-16": _Resp(403), "2026-12-17": _Resp(500), "2026-12-18": _Resp(200, {"results": []})}
    calls = []

    def get(url, params, key):
        assert key == "k" and "apiKey" not in params
        calls.append(url[-10:])
        return answers[url[-10:]]

    days = [date(2026, 12, d) for d in (15, 16, 17, 18)]
    out = bb.fetch_days(days, "k", tmp_path, get=get, limiter=_NoWait(), downloaded_on=date(2026, 12, 18))
    assert out["fetched"] == ["2026-12-15"] and out["empty"] == ["2026-12-16"] and "HTTP 500" in out["errors"][0]
    assert calls == ["2026-12-15", "2026-12-16", "2026-12-17"]          # stopped at the error
    rows = pd.read_csv(gzip.open(bb.cache_dir(tmp_path) / "2026-12-15.csv.gz"))
    assert rows.at[0, "ticker"] == "BRK-B"
    assert json.loads((bb.cache_dir(tmp_path) / "_downloaded.json").read_text()) == {"2026-12-15": "2026-12-18"}


def test_splits_follow_the_next_page_with_the_key_in_the_header(tmp_path, monkeypatch):
    """The second page keeps its page marker, and no address holds the key."""
    cache = bb.cache_dir(tmp_path)
    cache.mkdir(parents=True)
    (cache / "_downloaded.json").write_text(json.dumps({"2026-12-15": "2026-12-15"}))
    split = {"ticker": "X", "execution_date": "2026-12-16", "split_from": 1, "split_to": 2}
    sent = []

    def fake(url, **kw):
        sent.append(httpx.Request("GET", url, params=kw["params"], headers=kw["headers"]))
        more = {"next_url": bb.SPLITS + "?cursor=abc"} if len(sent) == 1 else {}
        return httpx.Response(200, json={"results": [split]} | more, request=sent[-1])

    monkeypatch.setattr(httpx, "get", fake)
    assert bb.sync_splits("sekret", date(2026, 12, 18), tmp_path, limiter=_NoWait()) == 2
    assert len(sent) == 2 and sent[1].url.params["cursor"] == "abc"
    assert all("sekret" not in str(r.url) and r.headers["Authorization"] == "Bearer sekret" for r in sent)


def test_network_error_is_reported_not_raised(tmp_path):
    def get(url, params, key):
        raise httpx.ConnectError("down")

    out = bb.fetch_days([date(2026, 12, 15)], "k", tmp_path, get=get, limiter=_NoWait())
    assert out["errors"] and not out["fetched"]


def test_splits_scale_only_files_downloaded_before_the_split():
    idx = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    close = pd.DataFrame({"X": [100.0, 100.0, 50.0], "Y": [10.0, 10.0, 10.0]}, index=idx)
    vol = pd.DataFrame({"X": [1.0, 1.0, 2.0], "Y": [1.0, 1.0, 1.0]}, index=idx)
    got = {"2026-01-05": "2026-01-05", "2026-01-06": "2026-01-10", "2026-01-07": "2026-01-07"}
    n = bb.apply_splits(close, vol, [{"ticker": "X", "execution_date": "2026-01-07", "split_from": 1, "split_to": 2}], got)
    # the 5th was saved before the split: halved; the 6th was saved after it (already adjusted): unchanged
    assert n == 1 and list(close["X"]) == [50.0, 100.0, 50.0] and list(vol["X"]) == [2.0, 1.0, 2.0]


def test_update_fetches_builds_and_waits_for_today(tmp_path):
    days = pd.bdate_range("2026-11-02", "2026-12-18")
    pd.DataFrame({"ticker": ["AAA", "BBB"], "start": ["2000-01-03", "2000-01-03"], "end": ["", ""],
                  "sector": ["x", "y"]}).to_csv(tmp_path / "membership_sp500.csv", index=False)
    pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "pct_above_50dma": 50.0, "new_high_52w": 1,
                  "new_low_52w": 1}).to_csv(tmp_path / "breadth_sp500.csv", index=False)
    rng = np.random.default_rng(0)

    def get(url, params, key):
        d = url[-10:]
        if d == "2026-12-18":
            return _Resp(200, {"results": []})          # today's bars not out yet
        if "splits" in url:
            return _Resp(200, {"results": []})
        return _Resp(200, {"results": [{"T": t, "o": 1, "h": 1, "l": 1, "c": float(10 + rng.random()), "v": 5}
                                       for t in ("AAA", "BBB", "ZZZ")]})

    out = bb.update(today=date(2026, 12, 18), history_days=40, base=tmp_path, get=get, limiter=_NoWait(), key="k")
    assert out["status"] == "partial" and out["waiting_for"] == "2026-12-18"
    assert out["days_fetched"] > 20 and out["rows"] == out["days_fetched"] and "check" in out
    ours = pd.read_csv(tmp_path / "breadth_sp500_ours.csv")
    assert set(ours["members"]) == {2} and not ours["complete"].any()      # warm-up not reached yet
    again = bb.update(today=date(2026, 12, 18), history_days=40, base=tmp_path, get=get, limiter=_NoWait(), key="k")
    assert again["days_fetched"] == 0 and "rows" not in again               # nothing new: no rebuild


def test_update_without_key_uses_repo():
    out = bb.update(today=date(2026, 12, 18), key="")
    assert out["status"] == "ok" and "GitHub" in out["skipped"]


def test_tool_reports_breadth_source(tmp_path):
    repo = pd.DataFrame({"date": pd.bdate_range("2025-01-01", periods=300).strftime("%Y-%m-%d"),
                         "pct_above_50dma": 50.0, "pct_above_200dma": 50.0, "new_high_52w": 5, "new_low_52w": 1,
                         "advancers": 1, "decliners": 1, "members": 500})
    repo.to_csv(tmp_path / "breadth_sp500.csv", index=False)
    ours = repo.iloc[100:].assign(complete=True)
    ours.to_csv(tmp_path / "breadth_sp500_ours.csv", index=False)
    (tmp_path / "own_check.json").write_text(json.dumps({"warning": "differs by 2 points"}))

    class S:
        raw = {"breadth": {"cache_dir": str(tmp_path), "enabled": False}}

    data = breadth.load(S())
    assert data["breadth_source"]["breadth_source"] == "own (Massive)"
    out = breadth.market_regime(data, 0, today=date(2026, 3, 2))
    fresh = out["data_freshness"]
    assert fresh["breadth_source"] == "own (Massive)" and fresh["cross_check_warning"] == "differs by 2 points"
    assert fresh["breadth_history"].startswith("spliced: repo before")
