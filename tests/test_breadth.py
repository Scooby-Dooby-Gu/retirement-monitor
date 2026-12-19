"""retire/breadth.py: the turintrader signal legs, the cache refresh, and the agent's market_regime tool."""
import json
import os
import time
from datetime import date

import numpy as np
import pandas as pd

from retire import agent, breadth, config


def _br(pct50, nh=None, nl=None, start="2024-01-02"):
    n = len(pct50)
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"members": 500, "missing": 0, "above_50dma": 0, "above_200dma": 0,
                         "pct_above_50dma": pct50, "pct_above_200dma": pct50,
                         "new_high_52w": nh if nh is not None else [10] * n,
                         "new_low_52w": nl if nl is not None else [10] * n,
                         "advancers": 250, "decliners": 240, "unchanged": 10, "up_volume": 1, "down_volume": 1},
                        index=pd.DatetimeIndex(idx, name="date"))


def test_breadth_leg_flips_at_70():
    nh = [90] * 40 + [10] * 40
    nl = [10] * 40 + [90] * 40
    leg = breadth.breadth_leg(_br([50] * 80, nh, nl))
    assert leg["on"].iloc[:19].isna().all()             # no vote before 20 days
    assert leg["on"].iloc[19] and leg["value"].iloc[19] == 90
    assert not leg["on"].iloc[-1]
    # the 20-day mean crosses 70 when 15 of the last 20 days are 90 and 5 are 10 (= 70): still on
    assert leg["on"].iloc[44] and not leg["on"].iloc[45]


def test_nh_ratio_both_zero_is_50():
    assert breadth.nh_ratio(_br([50] * 3, [0, 5, 0], [0, 0, 5])).tolist() == [50.0, 100.0, 0.0]


def test_credit_leg_on_when_spread_falls():
    idx = pd.bdate_range("2020-01-01", periods=1200)
    spread = pd.Series(np.r_[np.linspace(3, 4, 600), np.linspace(4, 2, 600)], index=idx)   # widening, then falling
    leg = breadth.credit_leg(spread)
    assert leg["on"].iloc[:503].isna().all()
    assert not leg["on"].iloc[590]
    assert leg["on"].iloc[-1]


def test_vix_leg_and_inversion():
    idx = pd.bdate_range("2020-01-01", periods=400)
    vix = pd.Series(15.0, index=idx)
    vxv = pd.Series(np.r_[np.full(350, 17.0), np.full(50, 13.0)], index=idx)   # contango, then inverted
    leg = breadth.vix_leg(vix, vxv)
    assert leg["on"].iloc[:199].isna().all()
    assert leg["on"].iloc[349] and not leg["on"].iloc[-1]
    assert leg["ratio"].iloc[-1] < 1


def test_participation_trend_hysteresis():
    pct = [60] * 10 + [45] * 10 + [30] * 10 + [45] * 10 + [60] * 10
    lt = breadth.participation_trend(pd.Series(pct, index=pd.bdate_range("2024-01-01", periods=50), dtype=float))
    on = lt["on"].tolist()
    assert all(on[:20])                 # 45 is between the bands: stays on
    assert not on[29]                   # below 40: off
    assert not on[39]                   # back to 45: still off
    assert on[-1]                       # above 50: on again
    assert breadth.days_since_flip(lt["on"]) < 10


def test_capitulation_conditions_and_summary():
    br = _br([20.0] * 30)
    idx = br.index
    data = {"breadth": br, "vix": pd.Series(15.0, index=idx), "vxv": pd.Series(17.0, index=idx)}
    out = breadth.market_regime(data, 5, today=idx[-1].date() + pd.Timedelta(days=1))
    w = out["capitulation_signal"]
    assert w["is_capitulation"] and len(w["conditions_met"]) == 1 and "under 25%" in w["conditions_met"][0]
    assert out["risk_appetite_composite"]["indicators"]["credit_spread_momentum"]["state"] is None and len(out["history"]) == 5
    assert "Capitulation signal: yes" in out["summary"]
    data["breadth"] = _br([60.0] * 30)
    data["vxv"] = pd.Series(14.0, index=idx)                       # VIX above VIX3M
    w = breadth.market_regime(data, 0, today=date(2024, 2, 13))["capitulation_signal"]
    assert w["is_capitulation"] and "backwardation" in w["conditions_met"][0]


def test_refresh_uses_fresh_cache_and_keeps_it_on_failure(tmp_path):
    s = config.Settings(raw={"breadth": {"cache_dir": str(tmp_path)}}, positions=[], cash={})
    for name, col in breadth.EXPECT.items():
        (tmp_path / name).write_text(f"date,{col}\n" + "2024-01-02,1\n" * 20)
    calls = []

    def boom(url):
        calls.append(url)
        raise OSError("offline")

    assert set(breadth.refresh(s, fetch=boom).values()) == {"fresh"} and not calls
    old = time.time() - 30 * 3600
    for f in tmp_path.iterdir():
        os.utime(f, (old, old))
    res = breadth.refresh(s, fetch=boom)
    assert set(res.values()) == {"failed"} and len(calls) == 5
    assert (tmp_path / "VIXCLS.csv").read_text().startswith("date,VIXCLS")   # cache kept

    good = lambda url: ("observation_date,BAA10Y,VIXCLS,VXVCLS,pct_above_50dma,ticker\n" + "2024-01-02,1,1,1,1,A\n" * 20).encode()  # noqa: E731
    assert set(breadth.refresh(s, fetch=good).values()) == {"downloaded"}


def test_stale_when_data_is_old():
    br = _br([50.0] * 30, start="2024-01-02")
    out = breadth.market_regime({"breadth": br}, 3, today=date(2024, 6, 3))
    f = out["data_freshness"]
    assert f["data_stale"] and f["trading_days_behind_by_source"]["sp500_breadth"] > 3 and list(out)[-1] == "data_freshness"
    assert out["market_breadth"]["data_as_of"] == br.index[-1].strftime("%Y-%m-%d") and len(out["history"]) == 3
    full = {"breadth": br, "baa": pd.Series(2.0, index=br.index), "vix": pd.Series(15.0, index=br.index),
            "vxv": pd.Series(17.0, index=br.index)}
    fresh = breadth.market_regime(full, 0, today=(br.index[-1] + pd.Timedelta(days=1)).date())
    assert not fresh["data_freshness"]["data_stale"] and "sources_missing" not in fresh["data_freshness"]


def test_tool_never_raises_on_missing_files(tmp_path):
    s = config.Settings(raw={"breadth": {"cache_dir": str(tmp_path / "none"), "enabled": False}}, positions=[], cash={})
    out = json.loads(json.dumps(breadth.market_regime_tool(s, 10), default=str))
    assert out["data_freshness"]["data_stale"] and "data_as_of" in out["data_freshness"]


def test_market_regime_plain_names():
    br = _br([20.0] * 60)
    idx = br.index
    data = {"breadth": br, "vix": pd.Series(15.0, index=idx), "vxv": pd.Series(17.0, index=idx)}
    today = idx[-1].date() + pd.Timedelta(days=1)
    out = breadth.market_regime(data, 0, today=today)
    assert list(out)[0] == "summary" and list(out)[-1] == "data_freshness"
    rv = out["risk_appetite_composite"]
    assert "history" not in out and rv["reading"] == f"{rv['level']} of 3 risk-on" and rv["how_to_read"]
    assert "diffusion index" in rv["what_it_is"]
    assert set(rv["indicators"]) == {"high_low_index", "credit_spread_momentum", "vix_term_structure"}
    for v in rv["indicators"].values():
        assert v["meaning"] and v["rule"]
    pt = out["breadth_participation_regime"]
    assert "name" not in pt
    assert pt["state"] == "risk_off" and pt["meaning"].startswith("Most S&P 500 stocks are below") and pt["off_below"] == 40
    b = out["market_breadth"]["pct_above_50_day_average"]
    assert b["value"] == 20 and "percentile_since_1996" in b and "change_5_days" in b
    assert out["summary"].startswith("Risk-on/risk-off composite: ") and "Breadth participation regime: risk-off" in out["summary"]
    assert out["capitulation_signal"]["what_it_is"] and "context" in out["market_breadth"]["what_it_is"]
    assert "turin" not in json.dumps(out).lower()
    out = breadth.market_regime(data, 5, today=today)
    assert len(out["history"]) == 5
    assert {"risk_appetite_level", "high_low_index", "vix_term_structure", "breadth_participation_regime",
            "pct_above_50_day_average", "new_highs_minus_lows"} <= set(out["history"][-1])


def test_agent_tool_registered_and_cutoff(tmp_path):
    names = [t["name"] for t in agent.TOOLS]
    assert "market_regime" in names and "market_breadth" not in names and "regime_signals" not in names
    t = next(t for t in agent.TOOLS if t["name"] == "market_regime")
    assert t["input_schema"]["required"] == ["lookback_days"]
    br = _br([50.0] * 60, start="2024-01-02")
    br.to_csv(tmp_path / "breadth_sp500.csv")
    s = config.Settings(raw={"breadth": {"cache_dir": str(tmp_path), "enabled": False}, "securities": {}},
                        positions=[], cash={})
    box = agent.Toolbox.__new__(agent.Toolbox)
    box.s, box.cutoff, box.log = s, br.index[40].strftime("%Y-%m-%d"), []
    text, err = box.run("market_regime", {"lookback_days": 3})
    out = json.loads(text)
    assert not err and out["market_breadth"]["data_as_of"] == br.index[39].strftime("%Y-%m-%d")   # nothing from the cutoff day on
    assert out["history"][-1]["date"] == br.index[39].strftime("%Y-%m-%d") and "summary" in out
    assert len(out["history"]) == 3
    assert "250" in t["input_schema"]["properties"]["lookback_days"]["description"]
