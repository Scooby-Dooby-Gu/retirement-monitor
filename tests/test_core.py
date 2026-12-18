import numpy as np
import pandas as pd

from retire import detector, fmt, recap, triage
from retire.news import Item


def _closes(stock_last: float, bench_last: float, n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    b = rng.normal(0, 0.01, n)
    s = 1.2 * b + rng.normal(0, 0.01, n)  # beta 1.2, 1% idiosyncratic vol
    b[-1], s[-1] = bench_last, stock_last
    idx = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame({"XYZ": 100 * np.cumprod(1 + s), "BEN": 100 * np.cumprod(1 + b)}, index=idx)


def _analyze(df):
    return detector.analyze(df, "XYZ", "BEN", z_threshold=2.5, min_abs_move_pct=4.0)


def test_company_specific_drop_is_flagged():
    m = _analyze(_closes(-0.12, 0.0))
    assert m.flagged and m.z < -2.5 and m.raw_pct < -11


def test_sector_wide_drop_is_not_flagged():
    m = _analyze(_closes(-0.06, -0.05))  # stock falls about as much as beta * sector
    assert not m.flagged
    assert abs(m.abnormal_pct) < 2


def test_small_move_is_not_flagged_even_if_unusual():
    m = _analyze(_closes(-0.035, 0.0))  # big z for a calm stock, but under 4%
    assert not m.flagged


def test_big_raw_move_is_flagged_even_with_sector():
    df = _closes(-0.10, -0.08)  # most of the drop is the sector, so z is small
    assert not _analyze(df).flagged
    m = detector.analyze(df, "XYZ", "BEN", z_threshold=2.5, min_abs_move_pct=4.0, big_move_pct=8.0)
    assert m.flagged and m.big_move


def test_big_move_rule_off_or_below_threshold():
    df = _closes(-0.07, -0.06)
    assert not detector.analyze(df, "XYZ", "BEN", z_threshold=2.5, min_abs_move_pct=4.0, big_move_pct=8.0).flagged
    assert not detector.analyze(_closes(-0.10, -0.08), "XYZ", "BEN", z_threshold=2.5,
                                min_abs_move_pct=4.0, big_move_pct=0).flagged


def test_z_alert_is_not_marked_big_move():
    m = detector.analyze(_closes(-0.12, 0.0), "XYZ", "BEN", z_threshold=2.5, min_abs_move_pct=4.0, big_move_pct=8.0)
    assert m.flagged and not m.big_move


def test_triage_check_rejects_bad_output():
    items = [Item("headline", "A", "X", "", "u")]
    check = triage._check(items)
    ok = triage.Triage(catalyst_type="earnings", company_specific=True, confidence="high",
                       headline="Results beat", summary="Quarterly results beat expectations.", source_ids=[0])
    assert check(ok) is None
    assert "do not exist" in check(ok.model_copy(update={"source_ids": [5]}))
    assert "must not contain" in check(ok.model_copy(update={"summary": "Revenue rose 12% to $3.1B."}))
    assert "contradicts" in check(ok.model_copy(update={"catalyst_type": "macro_or_sector"}))


def test_recap_number_guard():
    facts = "Portfolio value: $120,000 -> $125,862 (+$5,862, +4.9% for the month)"
    check = recap._number_check(facts)
    good = recap.Narrative(paragraphs=["The portfolio rose +4.9% to $125,862 over 30 days."], watch_items=[])
    bad = recap.Narrative(paragraphs=["The portfolio rose 5.3% this month."], watch_items=[])
    assert check(good) is None
    assert "5.3" in check(bad)


def test_formatting():
    assert fmt.pct(1.234) == "+1.2%"
    assert fmt.signed_money(-1234.5) == "-$1,234"
    assert fmt.numbers_in("$1,234 and +4.9%") == {"1234", "4.9"}


def test_finnhub_overlay_uses_only_todays_quotes():
    from retire import market
    idx = pd.bdate_range("2026-12-07", periods=4)          # Mon Dec 7 .. Thu Dec 10
    c = pd.DataFrame({"A": [1.0, 2, 3, 4], "B": [5.0, 6, 7, 8]}, index=idx)
    ny = lambda s: pd.Timestamp(s, tz="America/New_York")  # noqa: E731
    o = market.overlay_live(c, {"A": (ny("2026-12-11 10:15"), 9.0)}, today=pd.Timestamp("2026-12-11"))
    assert o.loc["2026-12-11", "A"] == 9.0 and o.loc["2026-12-11", "B"] == 8.0   # B: no quote, flat day
    same_day = market.overlay_live(c, {"A": (ny("2026-12-10 11:00"), 4.5)}, today=pd.Timestamp("2026-12-10"))
    assert same_day.loc["2026-12-10", "A"] == 4.5 and len(same_day) == 4
    assert market.overlay_live(c, {"A": (ny("2026-12-10 16:00"), 9.0)}, today=pd.Timestamp("2026-12-12")).equals(c)
