"""Compare data/breadth/breadth_sp500_ours.csv (Massive) with the GitHub set breadth_sp500.csv."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BREADTH = ROOT / "data" / "breadth"
COLS = ["members", "missing", "above_50dma", "above_200dma", "pct_above_50dma", "pct_above_200dma",
        "new_high_52w", "new_low_52w", "advancers", "decliners", "unchanged", "up_volume", "down_volume"]
# Trading days of our own history a column needs before it is comparable.
WARMUP = {"above_50dma": 50, "pct_above_50dma": 50, "above_200dma": 200, "pct_above_200dma": 200,
          "new_high_52w": 252, "new_low_52w": 252}


def nhnl_signal(df: pd.DataFrame) -> pd.Series:
    """10-day SMA of NH/(NH+NL)*100 (days with neither left out of the average); True when above 75."""
    total = df["new_high_52w"] + df["new_low_52w"]
    ratio = (100 * df["new_high_52w"] / total).where(total > 0)
    sma = ratio.rolling(10, min_periods=1).mean()
    return sma > 75, sma


def diagnose(day: pd.Timestamp, close: pd.DataFrame, members: set[str]) -> str:
    """Likely reasons for a gap on one day: big one-day jumps (unadjusted split) or members with no bar."""
    i = close.index.get_loc(day)
    if i == 0:
        return ""
    chg = (close.iloc[i] / close.iloc[: i].ffill().iloc[-1] - 1).dropna()
    chg = chg[chg.index.isin(members)]
    jumps = chg[chg.abs() > 0.35].sort_values()
    parts = [f"{t} {v:+.0%}" for t, v in jumps.items()]
    no_bar = sorted(t for t in members if t not in close.columns or pd.isna(close.at[day, t]))
    if parts:
        parts = ["jumps: " + ", ".join(parts[:6])]
    if no_bar:
        parts.append("no bar: " + ", ".join(no_bar[:8]) + (" …" if len(no_bar) > 8 else ""))
    return "; ".join(parts)


def compare() -> None:
    from research.breadth_build import load_cache, membership

    ours = pd.read_csv(BREADTH / "breadth_sp500_ours.csv", parse_dates=["date"]).set_index("date")
    gh = pd.read_csv(BREADTH / "breadth_sp500.csv", parse_dates=["date"]).set_index("date")
    both = ours.index.intersection(gh.index)
    only_ours = ours.index.difference(gh.index)
    only_gh = gh.index[(gh.index >= ours.index[0]) & (gh.index <= ours.index[-1])].difference(ours.index)
    print(f"ours {ours.index[0].date()}..{ours.index[-1].date()} ({len(ours)} days); overlap {len(both)};"
          f" only ours {[d.date() for d in only_ours]}; only GitHub {[d.date() for d in only_gh]}")
    pos = pd.Series(np.arange(len(ours)), index=ours.index)

    rows = []
    for c in COLS:
        warm = WARMUP.get(c, 1)
        days = [d for d in both if pos[d] >= warm]
        a, b = ours.loc[days, c].astype(float), gh.loc[days, c].astype(float)
        d = (a - b).abs()
        tol = 0.01 * b.abs() if "volume" in c else (0.25 if c.startswith("pct") else 1)
        rows.append(dict(column=c, days=len(days), from_=days[0].date() if days else None,
                         mean_abs_diff=round(d.mean(), 2), mean_github=round(b.mean(), 2),
                         corr=round(a.corr(b), 4), identical_pct=round(100 * (d < 1e-9).mean(), 1),
                         within_tol_pct=round(100 * (d <= tol).mean(), 1),
                         tol="1%" if "volume" in c else str(tol)))
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\ntolerance: 1 stock for counts, 0.25 pt for percentages, 1% for volumes")
    print(table.to_string(index=False))

    warm_days = [d for d in both if pos[d] >= 252]
    s_o, sma_o = nhnl_signal(ours.loc[warm_days])
    s_g, sma_g = nhnl_signal(gh.loc[warm_days])
    s_o, s_g = s_o.iloc[10:], s_g.iloc[10:]
    print(f"\nNH/NL 10-day SMA > 75: agree on {100 * (s_o == s_g).mean():.1f}% of {len(s_o)} days "
          f"(ours above on {s_o.sum()}, GitHub on {s_g.sum()}); mean abs SMA diff "
          f"{(sma_o - sma_g).iloc[10:].abs().mean():.2f}")
    flips = s_o.index[s_o != s_g]
    if len(flips):
        print("  days they disagree:", ", ".join(str(d.date()) for d in flips))

    close, _ = load_cache()
    m = membership()
    for c, warm in [("advancers", 1), ("decliners", 1), ("new_high_52w", 252), ("new_low_52w", 252),
                    ("above_200dma", 200)]:
        days = [d for d in both if pos[d] >= warm]
        diff = (ours.loc[days, c] - gh.loc[days, c])
        worst = diff.abs().sort_values(ascending=False).head(10)
        print(f"\nworst 10 days for {c}:")
        for d in worst.index:
            mem = set(m[(m["start"] <= d) & (m["end"].isna() | (m["end"] > d))]["base"])
            print(f"  {d.date()} ours {ours.at[d, c]} github {gh.at[d, c]} ({diff[d]:+d}); members "
                  f"{ours.at[d, 'members']}/{gh.at[d, 'members']}  {diagnose(d, close, mem)}")
