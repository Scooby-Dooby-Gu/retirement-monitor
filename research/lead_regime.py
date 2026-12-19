"""Reconstruct the lead trader's risk-on / risk-off stance from public market data.

    python -m research.lead_regime

His stance is hand-labelled from his trades and posts in data/lead/regime_labels.csv (Jun-Dec 2026; data/ is
git-ignored). Market data is in data/breadth/: S&P 500 breadth (RThong/market-breadth-data), FRED VIX, VXV,
BAA10Y and DGS10, and index closes from Yahoo. The script
  1. builds daily features,
  2. shows them on his flip days and averaged over his risk-off vs risk-on days,
  3. searches one- and two-feature threshold rules for the best match with his risk-off days,
  4. tests the rules (and a rule written from his stated process) on the S&P 500 back to 1996:
     risk-on holds the index, risk-off holds cash at zero, switching at the next close.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "data" / "breadth"


def fred(name: str) -> pd.Series:
    s = pd.read_csv(B / f"{name}.csv", parse_dates=["observation_date"], index_col="observation_date")[name]
    return pd.to_numeric(s, errors="coerce")


def features() -> pd.DataFrame:
    px = pd.read_csv(B / "index_closes.csv", index_col=0, parse_dates=True)
    px = px[px.index.notna()].apply(pd.to_numeric, errors="coerce")
    spx = px["^GSPC"].dropna()
    br = pd.read_csv(B / "breadth_sp500.csv", parse_dates=["date"], index_col="date")
    f = pd.DataFrame(index=spx.index)
    f["spx"] = spx
    f["spx_vs_200"] = 100 * (spx / spx.rolling(200).mean() - 1)
    f["spx_vs_50"] = 100 * (spx / spx.rolling(50).mean() - 1)
    f["spx_off_high_20"] = 100 * (spx / spx.rolling(20).max() - 1)
    f["spx_off_high_252"] = 100 * (spx / spx.rolling(252).max() - 1)
    f["spx_ret_20"] = 100 * spx.pct_change(20)
    f["spx_ret_60"] = 100 * spx.pct_change(60)
    f = f.join(br[["pct_above_50dma", "pct_above_200dma"]].rename(columns={"pct_above_50dma": "pct50",
                                                                          "pct_above_200dma": "pct200"}))
    tot = br["new_high_52w"] + br["new_low_52w"]
    f["nhnl_sma10"] = (100 * br["new_high_52w"] / tot).where(tot > 0).rolling(10, min_periods=1).mean()
    f["ad_10"] = 100 * ((br["advancers"] - br["decliners"]) / br["members"]).rolling(10).mean()
    # Narrow market: index near its high while few members are above their 50-day.
    f["narrow"] = f["spx_vs_50"] - (f["pct50"] - 50) / 10
    vix, vxv = fred("VIXCLS"), fred("VXVCLS")
    f["vix"] = vix
    f["vix_vxv"] = vix / vxv
    f["baa10y"] = fred("BAA10Y")
    f["baa10y_chg20"] = f["baa10y"].ffill().diff(20)
    f["dgs10"] = fred("DGS10")
    f["dgs10_chg20"] = f["dgs10"].ffill().diff(20)
    f = f.ffill(limit=3)
    f["ret_next"] = spx.pct_change().shift(-1)
    return f


LABELS = ROOT / "data" / "lead" / "regime_labels.csv"   # private: stays in git-ignored data/


def labels(index: pd.DatetimeIndex) -> pd.Series:
    lab = pd.read_csv(LABELS, parse_dates=["start", "end"])
    s = pd.Series(np.nan, index=index)
    for r in lab.itertuples():
        s[(index >= r.start) & (index <= r.end)] = r.stance
    return s.dropna()


FEATS = ["spx_vs_200", "spx_vs_50", "spx_off_high_20", "spx_off_high_252", "spx_ret_20", "spx_ret_60", "pct50",
         "pct200", "nhnl_sma10", "ad_10", "narrow", "vix", "vix_vxv", "baa10y", "baa10y_chg20", "dgs10",
         "dgs10_chg20"]


def rule_hits(f: pd.DataFrame, rule: tuple) -> pd.Series:
    """rule = ((feat, op, threshold), ...), ANDed. True = risk-off."""
    out = pd.Series(True, index=f.index)
    for feat, op, th in rule:
        out &= (f[feat] < th) if op == "<" else (f[feat] > th)
    return out


def describe(rule: tuple) -> str:
    return " AND ".join(f"{a} {o} {t:.4g}" for a, o, t in rule)


def score(pred: pd.Series, truth: pd.Series) -> dict:
    """Balanced accuracy: the mean of the hit rates on risk-off days and on risk-on days."""
    p, t = pred.reindex(truth.index).fillna(False), truth.astype(bool)
    tpr = (p & t).sum() / max(t.sum(), 1)
    tnr = (~p & ~t).sum() / max((~t).sum(), 1)
    return {"bal_acc": (tpr + tnr) / 2, "off_caught": tpr, "on_kept": tnr}


def search(f: pd.DataFrame, truth: pd.Series, depth: int) -> list[tuple]:
    sub = f.loc[truth.index]
    grids = {c: np.unique(np.nanpercentile(f[c].dropna(), np.arange(5, 96, 5))) for c in FEATS}
    singles = [((c, o, th),) for c in FEATS for o in "<>" for th in grids[c]]
    res = []
    for r in singles:
        res.append((score(rule_hits(sub, r), truth)["bal_acc"], r))
    if depth == 2:
        best_single = sorted(res, key=lambda x: -x[0])[:60]
        for (_, a), (_, b) in itertools.combinations(best_single, 2):
            if a[0][0] == b[0][0]:
                continue
            r = a + b
            res.append((score(rule_hits(sub, r), truth)["bal_acc"], r))
    return sorted(res, key=lambda x: -x[0])


def backtest(f: pd.DataFrame, off: pd.Series, start="1996-06-01") -> dict:
    """Risk-on holds the S&P 500 (price only), risk-off holds cash at 0%; the signal at a close applies from
    the next day."""
    d = f.loc[start:].copy()
    on = ~off.reindex(d.index).fillna(False)
    r = d["ret_next"].fillna(0) * on
    eq, bh = (1 + r).cumprod(), (1 + d["ret_next"].fillna(0)).cumprod()
    yrs = len(d) / 252
    dd = lambda e: (e / e.cummax() - 1).min() * 100   # noqa: E731
    return {"cagr": (eq.iloc[-1] ** (1 / yrs) - 1) * 100, "maxdd": dd(eq), "time_in": on.mean() * 100,
            "switches_per_yr": (on.astype(int).diff().abs().sum()) / yrs,
            "bh_cagr": (bh.iloc[-1] ** (1 / yrs) - 1) * 100, "bh_maxdd": dd(bh)}


def washout(f: pd.DataFrame) -> pd.Series:
    """His 'buy when the crowd capitulates': an inverted vol curve (VIX above VXV) or fewer than 25% of
    members above their 50-day average."""
    return (f["vix_vxv"] > 1.0) | (f["pct50"] < 25)


def froth(f: pd.DataFrame) -> pd.Series:
    """What the market looked like when he went risk-off in July: a strong, broad, extended tape."""
    return (f["spx_vs_200"] > 6) & (f["pct50"] > 60) & (f["nhnl_sma10"] > 75)


def event_study(f: pd.DataFrame, hits: pd.Series, name: str, start="1996-06-01") -> None:
    """S&P 500 return over the next 5/20/60 trading days after the signal's days, vs all days; and the same
    counting only the first day of each cluster (no signal in the 20 days before)."""
    d = f.loc[start:]
    h = hits.reindex(d.index).fillna(False)
    first = h & ~h.shift(1).rolling(20, min_periods=1).max().fillna(0).astype(bool)
    rows = []
    for n in (5, 20, 60):
        fwd = 100 * (d["spx"].shift(-n) / d["spx"] - 1)
        rows.append({"horizon": f"{n}d", "all_days": fwd.mean(), "signal_days": fwd[h].mean(),
                     "first_days": fwd[first].mean(), "pct_up_first": 100 * (fwd[first] > 0).mean(),
                     "pct_up_all": 100 * (fwd > 0).mean()})
    print(f"\n{name}: {int(h.sum())} days ({100 * h.mean():.1f}% of days), {int(first.sum())} separate episodes "
          f"since {start[:4]}; days it fired in Jun-Dec 2026: "
          + ", ".join(str(x.date()) for x in h.loc["2026-06-11":].index[h.loc["2026-06-11":]][:30]))
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def main() -> None:
    pd.set_option("display.width", 220)
    f = features()
    stance = labels(f.index)
    truth = stance <= 0
    print(f"labelled days {len(stance)} ({stance.index[0].date()}..{stance.index[-1].date()}); "
          f"risk-off or neutral {int(truth.sum())}")

    print("\nOn his flip days (the first day of each labelled stance):")
    flips = [d for d in pd.read_csv(LABELS, parse_dates=["start"])["start"] if d in f.index]
    print(f.loc[flips, FEATS].round(2).T.to_string())

    sub = f.loc[stance.index]
    cmp = pd.DataFrame({"risk_off_mean": sub.loc[truth, FEATS].mean(), "risk_on_mean": sub.loc[~truth, FEATS].mean(),
                        "corr_with_stance": sub[FEATS].corrwith(stance)})
    print("\nRisk-off days vs risk-on days (his labels):")
    print(cmp.round(2).to_string())

    best = search(f, truth, depth=2)
    print("\nBest rules for his risk-off days (balanced accuracy over his", len(truth), "labelled days):")
    rows = []
    for _, r in best[:12]:
        bt = backtest(f, rule_hits(f, r))
        s = score(rule_hits(f.loc[truth.index], r), truth)
        rows.append({"rule": describe(r), **{k: round(v, 2) for k, v in s.items()},
                     **{k: round(v, 1) for k, v in bt.items()}})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nbacktest columns: S&P 500 price only from 1996-06, cash earns 0; bh = buy and hold")
    event_study(f, washout(f), "WASHOUT (VIX > VXV or <25% above 50-day): his add-risk setup")
    event_study(f, froth(f), "FROTH (S&P >6% over 200-day, >60% above 50-day, NH/NL SMA >75): his July setup")


if __name__ == "__main__":
    main()
