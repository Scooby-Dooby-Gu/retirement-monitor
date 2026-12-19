"""Our own S&P 500 breadth from Massive (ex-Polygon) grouped daily bars, checked against
RThong/market-breadth-data (data/breadth/breadth_sp500.csv).

    python -m research.breadth_build download   # cache one file per trading day (5 calls/min on the free plan)
    python -m research.breadth_build build      # compute data/breadth/breadth_sp500_ours.csv
    python -m research.breadth_build compare    # ours vs GitHub, printed

Definitions follow the GitHub README: split-only closes (Massive adjusted=true is split-adjusted, no
dividends), the denominator is members with a bar that day, a ticker with fewer than 50/200 closes counts
as above the average, 52-week high/low compare the close with the previous 251 closes (or what history
there is), and percentages are truncated to 2 decimals. Membership is their point-in-time file.
"""
from __future__ import annotations

import gzip
import io
import json
import math
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from retire.config import env  # noqa: E402
from retire.market import nyse_open  # noqa: E402

BREADTH = ROOT / "data" / "breadth"
CACHE = BREADTH / "massive"
COUNTS = CACHE / "_rowcounts.json"
GROUPED = "https://api.massive.com/v2/aggs/grouped/locale/us/market/stocks/{d}"
CALLS_PER_MINUTE = 5


def membership() -> pd.DataFrame:
    m = pd.read_csv(BREADTH / "membership_sp500.csv", dtype=str)
    m["start"] = pd.to_datetime(m["start"])
    m["end"] = pd.to_datetime(m["end"])            # first day no longer a member; NaT = current
    # 'TICKER-YYYYMM' is a delisted security; it traded as TICKER.
    m["base"] = m["ticker"].str.replace(r"-\d{6}$", "", regex=True)
    return m


def massive_to_file(t: str) -> str:
    """Massive spells share classes BRK.B; the membership file uses Yahoo's BRK-B."""
    return t.replace(".", "-")


# ---------------------------------------------------------------- download

def trading_days(start: date, end: date) -> list[date]:
    d, out = start, []
    while d <= end:
        if nyse_open(d):
            out.append(d)
        d += timedelta(days=1)
    return out


def download(start: date, end: date) -> None:
    load_dotenv(ROOT / ".env")
    key = env("MASSIVE_API_KEY")
    if not key:
        raise SystemExit("MASSIVE_API_KEY is not set in .env")
    CACHE.mkdir(parents=True, exist_ok=True)
    counts = json.loads(COUNTS.read_text()) if COUNTS.exists() else {}
    days = [d for d in trading_days(start, end) if not (CACHE / f"{d}.csv.gz").exists()
            and counts.get(str(d)) != 0]
    print(f"{len(days)} days to fetch, about {math.ceil(len(days) / CALLS_PER_MINUTE)} min", flush=True)
    calls: list[float] = []
    t0 = time.monotonic()
    for i, d in enumerate(days, 1):
        while True:
            calls = [c for c in calls if time.monotonic() - c < 60.5]
            if len(calls) >= CALLS_PER_MINUTE:
                time.sleep(60.5 - (time.monotonic() - calls[0]))
                continue
            calls.append(time.monotonic())
            try:
                r = httpx.get(GROUPED.format(d=d), params={"adjusted": "true", "apiKey": key}, timeout=60)
            except httpx.HTTPError as e:
                print(f"{d} network error {type(e).__name__}; retrying in 30s", flush=True)
                time.sleep(30)
                continue
            if r.status_code == 429:
                wait = float(r.headers.get("Retry-After") or 61)
                print(f"{d} 429; sleeping {wait:.0f}s", flush=True)
                time.sleep(wait)
                continue
            break
        if r.status_code == 403:
            print(f"{d} 403 (outside the plan's history); skipped", flush=True)
            continue
        r.raise_for_status()
        rows = r.json().get("results") or []
        counts[str(d)] = len(rows)
        COUNTS.write_text(json.dumps(counts, indent=0, sort_keys=True))
        if not rows:
            print(f"{d} no rows", flush=True)
            continue
        df = pd.DataFrame(rows)
        df["ticker"] = df["T"].map(massive_to_file)
        # Keep every ticker: members renamed since (MMC -> MRSH) traded under their old ticker.
        df = df[["ticker", "o", "h", "l", "c", "v"]]
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
            gz.write(df.to_csv(index=False).encode())
        (CACHE / f"{d}.csv.gz").write_bytes(buf.getvalue())
        if i % 25 == 0 or i == len(days):
            print(f"{i}/{len(days)} done ({d}, {len(rows)} rows, {len(df)} kept), "
                  f"{(time.monotonic() - t0) / 60:.0f} min", flush=True)


# ---------------------------------------------------------------- build

def load_cache() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide closes and volumes: one row per cached day, one column per ticker."""
    frames = []
    for f in sorted(CACHE.glob("*.csv.gz")):
        df = pd.read_csv(f)
        df["date"] = pd.Timestamp(f.name[:10])
        frames.append(df)
    long = pd.concat(frames, ignore_index=True)
    long = long[long["ticker"].notna()]
    close = long.pivot_table(index="date", columns="ticker", values="c", aggfunc="last").sort_index()
    vol = long.pivot_table(index="date", columns="ticker", values="v", aggfunc="last").sort_index()
    return close, vol


def trunc2(x: float) -> float:
    return math.floor(x * 100 + 1e-9) / 100


def splice_renames(close: pd.DataFrame, vol: pd.DataFrame, m: pd.DataFrame) -> list[str]:
    """The membership file names a renamed company by its current ticker for its whole history; Massive
    has it under the old ticker until the rename. For a member with no bars before its first bar, find the
    ticker that traded the day before ours started, has no bars for the next 5 sessions, covers at least 90% of
    the gap from its own first bar, and closed within 15% of our first close (closest price wins, then
    volume). Its bars fill the gap; repeat for chains (PARA -> PSKY -> SKYD). Changes close and vol in place."""
    done = []
    days = close.index
    for t in sorted(set(m["base"])):
        spells = m[m["base"] == t]
        member_days = days[np.any([(days >= s) & (pd.isna(e) | (days < e))
                                   for s, e in zip(spells["start"], spells["end"])], axis=0)]
        if not len(member_days) or t not in close.columns:
            continue
        chain = []
        first = None
        while True:
            have = close[t].dropna().index
            if not len(have):
                break
            if first is None:
                # Start of the ticker's last unbroken run (gaps under 3 sessions allowed): bars before a longer
                # break may be another security that used the ticker earlier (BNY was a small fund until 2026).
                pos_have = days.get_indexer(have)
                breaks = [i for i in range(1, len(have)) if pos_have[i] - pos_have[i - 1] > 3]
                first = have[breaks[-1]] if breaks else have[0]
            gap = member_days[member_days < first]
            if not len(gap) or first == days[0] or not (member_days >= first).any():
                break
            pos = days.get_loc(first)
            prev_day, after = days[pos - 1], days[pos: pos + 5]
            row = close.loc[prev_day]
            cands = []
            for c in row.index[row.notna()]:
                if c == t or not re.fullmatch(r"[A-Z]+(-[A-Z])?", str(c)) or close.loc[after, c].notna().any():
                    continue
                s = close[c]
                own = gap[gap >= s.first_valid_index()]
                if not len(own) or s.loc[own].notna().mean() < 0.9:
                    continue
                jump = abs(close.at[first, t] / s[prev_day] - 1)
                if jump <= 0.15:
                    cands.append((jump, -(vol.at[prev_day, c] or 0), c, own))
            if not cands:
                break
            _, _, best, own = min(cands, key=lambda x: (round(x[0], 2), x[1]))
            close.loc[own, t] = close.loc[own, best]
            vol.loc[own, t] = vol.loc[own, best]
            close.loc[gap[gap < own[0]], t] = np.nan        # anything older under this ticker isn't this company
            vol.loc[gap[gap < own[0]], t] = np.nan
            chain.append(f"{best} until {first.date()}")
            first = own[0]
        if chain:
            done.append(f"{t} <- " + ", ".join(chain))
    return done


def build() -> pd.DataFrame:
    close, vol = load_cache()
    m = membership()
    m = m[(m["end"].isna()) | (m["end"] > close.index[0])]
    renames = splice_renames(close, vol, m)
    print("renames spliced:", ", ".join(renames) or "none")
    # Each ticker's own history: its non-missing closes in order (a halted day is skipped, not a NaN).
    stats = {}
    for t in close.columns.intersection(m["base"].unique()):
        s = close[t].dropna()
        n = np.arange(1, len(s) + 1)
        ma50, ma200 = s.rolling(50).mean(), s.rolling(200).mean()
        prev = s.shift(1)
        hi = s.shift(1).rolling(251, min_periods=1).max()
        lo = s.shift(1).rolling(251, min_periods=1).min()
        stats[t] = pd.DataFrame({
            "c": s, "prev": prev, "n": n,
            "a50": (s > ma50) | (n < 50), "a200": (s > ma200) | (n < 200),
            "nh": s > hi, "nl": s < lo, "v": vol[t].reindex(s.index),
        })
    rows = []
    for d in close.index:
        mem = m[(m["start"] <= d) & (m["end"].isna() | (m["end"] > d))]
        tick = mem["base"].unique()
        r = dict(date=d.date(), members=0, missing=0, above_50dma=0, above_200dma=0, new_high_52w=0,
                 new_low_52w=0, advancers=0, decliners=0, unchanged=0, up_volume=0, down_volume=0)
        for t in tick:
            st = stats.get(t)
            if st is None or d not in st.index:
                r["missing"] += 1
                continue
            x = st.loc[d]
            r["members"] += 1
            r["above_50dma"] += bool(x["a50"])
            r["above_200dma"] += bool(x["a200"])
            r["new_high_52w"] += bool(x["nh"])
            r["new_low_52w"] += bool(x["nl"])
            if pd.notna(x["prev"]):
                if x["c"] > x["prev"]:
                    r["advancers"] += 1
                    r["up_volume"] += int(x["v"])
                elif x["c"] < x["prev"]:
                    r["decliners"] += 1
                    r["down_volume"] += int(x["v"])
                else:
                    r["unchanged"] += 1
        r["pct_above_50dma"] = trunc2(100 * r["above_50dma"] / r["members"]) if r["members"] else None
        r["pct_above_200dma"] = trunc2(100 * r["above_200dma"] / r["members"]) if r["members"] else None
        rows.append(r)
    cols = ["date", "members", "missing", "above_50dma", "above_200dma", "pct_above_50dma", "pct_above_200dma",
            "new_high_52w", "new_low_52w", "advancers", "decliners", "unchanged", "up_volume", "down_volume"]
    out = pd.DataFrame(rows)[cols]
    out.to_csv(BREADTH / "breadth_sp500_ours.csv", index=False)
    print(f"wrote {len(out)} days to breadth_sp500_ours.csv")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "download"
    if cmd == "download":
        first = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else date.today() - timedelta(days=729)
        download(first, date.today() - timedelta(days=1))
    elif cmd == "build":
        build()
    elif cmd == "compare":
        from research.breadth_compare import compare
        compare()
