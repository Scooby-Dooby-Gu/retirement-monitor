"""Our own S&P 500 breadth, built nightly from Massive (ex-Polygon) grouped daily bars.

market_regime uses this series by default and the GitHub set (RThong/market-breadth-data, CC BY 4.0) as the
backup and for dates before our history is warmed up (retire/breadth.py, `combine`).

Definitions follow the GitHub set so the two can be spliced: split-only closes, the denominator is members with
a bar that day, a ticker with fewer than 50/200 closes counts as above the average, a 52-week high/low compares
the close with the previous 251 closes, percentages are truncated to 2 decimals. Point-in-time membership still
comes from the GitHub set's membership file (data/breadth/membership_sp500.csv).

Files in data/breadth/massive/ (git-ignored): one csv.gz per trading day with every US ticker's bar, as
downloaded (split-adjusted as of the download day); _rowcounts.json, rows per day; _downloaded.json, the day each
file was downloaded; _splits.json, splits from Massive's reference endpoint. A split that took effect after a
file was downloaded is applied to that file's prices when loading, so old files never need rewriting.

Writes data/breadth/breadth_sp500_ours.csv (column `complete` marks rows past the 252-session warm-up with few
missing members) and data/breadth/own_check.json (the nightly comparison with the GitHub set).
"""
from __future__ import annotations

import gzip
import io
import json
import logging
import math
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

import httpx
import numpy as np
import pandas as pd

from .config import DATA_DIR, env
from .market import massive_request, nyse_open

log = logging.getLogger(__name__)

BREADTH = DATA_DIR / "breadth"
GROUPED = "https://api.massive.com/v2/aggs/grouped/locale/us/market/stocks/{d}"
SPLITS = "https://api.massive.com/v3/reference/splits"
CALLS_PER_MINUTE = 5
HISTORY_DAYS = 729          # the free plan serves about two years
WARMUP = 252                # sessions of our own history before a row matches the GitHub definitions
MAX_MISSING = 10            # more members without a bar than this and the row is not used
EMPTY_FINAL_AFTER = 3       # an empty day older than this many sessions is recorded as empty for good
CHECK_DAYS = 20             # latest overlapping days compared with the GitHub set each night
CHECK_PCT50 = 1.0           # warn when % above the 50-day differs by more than this
COLS = ["date", "members", "missing", "above_50dma", "above_200dma", "pct_above_50dma", "pct_above_200dma",
        "new_high_52w", "new_low_52w", "advancers", "decliners", "unchanged", "up_volume", "down_volume"]


def folder(base: Path | None = None) -> Path:
    return Path(base or BREADTH)


def cache_dir(base: Path | None = None) -> Path:
    return folder(base) / "massive"


def _json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _write(path: Path, data: bytes | str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode())
    tmp.replace(path)


def membership(base: Path | None = None) -> pd.DataFrame:
    m = pd.read_csv(folder(base) / "membership_sp500.csv", dtype=str)
    m["start"] = pd.to_datetime(m["start"])
    m["end"] = pd.to_datetime(m["end"])            # first day no longer a member; NaT = current
    # 'TICKER-YYYYMM' is a delisted security; it traded as TICKER.
    m["base"] = m["ticker"].str.replace(r"-\d{6}$", "", regex=True)
    return m


def massive_to_file(t: str) -> str:
    """Massive spells share classes BRK.B; the membership file uses Yahoo's BRK-B."""
    return t.replace(".", "-")


def trading_days(start: date, end: date) -> list[date]:
    d, out = start, []
    while d <= end:
        if nyse_open(d):
            out.append(d)
        d += timedelta(days=1)
    return out


# ---------------------------------------------------------------------------------------------- download

class RateLimiter:
    def __init__(self, per_minute: int = CALLS_PER_MINUTE, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.per_minute, self.sleep, self.clock, self.calls = per_minute, sleep, clock, []

    def wait(self) -> None:
        while True:
            self.calls = [c for c in self.calls if self.clock() - c < 60.5]
            if len(self.calls) < self.per_minute:
                self.calls.append(self.clock())
                return
            self.sleep(60.5 - (self.clock() - self.calls[0]))


def _http_get(url: str, params: dict | None, key: str) -> httpx.Response:
    return massive_request(url, params, key)


def days_to_fetch(today: date, base: Path | None = None, history_days: int = HISTORY_DAYS) -> list[date]:
    """Trading days from `history_days` ago to the last session that has closed by `today`, without a file.
    Today counts only once its close has passed (the caller runs after 17:00 Eastern); a day recorded as empty
    stays skipped only once it is older than a few sessions (Massive may publish a day late)."""
    cache = cache_dir(base)
    counts = _json(cache / "_rowcounts.json", {})
    days = trading_days(today - timedelta(days=history_days), today)
    recent = set(days[-EMPTY_FINAL_AFTER:])
    return [d for d in days if not (cache / f"{d}.csv.gz").exists()
            and not (counts.get(str(d)) == 0 and d not in recent)]


def fetch_days(days: list[date], key: str, base: Path | None = None, *, get=_http_get,
               limiter: RateLimiter | None = None, downloaded_on: date | None = None) -> dict:
    """Download each day's grouped bars. Returns {"fetched": [...], "empty": [...], "errors": [...]}.
    Stops at the first error other than 'outside the plan' (403), so a down service costs one call."""
    cache = cache_dir(base)
    cache.mkdir(parents=True, exist_ok=True)
    limiter = limiter or RateLimiter()
    counts = _json(cache / "_rowcounts.json", {})
    got = _json(cache / "_downloaded.json", {})
    on = str(downloaded_on or date.today())
    out = {"fetched": [], "empty": [], "errors": []}
    for d in days:
        for attempt in range(3):
            limiter.wait()
            try:
                r = get(GROUPED.format(d=d), {"adjusted": "true"}, key)
            except httpx.HTTPError as e:
                r = None
                err = f"{d}: network error {type(e).__name__}"
                continue
            if r.status_code == 429:
                limiter.sleep(float(r.headers.get("Retry-After") or 61))
                continue
            break
        if r is None:
            out["errors"].append(err)
            break
        if r.status_code == 403:          # before the plan's history
            counts[str(d)] = 0
            out["empty"].append(str(d))
            continue
        if r.status_code != 200:
            out["errors"].append(f"{d}: HTTP {r.status_code}")
            break
        rows = r.json().get("results") or []
        counts[str(d)] = len(rows)
        if not rows:
            out["empty"].append(str(d))
            continue
        df = pd.DataFrame(rows)
        df["ticker"] = df["T"].map(massive_to_file)
        # Keep every ticker: members renamed since (MMC -> MRSH) traded under their old ticker.
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
            gz.write(df[["ticker", "o", "h", "l", "c", "v"]].to_csv(index=False).encode())
        _write(cache / f"{d}.csv.gz", buf.getvalue())
        got[str(d)] = on
        out["fetched"].append(str(d))
    _write(cache / "_rowcounts.json", json.dumps(counts, indent=0, sort_keys=True))
    _write(cache / "_downloaded.json", json.dumps(got, indent=0, sort_keys=True))
    return out


def downloaded_on(base: Path | None = None) -> dict[str, str]:
    """Download day of each cached file: the record, else the file's modification day."""
    cache = cache_dir(base)
    got = _json(cache / "_downloaded.json", {})
    for f in cache.glob("*.csv.gz"):
        got.setdefault(f.name[:10], datetime.fromtimestamp(f.stat().st_mtime).date().isoformat())
    return got


def sync_splits(key: str, today: date, base: Path | None = None, *, get=_http_get,
                limiter: RateLimiter | None = None) -> int:
    """Store every split that took effect between the earliest download and today (all tickers)."""
    cache = cache_dir(base)
    got = downloaded_on(base)
    if not got:
        return 0
    limiter = limiter or RateLimiter()
    url, params, rows = SPLITS, {"execution_date.gte": min(got.values()), "execution_date.lte": str(today),
                                 "limit": 1000}, []
    while url:
        limiter.wait()
        r = get(url, params, key)
        if r.status_code != 200:
            raise RuntimeError(f"splits: HTTP {r.status_code}")
        j = r.json()
        rows += [{k: x[k] for k in ("ticker", "execution_date", "split_from", "split_to")}
                 for x in j.get("results") or []]
        url, params = j.get("next_url"), None       # next_url already has everything but the key
    _write(cache / "_splits.json", json.dumps(rows, indent=0))
    return len(rows)


# ---------------------------------------------------------------------------------------------- build

def load_cache(base: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide closes and volumes, one row per cached day, with later splits applied."""
    cache = cache_dir(base)
    frames = []
    for f in sorted(cache.glob("*.csv.gz")):
        df = pd.read_csv(f)
        df["date"] = pd.Timestamp(f.name[:10])
        frames.append(df)
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    long = pd.concat(frames, ignore_index=True)
    long = long[long["ticker"].notna()]
    close = long.pivot_table(index="date", columns="ticker", values="c", aggfunc="last").sort_index()
    vol = long.pivot_table(index="date", columns="ticker", values="v", aggfunc="last").sort_index()
    apply_splits(close, vol, _json(cache / "_splits.json", []), downloaded_on(base))
    return close, vol


def apply_splits(close: pd.DataFrame, vol: pd.DataFrame, splits: list[dict], got: dict[str, str]) -> int:
    """A file downloaded before a split's execution day holds pre-split prices for days before it: scale them
    (2-for-1: split_from 1, split_to 2, prices halve). In place; returns how many splits touched the data."""
    n = 0
    dl = pd.Series({pd.Timestamp(k): pd.Timestamp(v) for k, v in got.items()})
    for s in splits:
        t = massive_to_file(s["ticker"])
        if t not in close.columns or not s.get("split_from") or not s.get("split_to"):
            continue
        ex = pd.Timestamp(s["execution_date"])
        rows = [d for d in close.index if d < ex and dl.get(d, ex) < ex]
        if not rows:
            continue
        f = s["split_from"] / s["split_to"]
        close.loc[rows, t] = close.loc[rows, t] * f
        vol.loc[rows, t] = vol.loc[rows, t] / f
        n += 1
    return n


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


def compute(close: pd.DataFrame, vol: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """GitHub-style breadth columns for every day in `close`, plus `complete`."""
    m = m[(m["end"].isna()) | (m["end"] > close.index[0])]
    stats = {}
    for t in close.columns.intersection(m["base"].unique()):
        s = close[t].dropna()
        n = np.arange(1, len(s) + 1)
        ma50, ma200 = s.rolling(50).mean(), s.rolling(200).mean()
        hi = s.shift(1).rolling(251, min_periods=1).max()
        lo = s.shift(1).rolling(251, min_periods=1).min()
        stats[t] = pd.DataFrame({"c": s, "prev": s.shift(1), "a50": (s > ma50) | (n < 50),
                                 "a200": (s > ma200) | (n < 200), "nh": s > hi, "nl": s < lo,
                                 "v": vol[t].reindex(s.index)})
    rows = []
    for i, d in enumerate(close.index):
        mem = m[(m["start"] <= d) & (m["end"].isna() | (m["end"] > d))]
        r = dict(date=d.date(), members=0, missing=0, above_50dma=0, above_200dma=0, new_high_52w=0,
                 new_low_52w=0, advancers=0, decliners=0, unchanged=0, up_volume=0, down_volume=0)
        for t in mem["base"].unique():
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
                    r["up_volume"] += int(x["v"] or 0)
                elif x["c"] < x["prev"]:
                    r["decliners"] += 1
                    r["down_volume"] += int(x["v"] or 0)
                else:
                    r["unchanged"] += 1
        r["pct_above_50dma"] = trunc2(100 * r["above_50dma"] / r["members"]) if r["members"] else None
        r["pct_above_200dma"] = trunc2(100 * r["above_200dma"] / r["members"]) if r["members"] else None
        r["complete"] = i >= WARMUP and r["missing"] <= MAX_MISSING
        rows.append(r)
    return pd.DataFrame(rows)[COLS + ["complete"]]


def build(base: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    close, vol = load_cache(base)
    if close.empty:
        raise RuntimeError("no Massive bars cached in data/breadth/massive")
    m = membership(base)
    renames = splice_renames(close, vol, m[(m["end"].isna()) | (m["end"] > close.index[0])])
    out = compute(close, vol, m)
    _write(folder(base) / "breadth_sp500_ours.csv", out.to_csv(index=False))
    return out, renames


# ---------------------------------------------------------------------------------------------- cross-check

def cross_check(base: Path | None = None, days: int = CHECK_DAYS) -> dict:
    """Compare the latest overlapping days with the GitHub set: % above the 50-day and the indicator states
    that use breadth (high-low index, participation regime, the under-25% capitulation test)."""
    from . import breadth
    f = folder(base)
    ours = pd.read_csv(f / "breadth_sp500_ours.csv", parse_dates=["date"]).set_index("date")
    repo = pd.read_csv(f / "breadth_sp500.csv", parse_dates=["date"]).set_index("date").sort_index()
    ours_ok = ours[ours["complete"]]
    common = ours_ok.index.intersection(repo.index)
    res = {"checked_at": datetime.now().isoformat(timespec="minutes"), "days_compared": 0, "warning": None}
    if not len(common):
        res["warning"] = "no overlapping days with the GitHub set to compare"
        return _save_check(f, res)
    spliced = pd.concat([repo.loc[repo.index < ours_ok.index[0]], ours_ok]).sort_index()
    states = {}
    for name, fn in (("high_low_index", lambda b: breadth.breadth_leg(b)["on"]),
                     ("breadth_participation_regime", lambda b: breadth.participation_trend(b["pct_above_50dma"])["on"]),
                     ("capitulation_breadth", lambda b: b["pct_above_50dma"] < breadth.WASHOUT_PCT50)):
        a, b = fn(spliced), fn(repo)
        states[name] = (a, b)
    last = common[-days:]
    diff = (ours_ok.loc[last, "pct_above_50dma"] - repo.loc[last, "pct_above_50dma"]).abs()
    mism = [f"{n} on {d.date()}" for n, (a, b) in states.items() for d in last
            if d in a.index and d in b.index and pd.notna(a[d]) and pd.notna(b[d]) and bool(a[d]) != bool(b[d])]
    res |= {"days_compared": len(last), "first": str(last[0].date()), "last": str(last[-1].date()),
            "max_pct50_diff": round(float(diff.max()), 2), "state_mismatches": mism}
    problems = []
    if diff.max() > CHECK_PCT50:
        problems.append(f"% above the 50-day differs from the GitHub set by up to {diff.max():.1f} points "
                        f"({diff.idxmax().date()})")
    if mism:
        problems.append("indicator states differ from the GitHub set: " + ", ".join(mism[:5]))
    res["warning"] = "; ".join(problems) or None
    if res["warning"]:
        log.warning("own breadth vs GitHub: %s", res["warning"])
    return _save_check(f, res)


def _save_check(f: Path, res: dict) -> dict:
    _write(f / "own_check.json", json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------------------------------------- the job

def update(settings=None, *, today: date | None = None, history_days: int = HISTORY_DAYS, base: Path | None = None,
           get=_http_get, limiter: RateLimiter | None = None, key: str | None = None) -> dict:
    """The nightly job: fetch missing days (catching up after a sleep), sync splits, rebuild, cross-check.
    Never emails about the cross-check; a failed fetch returns status 'partial' so the next tick retries."""
    from . import breadth
    if settings is not None:
        breadth.refresh(settings)   # the GitHub set (backup) and the membership file
    today = today or date.today()
    key = key if key is not None else env("MASSIVE_API_KEY")
    if not key:
        return {"status": "ok", "skipped": "MASSIVE_API_KEY not set; market_regime uses the GitHub set"}
    limiter = limiter or RateLimiter()
    before = len(list(cache_dir(base).glob("*.csv.gz")))
    todo = days_to_fetch(today, base, history_days)
    got = fetch_days(todo, key, base, get=get, limiter=limiter, downloaded_on=today)
    out = {"status": "ok", "days_fetched": len(got["fetched"]), "days_empty": got["empty"]}
    if got["errors"]:
        out["status"] = "partial"
        out["warnings"] = got["errors"]
    try:
        out["splits"] = sync_splits(key, today, base, get=get, limiter=limiter)
    except Exception as exc:  # noqa: BLE001  keep the stored list
        out["status"] = "partial"
        out.setdefault("warnings", []).append(f"splits: {exc}")
    ours = folder(base) / "breadth_sp500_ours.csv"
    if got["fetched"] or not ours.exists() or before == 0 or out.get("splits"):
        old = pd.read_csv(ours) if ours.exists() else None
        df, renames = build(base)
        out |= {"rows": len(df), "rows_added": len(df) - (len(old) if old is not None else 0),
                "renames": renames}
    df = pd.read_csv(ours)
    out["last_day"] = str(df["date"].iloc[-1])
    if nyse_open(today) and out["last_day"] != str(today):
        out["status"] = "partial"   # today's bars are not out yet: the next tick tries again
        out["waiting_for"] = str(today)
    try:
        out["check"] = cross_check(base)
    except Exception as exc:  # noqa: BLE001
        out["check"] = {"warning": f"cross-check failed: {exc}"}
    return out
