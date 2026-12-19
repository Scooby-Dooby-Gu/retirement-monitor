"""Our own S&P 500 breadth from Massive, checked against RThong/market-breadth-data. The code now lives in
retire/breadth_build.py (the nightly job); this script is kept for one-off runs.

    python -m research.breadth_build download [YYYY-MM-DD]   # fetch missing days (5 calls/min on the free plan)
    python -m research.breadth_build build                   # recompute data/breadth/breadth_sp500_ours.csv
    python -m research.breadth_build compare                 # ours vs GitHub, printed
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from retire.breadth_build import (  # noqa: E402,F401  (re-exported for research/breadth_compare.py)
    build, days_to_fetch, fetch_days, load_cache, membership, splice_renames)
from retire.config import env  # noqa: E402

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "download"
    if cmd == "download":
        load_dotenv(ROOT / ".env")
        today = date.today()
        days = (today - date.fromisoformat(sys.argv[2])).days if len(sys.argv) > 2 else 729
        print(fetch_days(days_to_fetch(today, history_days=days), env("MASSIVE_API_KEY") or ""))
    elif cmd == "build":
        df, renames = build()
        print("renames spliced:", ", ".join(renames) or "none")
        print(f"wrote {len(df)} days to breadth_sp500_ours.csv")
    elif cmd == "compare":
        from research.breadth_compare import compare
        compare()
