"""Cache the NIFTY 50 index level, for use as a market benchmark.

Every out-of-sample study in the related-work review reports performance against
a market benchmark; Gaurav et al. (2025) use NIFTY 50 directly. Comparing only
against 1/N and a capped max-Sharpe portfolio leaves the obvious question --
"would an index fund have done better?" -- unanswered, and a reviewer will ask it.

The index is NOT a portfolio of this universe. It is 50 names at float-adjusted
cap weights that change through the period, so it cannot be reconstructed from
the 49 cached series. It is therefore carried as an external return series and
reported without carbon or turnover, which are not defined for it here.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN_META = ROOT / "data" / "raw" / "prices_manifest.json"
OUT = ROOT / "data" / "raw" / "nifty50_index.parquet"
META = ROOT / "data" / "raw" / "nifty50_index_manifest.json"
SYMBOL = "^NSEI"


def main() -> int:
    manifest = json.loads(MAIN_META.read_text())
    start, end = manifest["start"], manifest["end"]

    import yfinance as yf
    px = yf.download(SYMBOL, start=start, end=end, auto_adjust=True,
                     progress=False)["Close"]
    if isinstance(px, pd.DataFrame):
        px = px.iloc[:, 0]
    px = px.dropna().sort_index()
    px.name = "nifty50"

    main_px = pd.read_parquet(ROOT / "data" / "raw" / "prices_nifty50.parquet")
    aligned = px.reindex(main_px.index)
    missing = int(aligned.isna().sum())

    aligned.to_frame().to_parquet(OUT)
    META.write_text(json.dumps({
        "fetched_on": str(date.today()), "symbol": SYMBOL,
        "source": "yfinance / Yahoo Finance, auto_adjust=True",
        "note": "price index, aligned to the equity cache's calendar; not "
                "reconstructible from the 49 cached constituents",
        "start": start, "end": end,
        "n_days": int(aligned.notna().sum()),
        "missing_vs_equity_calendar": missing,
        "first_day": str(px.index.min().date()), "last_day": str(px.index.max().date()),
    }, indent=2))
    print(f"{SYMBOL}: {aligned.notna().sum()} days, {px.index.min().date()} .. "
          f"{px.index.max().date()}, {missing} gaps against the equity calendar")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
