"""Cache prices for the names the as-of universe needs but the main cache lacks.

Written to a SEPARATE parquet on purpose. Every Phase 1 and Phase 3 number in
`results/` rests on `prices_nifty50.parquet`; silently widening that file would
change which tickers pass the coverage filter and move results that are supposed
to be fixed. The two are combined explicitly, by `load_prices_asof()`, only when
a run actually wants the as-of universe.

The date range is taken from the main cache's manifest rather than from today,
so the two files align exactly instead of differing by however many days passed
between the two fetches.

Run:  python scripts/fetch_asof_prices.py [--history data/nifty50_constituents_wikipedia.csv]
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "data" / "raw" / "prices_nifty50.parquet"
MAIN_META = ROOT / "data" / "raw" / "prices_manifest.json"
OUT = ROOT / "data" / "raw" / "prices_asof_extra.parquet"
META = ROOT / "data" / "raw" / "prices_asof_manifest.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", type=Path,
                    default=ROOT / "data" / "nifty50_constituents_wikipedia.csv")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if not MAIN.exists():
        print(f"main cache missing: run scripts/fetch_prices.py first")
        return 1
    if OUT.exists() and not args.force:
        print(f"cache present: {OUT}  (use --force to refresh)")
        return 0

    main_px = pd.read_parquet(MAIN)
    manifest = json.loads(MAIN_META.read_text())
    start, end = manifest["start"], manifest["end"]

    hist = pd.read_csv(args.history)
    wanted = sorted(set(hist["ticker"]) - set(main_px.columns))
    print(f"as-of history : {hist['ticker'].nunique()} tickers")
    print(f"already cached: {len(set(hist['ticker']) & set(main_px.columns))}")
    print(f"to fetch      : {len(wanted)}  ({start} -> {end}, matching the main cache)\n")
    if not wanted:
        print("nothing to do")
        return 0

    import yfinance as yf
    raw = yf.download(wanted, start=start, end=end,
                      auto_adjust=True, progress=False, threads=True)
    px = raw["Close"].sort_index().dropna(axis=1, how="all")
    dropped = sorted(set(wanted) - set(px.columns))

    # keep the two files on the same calendar so a later concat does not invent days
    px = px.reindex(main_px.index)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    px.to_parquet(OUT)
    META.write_text(json.dumps({
        "fetched_on": str(date.today()),
        "source": "yfinance / Yahoo Finance, auto_adjust=True",
        "purpose": "names required by the as-of universe that are absent from "
                   "prices_nifty50.parquet; kept separate so Phase 1 results do not move",
        "history_file": str(args.history.relative_to(ROOT)),
        "aligned_to": "prices_nifty50.parquet index",
        "start": start, "end": end,
        "n_requested": len(wanted),
        "n_tickers": int(px.shape[1]),
        "n_days": int(px.shape[0]),
        "dropped": dropped,
    }, indent=2))

    print(f"fetched {px.shape[1]}/{len(wanted)}, shape={px.shape}")
    cov = px.notna().mean().sort_values()
    print("\nthinnest series (fraction of the main cache's trading days):")
    for t, c in cov.head(8).items():
        s = px[t].dropna()
        rng = f"{s.index.min().date()}..{s.index.max().date()}" if len(s) else "-"
        print(f"  {t:<16}{c:>7.1%}  {rng}")
    if dropped:
        print(f"\nno data at all ({len(dropped)}): {', '.join(dropped)}")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    print(f"wrote {META.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
