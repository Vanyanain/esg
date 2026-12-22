"""Cache daily adjusted closes for the NIFTY universe to parquet.

Run:  python scripts/fetch_prices.py [--start 2015-01-01] [--force]

Yahoo is the primary source. The cache exists so that a re-run of the notebook
reproduces exactly, and so a rate-limited Yahoo does not block an experiment.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE = ROOT / "data" / "universe_nifty50.csv"
OUT = ROOT / "data" / "raw" / "prices_nifty50.parquet"
META = ROOT / "data" / "raw" / "prices_manifest.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=str(date.today()))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if OUT.exists() and not args.force:
        print(f"cache present: {OUT}  (use --force to refresh)")
        return

    import yfinance as yf

    tickers = pd.read_csv(UNIVERSE)["ticker"].tolist()
    print(f"downloading {len(tickers)} tickers {args.start} -> {args.end}")
    raw = yf.download(
        tickers, start=args.start, end=args.end,
        auto_adjust=True, progress=False, threads=True,
    )
    px = raw["Close"].sort_index()
    px = px.dropna(axis=1, how="all")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    px.to_parquet(OUT)

    META.write_text(json.dumps({
        "fetched_on": str(date.today()),
        "source": "yfinance / Yahoo Finance, auto_adjust=True",
        "start": args.start,
        "end": args.end,
        "n_tickers": int(px.shape[1]),
        "n_days": int(px.shape[0]),
        "first_day": str(px.index.min().date()),
        "last_day": str(px.index.max().date()),
        "dropped": sorted(set(tickers) - set(px.columns)),
    }, indent=2))
    print(f"wrote {OUT}  shape={px.shape}")
    print(f"wrote {META}")


if __name__ == "__main__":
    main()
