"""Lay out every (firm, fiscal year) row that needs extracting, with the cells blank.

Extraction is a few hundred PDF lookups. Doing that against an empty file means
inventing the structure 250 times and getting it subtly inconsistent; doing it
against a skeleton means filling cells. The validator then reads the same file as
a progress tracker, because a row with every data cell blank is 'not done yet'
rather than 'broken'.

Re-runnable. Rows already carrying data are never touched; only missing
(ticker, fiscal_year) pairs are added. So widening the year range later, or
adding a firm, costs nothing already done.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt import Config, load_universe, make_folds
from esgopt.carbon_panel import DATA_COLS, PANEL_FILE, SCHEMA

DATA = ROOT / "data"


def fy_label(start_year: int) -> str:
    """2021 -> '2021-22', the way Indian filings label it."""
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def fy_end(start_year: int) -> str:
    """31 March of the closing year.

    Correct for the great majority of NIFTY 50 names but NOT universal -- a few
    Indian listed companies close on another date. Pre-filled to save typing,
    and meant to be corrected where a filing says otherwise.
    """
    return f"{start_year + 1}-03-31"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-fy", type=int, default=2021,
                    help="first fiscal year, by starting year. 2021 means FY2021-22, "
                         "the first year BRSR was filed at scale (default: 2021)")
    ap.add_argument("--to-fy", type=int, default=2024,
                    help="last fiscal year, by starting year (default: 2024 = FY2024-25). "
                         "Stops there because the last fold trains to 31 Dec 2025 and a "
                         "FY2025-26 filing lands after that -- extracting it would be work "
                         "no fold can use. Raise it only if a 2027 test fold is added")
    ap.add_argument("--out", type=Path, default=DATA / PANEL_FILE)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    # The as-of universe when it exists. The skeleton defines what "complete" means,
    # so building it from today's 50 names caps the panel at 200 rows and silently
    # discards extraction for every historical constituent -- the run reports
    # "0 matched skeleton rows" and the panel never grows.
    asof = DATA / "universe_asof.csv"
    universe = load_universe(asof) if asof.exists() else load_universe()
    print(f"universe: {(asof if asof.exists() else 'universe_nifty50.csv')} "
          f"({len(universe)} names)")
    years = list(range(args.from_fy, args.to_fy + 1))
    want = pd.MultiIndex.from_product([universe["ticker"], [fy_label(y) for y in years]],
                                      names=["ticker", "fiscal_year"])

    existing = pd.DataFrame(columns=list(SCHEMA))
    if args.out.exists():
        existing = pd.read_csv(args.out)
        for col in SCHEMA:
            if col not in existing.columns:
                existing[col] = pd.NA
        existing = existing[list(SCHEMA)]

    have = pd.MultiIndex.from_frame(existing[["ticker", "fiscal_year"]].astype(str)) \
        if len(existing) else pd.MultiIndex.from_tuples([], names=["ticker", "fiscal_year"])
    missing = want.difference(have)

    new = pd.DataFrame(index=missing).reset_index()
    if len(new):
        new["fy_end"] = new["fiscal_year"].str[:4].astype(int).map(fy_end)
        for col in SCHEMA:
            if col not in new.columns:
                new[col] = pd.NA
        new = new[list(SCHEMA)]

    out = (pd.concat([existing, new], ignore_index=True)
             .sort_values(["ticker", "fiscal_year"], kind="stable")
             .reset_index(drop=True))

    filled = out[DATA_COLS].notna().any(axis=1).sum() if len(out) else 0
    print(f"universe      : {len(universe)} firms")
    print(f"fiscal years  : {', '.join(fy_label(y) for y in years)}")
    print(f"rows already  : {len(existing)}  ({filled} with data)")
    print(f"rows added    : {len(new)}")
    print(f"rows total    : {len(out)}")

    # Which folds each fiscal year can reach. A fold testing Y trains to 31 Dec Y-1,
    # so a report must be PUBLISHED by then -- filings land roughly 4-6 months after
    # the year ends, so FY ending March Y-1 is normally public well before that December.
    print("\nwhat each fiscal year unlocks (assuming a typical mid-year filing):")
    folds = make_folds(Config())
    for y in years:
        pub_approx = pd.Timestamp(f"{y + 1}-08-31")
        reach = [f["test_year"] for f in folds
                 if pd.Timestamp(f["train_end"]) >= pub_approx]
        print(f"  FY{fy_label(y):<8} filed ~{pub_approx.date()}  -> folds testing "
              + (", ".join(str(t) for t in reach) if reach else "none"))
    dead = [y for y in years if pd.Timestamp(f"{y + 1}-08-31") > pd.Timestamp(folds[-1]["train_end"])]
    if dead:
        print(f"\n  NOTE: FY{', FY'.join(fy_label(y) for y in dead)} reaches no fold in the "
              f"current\n  walk-forward (last training cut-off is {folds[-1]['train_end']}). "
              f"Those rows are\n  only worth filling if a later test year is added.")

    print("\nEarliest folds stay on sector priors however much is extracted: the")
    print("disclosures did not exist. See docs/PHASE2_DATA_CONTRACT.md section 3.")
    print("\nOrder of value: FY2021-22 is what gives folds 2023 onward ANY measured")
    print("carbon; the later years are what make the panel vary over time rather than")
    print("re-freezing into one stale vector.")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nwrote {args.out.relative_to(ROOT)}")
    print("Next:  python scripts/validate_phase2_inputs.py   (reports extraction progress)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
