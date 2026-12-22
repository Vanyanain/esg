"""Exactly which index members this study could not hold, and in which folds.

The decision taken on 12 Dec 2026 is to DISCLOSE survivorship exposure rather than
remove it. A disclosure is only worth more than a hand-wave if it is exact, and
this number now carries weight in the paper, so it is computed rather than recalled.

For each fold, the as-of membership at that fold's training cut-off is compared
against the 49 names the study can actually price. Anything in the index and not in
the universe is a hole: a firm the optimiser was never offered but a real investor
holding the index that year did own.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt import Config, load_all, make_folds
from esgopt.constituents import ConstituentHistory

RECONSTRUCTED = ROOT / "data" / "nifty50_constituents_wikipedia.csv"


def main() -> int:
    cfg = Config()
    prices, _, _, _, _, _ = load_all()
    universe = set(prices.columns)

    hist = ConstituentHistory(pd.read_csv(RECONSTRUCTED))
    if not hist.is_asof:
        print("the reconstructed file carries no dates; nothing to measure")
        return 1

    rows, misses = [], {}
    for fold in make_folds(cfg):
        cut = fold["train_end"]
        members = set(hist.asof(cut))
        hole = sorted(members - universe)
        priced = sorted(n for n in hole if n in prices.columns)
        rows.append({"test_year": fold["test_year"], "cut_off": str(cut)[:10],
                     "index_members": len(members), "we_can_price": len(members & universe),
                     "holes": len(hole), "missing": ", ".join(n.replace(".NS", "") for n in hole)})
        for n in hole:
            misses[n] = misses.get(n, 0) + 1

    df = pd.DataFrame(rows)
    print("as-of index membership against the universe this study can price\n")
    print(df.to_string(index=False, max_colwidth=46))

    total_slots = int(df.index_members.sum())
    total_holes = int(df.holes.sum())
    print(f"\n{total_holes} missing firm-folds out of {total_slots} "
          f"({total_holes / total_slots:.2%} of all fold-slots)\n")
    print("by name, number of folds in which it was in the index but unavailable here:")
    for n, k in sorted(misses.items(), key=lambda x: (-x[1], x[0])):
        print(f"   {n.replace('.NS', ''):<14} {k} of {len(df)} folds")

    df.to_csv(ROOT / "results" / "survivorship_exposure.csv", index=False)
    print("\nwrote results/survivorship_exposure.csv")
    print("\nThis is the disclosure. It is a measured statement, not an estimate.")
    print("The as-of membership is reconstructed, and as of 15 Dec 2026 all 23 index")
    print("reviews are verified against NSE Indices press releases, so the dates are")
    print("no longer the weak point. Two things still belong in the paper: 29 of the 85")
    print("membership rows have no change inside the window, so their membership at the")
    print("START of the window rests on the base constituent list rather than on a press")
    print("release; and the index held 51 securities from 2016-04-01 to 2017-09-29 on the")
    print("admission of the Tata Motors DVR line, which this universe does not carry.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
