"""Headline numbers on all folds, and again on the folds with measured carbon.

The paper reports eight annual folds. Four of them (test years 2019-2022) predate
BRSR entirely, so their carbon is a sector-prior estimate rather than a measured
emission, and 2023 is only 19/50 covered. A reviewer is entitled to ask whether the
front-stability result is a property of the market or an artefact of synthetic
carbon.

This answers that by repeating the key numbers on test years 2024-26, where
coverage is 45/50, 50/50 and 50/50. The folds are not re-fitted: training windows
are independent across folds, so restricting the report to a subset of them is the
same experiment read over fewer years, not a different one. Only the turnover
column chains between folds, and it is reported per fold rather than aggregated here.

If delta_HV behaves the same way on both sets, the stability finding does not
depend on the estimated years. If it does not, that is a finding too, and a more
important one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

BRSR_ERA = (2024, 2025, 2026)
COVERAGE = {2019: 0, 2020: 0, 2021: 0, 2022: 0, 2023: 19, 2024: 45, 2025: 50, 2026: 50}


def main() -> int:
    stab = pd.read_csv(ROOT / "results" / "walkforward_stability.csv")
    strat = pd.read_csv(ROOT / "results" / "strategy_metrics_by_fold.csv")

    stab["measured_firms"] = stab.test_year.map(COVERAGE)
    era = stab[stab.test_year.isin(BRSR_ERA)]

    print("front stability per fold, with measured-carbon coverage\n")
    cols = [c for c in ("test_year", "measured_firms", "hv_train", "hv_test",
                        "delta_hv", "igd") if c in stab.columns]
    print(stab[cols].round(4).to_string(index=False))

    print(f"\n{'':24}{'all 8 folds':>14}{'2024-26 only':>14}")
    for label, col in (("mean delta_HV", "delta_hv"), ("mean HV_train", "hv_train"),
                       ("mean HV_test", "hv_test"), ("mean IGD", "igd")):
        if col not in stab.columns:
            continue
        print(f"  {label:<22}{stab[col].mean():>14.4f}{era[col].mean():>14.4f}")

    print(f"\n{'strategy':<26}{'all 8 folds':>14}{'2024-26 only':>14}   mean OOS Sharpe")
    a = strat.groupby("strategy").oos_sharpe.mean()
    b = strat[strat.test_year.isin(BRSR_ERA)].groupby("strategy").oos_sharpe.mean()
    for s in a.sort_values(ascending=False).index:
        print(f"  {s:<24}{a[s]:>14.4f}{b.get(s, float('nan')):>14.4f}")

    print(f"\n{'strategy':<26}{'all 8 folds':>14}{'2024-26 only':>14}   mean carbon")
    ca = strat.groupby("strategy").carbon.mean()
    cb = strat[strat.test_year.isin(BRSR_ERA)].groupby("strategy").carbon.mean()
    for s in ca.dropna().sort_values().index:
        print(f"  {s:<24}{ca[s]:>14.2f}{cb.get(s, float('nan')):>14.2f}")

    out = pd.DataFrame({
        "metric": ["mean_delta_hv", "mean_hv_train", "mean_hv_test"],
        "all_folds": [stab.delta_hv.mean(), stab.hv_train.mean(), stab.hv_test.mean()],
        "brsr_era": [era.delta_hv.mean(), era.hv_train.mean(), era.hv_test.mean()],
    })
    out.to_csv(ROOT / "results" / "brsr_era_subset.csv", index=False)
    print("\nwrote results/brsr_era_subset.csv")
    print("NOTE: the 2024-26 column is measured BRSR Scope 1+2, gated on publication")
    print("      date; the all-folds column averages that with folds 1-4, which")
    print("      predate the mandate and run on sector priors. The two columns are")
    print("      therefore not the same measurement averaged over different years.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
