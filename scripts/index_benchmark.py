"""Write the NIFTY 50 benchmark into results/, without re-running the optimiser.

The index depends on nothing the optimiser does, so it does not need a walk-forward
run to be measured. Computing it separately keeps the benchmark available for the
strategy table and the equity-curve figure while the optimisation results are still
being regenerated, and makes it obvious that the comparison is against an
externally-determined series rather than anything this project fitted.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt import Config, index_metrics, load_index, make_folds


def main() -> int:
    cfg = Config()
    idx = load_index()
    if idx is None:
        print("no cached index; run scripts/fetch_index.py first")
        return 1

    rows, curves = [], {}
    for fold in make_folds(cfg):
        m = index_metrics(idx, fold, cfg)
        if m is None:
            print(f"  fold {fold['fold']}: index window too sparse, skipped")
            continue
        curves[fold["test_year"]] = m.pop("daily")
        rows.append({"fold": fold["fold"], "test_year": fold["test_year"], **m})

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "index_benchmark.csv", index=False)

    # one continuous series across the eight test windows, for the equity-curve figure
    stitched = pd.concat(curves.values()).sort_index()
    stitched = stitched[~stitched.index.duplicated(keep="first")]
    stitched.rename("nifty50_daily").to_frame().to_csv(
        ROOT / "results" / "index_benchmark_daily.csv")

    print(df[["test_year", "oos_ann_return", "oos_ann_vol",
              "oos_sharpe", "oos_max_drawdown"]].round(4).to_string(index=False))
    print(f"\nmean over {len(df)} folds: Sharpe {df.oos_sharpe.mean():+.4f}, "
          f"return {df.oos_ann_return.mean():+.2%}, vol {df.oos_ann_vol.mean():.2%}, "
          f"maxDD {df.oos_max_drawdown.mean():.2%}")
    print("wrote results/index_benchmark.csv and results/index_benchmark_daily.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
