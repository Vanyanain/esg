"""Does pruning the knee's dust positions change anything?

Martinez-Barbero et al. (2026) zero any weight below 2% (their Eq. 12), on the
ground that tiny positions are uneconomic once brokerage, custody and monitoring
are counted. This project imposes no such floor, so the knee nominally holds 49
names and a reviewer who reads only `n_holdings` will conclude the portfolio is
unimplementable.

That conclusion would be wrong, and this script is how the paper shows it. The
knee is already concentrated: most of its names carry weights small enough to
round away. The question is whether rounding them away costs anything.

WHAT THIS IS NOT. The floor is applied after optimisation -- weights below the
threshold are set to zero and the rest renormalised -- not added as a constraint
the optimiser searches under. A properly constrained run would let the algorithm
reallocate deliberately rather than pro rata, and could only do better than this.
So the numbers here are a LOWER bound on a floored portfolio's performance, which
is the conservative direction for the claim being made. The paper must say which
of the two it did; calling a post-hoc projection a cardinality constraint would
be false.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt import Config, load_all, load_constituents, make_folds
from esgopt.portfolio import backtest, turnover
from esgopt.walkforward import fold_inputs

THRESHOLDS = (0.0, 0.005, 0.01, 0.02, 0.05)


def apply_floor(w: pd.Series, thr: float) -> pd.Series:
    """Zero everything below `thr`, then renormalise what survives."""
    if thr <= 0:
        return w
    kept = w.where(w >= thr, 0.0)
    total = kept.sum()
    if total <= 0:                      # the floor took everything: refuse silently
        return w                        # rather than return a portfolio of nothing
    return kept / total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS))
    args = ap.parse_args()

    cfg = Config()
    prices, _, carbon, source, is_real, _ = load_all()
    weights = pd.read_csv(ROOT / "results" / "knee_weights_by_fold.csv", index_col=0)

# As-of constituents, matching run_fold's default. Without this, fold_inputs
# offers every name that was ever a constituent -- 73-79 of them, with look-ahead
# -- instead of the ~49 the walk-forward actually trades.
    cons = load_constituents()
    rows = []
    for thr in args.thresholds:
        prev = None
        for fold in make_folds(cfg):
            year = str(fold["test_year"])
            if year not in weights.columns:
                continue
            tickers, _, rets_te, _, _, c, _ = fold_inputs(fold, prices, carbon, cfg, cons)
            w = weights[year].reindex(tickers).fillna(0.0)
            if w.sum() <= 0:
                continue
            w = apply_floor(w / w.sum(), thr)
            bt = backtest(w, rets_te, cfg)
            bt.pop("daily")
            rows.append({
                "threshold": thr, "test_year": fold["test_year"],
                "n_holdings": int((w > 1e-9).sum()),
                "carbon": float(w @ c), "turnover": turnover(w, prev),
                **{f"oos_{k}": v for k, v in bt.items()},
            })
            prev = w

    df = pd.DataFrame(rows)
    out = (df.groupby("threshold")
             .agg(names_held=("n_holdings", "mean"),
                  oos_sharpe=("oos_sharpe", "mean"),
                  oos_return=("oos_ann_return", "mean"),
                  oos_vol=("oos_ann_vol", "mean"),
                  carbon=("carbon", "mean"),
                  turnover=("turnover", "mean")))
    out.index = [f"{t:.1%}" for t in out.index]
    out.index.name = "min position"

    print(f"knee portfolio under a post-hoc minimum-position floor")
    print(f"carbon: {source}\n")
    print(out.round(4).to_string())

    base = out.iloc[0]
    two = out.loc["2.0%"] if "2.0%" in out.index else None
    if two is not None:
        print(f"\nat the 2% floor Martinez-Barbero et al. impose:")
        print(f"  names held   {base.names_held:.0f} -> {two.names_held:.0f}")
        print(f"  OOS Sharpe   {base.oos_sharpe:+.4f} -> {two.oos_sharpe:+.4f} "
              f"({two.oos_sharpe - base.oos_sharpe:+.4f})")
        print(f"  carbon       {base.carbon:.2f} -> {two.carbon:.2f} "
              f"({two.carbon / base.carbon - 1:+.1%})")

    df.to_csv(ROOT / "results" / "min_position_ablation_by_fold.csv", index=False)
    out.to_csv(ROOT / "results" / "min_position_ablation.csv")
    print("\nwrote results/min_position_ablation.csv")
    print("NOTE: post-hoc projection, not a constraint the optimiser searched under.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
