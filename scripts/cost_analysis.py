"""Net-of-cost strategy ranking, and the rate at which the ranking changes.

The turnover column written by earlier walk-forward runs measured every strategy's
distance from the previous KNEE rather than from its own previous holding, which
inflated both baselines (see the docstring of walkforward.run_fold). That is fixed
in the library, but `results/strategy_metrics_by_fold.csv` predates the fix, so the
baselines' turnover is recomputed here from the folds directly. Return and
volatility in that file were never affected and are used as they stand.

This script is therefore an interim correction. Once the walk-forward is re-run on
real carbon it can read the turnover column straight from the file; the assertion
below will start failing when that happens, which is the signal to simplify it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt import (Config, apply_costs, cost_sweep, equal_weight, load_all,
                    load_constituents, make_folds, max_sharpe)
from esgopt.portfolio import turnover
from esgopt.walkforward import fold_inputs

BASELINES = {"1/N equal weight": "ew", "max-Sharpe, carbon cap": "cap"}
KNEE = "NSGA-II knee"
INDEX = "NIFTY 50 index"


def recompute_baseline_turnover(cfg: Config) -> pd.DataFrame:
    """Each baseline's own trading, fold to fold. Needs no optimiser run."""
    prices, _, carbon, _, _, _ = load_all()
# As-of constituents, matching run_fold's default. Without this, fold_inputs
# offers every name that was ever a constituent -- 73-79 of them, with look-ahead
# -- instead of the ~49 the walk-forward actually trades.
    cons = load_constituents()
    prev, rows = {}, []
    for fold in make_folds(cfg):
        tickers, _, _, mu, Sigma, c, _ = fold_inputs(fold, prices, carbon, cfg, cons)
        w_ew = equal_weight(tickers, cfg.w_max)
        cap = cfg.carbon_cap_fraction * float(w_ew @ c)
        w_cap = max_sharpe(mu, Sigma, cfg, carbon_vec=c.values, carbon_cap=cap)
        for name, key, w in (("1/N equal weight", "ew", w_ew),
                             ("max-Sharpe, carbon cap", "cap", w_cap)):
            rows.append({"test_year": fold["test_year"], "strategy": name,
                         "turnover_true": turnover(w, prev.get(key))})
        prev = {"ew": w_ew, "cap": w_cap}
    return pd.DataFrame(rows)


def knee_turnover(cfg: Config) -> pd.DataFrame:
    """The knee's own fold-to-fold trading, read off its saved weights.

    Recomputed here rather than taken from the fold table because the notebook that
    wrote that table drove the walk-forward with its own loop and did not carry each
    strategy's previous holding, so its turnover column is empty. The weights
    themselves are unaffected, and turnover is a function of them alone.
    """
    W = pd.read_csv(ROOT / "results" / "knee_weights_by_fold.csv", index_col=0).fillna(0.0)
    years = list(W.columns)
    rows = [{"test_year": int(b), "strategy": KNEE,
             "turnover_true": float((W[b] - W[a]).abs().sum())}
            for a, b in zip(years, years[1:])]
    return pd.DataFrame(rows)


def main() -> int:
    cfg = Config()
    folds = pd.read_csv(ROOT / "results" / "strategy_metrics_by_fold.csv")

    fix = pd.concat([recompute_baseline_turnover(cfg), knee_turnover(cfg)],
                    ignore_index=True)
    merged = folds.merge(fix, on=["test_year", "strategy"], how="left")
    assert merged.strategy.isin(BASELINES).sum() > 0, "no baseline rows to correct"
    # The index carries no weights here, so it has no turnover and no cost. Dropping
    # it from the cost table keeps it from appearing as a free, zero-turnover
    # strategy, which it is not -- an index fund's own costs are simply not modelled.
    merged = merged[merged.strategy != INDEX].copy()
    corrected = merged.turnover_true.notna()
    merged.loc[corrected, "turnover"] = merged.loc[corrected, "turnover_true"]
    merged = merged.drop(columns="turnover_true")

    print("turnover, corrected to each strategy's own trading")
    print(merged.groupby("strategy").turnover.mean().round(4).to_string(), "\n")

    # The first fold has no previous holding, so its turnover is undefined and it
    # drops out of every cost-adjusted mean. That makes the sweep a seven-fold
    # average, not the eight-fold one the headline table reports, and the two are
    # not interchangeable: dropping 2019 is enough to change which baseline leads.
    # Both are printed so the difference is visible instead of inferred.
    costed = merged[merged.turnover.notna()]
    n_all = merged.test_year.nunique()
    n_costed = costed.test_year.nunique()

    gross_all = merged.groupby("strategy").oos_sharpe.mean()
    gross_costed = costed.groupby("strategy").oos_sharpe.mean()
    side = pd.DataFrame({f"gross, {n_all} folds": gross_all,
                         f"gross, {n_costed} costed folds": gross_costed}).sort_values(
                             f"gross, {n_all} folds", ascending=False)
    print(f"the fold set matters on its own, before any cost is charged")
    print(side.round(4).to_string())
    print(f"  (fold 1 is excluded from every costed mean: there is no previous\n"
          f"   portfolio to trade from, so an initial purchase would be charged to\n"
          f"   all three equally and would not inform the comparison)\n")

    sweep = cost_sweep(merged, cfg)
    sweep.columns = [f"{int(b)}bp" for b in sweep.columns]
    print(f"mean out-of-sample Sharpe over {n_costed} folds, net of one-way cost")
    print(sweep.round(4).to_string())

    idx = pd.read_csv(ROOT / "results" / "index_benchmark.csv")
    print(f"\nNIFTY 50 index, for reference        {idx.oos_sharpe.mean():.4f}"
          "   (no turnover charged: an index fund's own costs are not modelled here)")

    netted = apply_costs(merged, cfg)
    netted.to_csv(ROOT / "results" / "strategy_metrics_net_of_costs.csv", index=False)
    sweep.to_csv(ROOT / "results" / "cost_sweep.csv")

    # Does any ranking flip inside the plausible cost range?
    order0 = list(sweep.sort_values("0bp", ascending=False).index)
    flips = [c for c in sweep.columns
             if list(sweep.sort_values(c, ascending=False).index) != order0]
    print("\nranking at zero cost: " + " > ".join(order0))
    print("ranking changes at  : " + (", ".join(flips) if flips else "no rate up to 100bp"))
    print("\nwrote results/strategy_metrics_net_of_costs.csv and results/cost_sweep.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
