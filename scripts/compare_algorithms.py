"""NSGA-II against NSGA-III on this project's own problem.

Martinez-Barbero et al. (2026) report NSGA-III ahead of NSGA-II on all three
objectives of a tri-objective ESG problem, at about 22 seconds more runtime.
Their problem is not this one: they minimise tracking error against an index on
LSTM-predicted prices for 35 and 50 European assets, where this maximises return
against measured carbon on 49 Indian ones. A result obtained there is a reason to
test here, not a reason to switch here.

So the choice is settled on this data. Fold 1 holds everything fixed except survival
selection: same folds, same seeds, same population, same generation budget, same
operators, same repair, same reference box. The comparison also reports delta_HV,
which is this project's contribution and which their study does not measure.

From fold 2 onward it does NOT hold everything fixed, and an earlier version of this
docstring wrongly said it did. run_walkforward binds each fold's turnover cap against
the previous fold's knee, and the knee is read off the POOLED front, so the anchor is a
function of the algorithm: a front difference in 2019 moves the 2020 anchor, which moves
the 2020 front, and the divergence compounds. Measured on NSGA-II against itself by
changing only the seed COUNT -- which moves the pooled knee and nothing else -- fold 1 is
identical to the last decimal and fold 8 differs by 0.0226 in HV_train, more than the
0.01 margin below.

What this arm therefore measures is each algorithm AS DEPLOYED: run it for eight years
and chain its own knee. That is a fair question and arguably the one that matters, but it
is not a controlled test of survival selection, and the margins below are not safe at
their current width on a chained design. compare_controlled.py re-runs every arm against
one common anchor sequence to separate the two.

Run:  python scripts/compare_algorithms.py [--seeds 3] [--folds 8]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt import Config, load_all, make_folds, objective_box, run_walkforward
from esgopt.algorithm_gate import (ALPHA, MARGIN, MAX_RUNTIME_RATIO,
                                   MIN_FOLDS_AHEAD, evaluate, render)
from esgopt.optimizer import ALGORITHMS


def arm(label: str, cfg: Config, prices, carbon, box) -> dict:
    t0 = time.perf_counter()
    res = run_walkforward(prices, carbon, cfg, box=box, verbose=False)
    elapsed = time.perf_counter() - t0

    stab = pd.concat([r["stability"].assign(test_year=r["fold"]["test_year"]) for r in res],
                     ignore_index=True)
    strat = pd.concat([r["strategies"] for r in res], ignore_index=True)
    knee = strat[strat.strategy == "NSGA-II knee"]
    n_runs = len(make_folds(cfg)) * len(cfg.seeds)

    return {
        "algorithm": label,
        "mean_hv_train": stab.hv_train.mean(),
        "mean_hv_test": stab.hv_test.mean(),
        "mean_delta_hv": stab.delta_hv.mean(),
        "sd_delta_hv": stab.groupby("test_year").delta_hv.mean().std(),
        "mean_igd": stab.igd_test_vs_train.mean(),
        "mean_front_size": np.mean([len(r["F_train"]) for r in res]),
        "knee_oos_sharpe": knee.oos_sharpe.mean(),
        "knee_carbon": knee.carbon.mean(),
        "knee_turnover": knee.turnover.mean(),
        "seconds_total": elapsed,
        "seconds_per_run": elapsed / n_runs,
    }, stab, strat


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=8)
    ap.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS))
    args = ap.parse_args()

    base = Config(seeds=tuple(range(args.seeds)),
                  last_test_year=2018 + args.folds)
    prices, universe, carbon, source, is_real, _ = load_all()
    box = objective_box(carbon, base)          # one box for both arms

    print(f"{prices.shape[1]} assets | {len(make_folds(base))} folds | "
          f"{args.seeds} seeds | {base.n_gen} generations | carbon: {source[:40]}\n")

    rows, stabs, strats = [], [], []
    for label in args.algorithms:
        cfg = base.with_(algorithm=label)
        print(f"running {label.upper()} ...", flush=True)
        row, stab, strat = arm(label, cfg, prices, carbon, box)
        rows.append(row)
        stabs.append(stab.assign(algorithm=label))
        strats.append(strat.assign(algorithm=label))
        print(f"  done in {row['seconds_total']/60:.1f} min "
              f"({row['seconds_per_run']:.1f}s per run)")

    cmp = pd.DataFrame(rows).set_index("algorithm")
    out = ROOT / "results"
    cmp.to_csv(out / "algorithm_comparison.csv")
    pd.concat(stabs, ignore_index=True).to_csv(out / "algorithm_comparison_stability.csv", index=False)
    pd.concat(strats, ignore_index=True).to_csv(out / "algorithm_comparison_strategies.csv", index=False)

    print("\n" + cmp.T.round(4).to_string())

    # Decision rule, fixed before the numbers, as everywhere else in this project.
    # A challenger has to EARN the switch, and the rule lives in one place:
    # esgopt.algorithm_gate, whose docstring records why each threshold is what it is.
    # NSGA-II is the incumbent because it is this literature's most common choice, so a
    # tie is a reason to stay put and cite the test rather than to follow whichever paper
    # was read most recently.
    #
    # controlled=False is the important argument. This script lets every arm chain its
    # own knee as the next fold's turnover reference, so from fold 2 the arms are not
    # answering the same problem (VERDICT.md 9d). The gate therefore SCORES this run and
    # refuses to switch on it whatever the numbers say. compare_controlled.py is the one
    # that decides.
    stab_all = pd.concat(stabs, ignore_index=True)
    strat_all = pd.concat(strats, ignore_index=True)
    verdicts = evaluate(stab_all, strat_all, incumbent="nsga2",
                        runtime=cmp["seconds_total"].to_dict(), controlled=False)
    print()
    print(render(verdicts))

    (out / "algorithm_comparison_verdict.json").write_text(json.dumps({
        "design": "each arm chains its own knee; scores but does not decide",
        "seeds": args.seeds, "folds": len(make_folds(base)), "n_gen": base.n_gen,
        "incumbent": "nsga2", "margins": MARGIN, "alpha": ALPHA,
        "min_folds_ahead": MIN_FOLDS_AHEAD, "max_runtime_ratio": MAX_RUNTIME_RATIO,
        "challengers": {k: v.as_dict() for k, v in verdicts.items()},
        "switch": [k for k, v in verdicts.items() if v.switch] or None,
        "carbon_source": source,
    }, indent=2))
    print(f"\nwrote results/algorithm_comparison*.csv and _verdict.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
