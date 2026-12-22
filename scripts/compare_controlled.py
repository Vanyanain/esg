"""The algorithm comparison with the turnover anchor actually held fixed.

compare_algorithms.py claims "everything is held fixed except survival selection".
From fold 2 onward that is false. run_walkforward binds each fold's turnover cap
against the PREVIOUS fold's knee, and the knee is read off the pooled front, so it
is a function of the algorithm. Each arm therefore solves a different sequence of
problems after fold 1: a small front difference in 2019 moves the 2020 anchor,
which moves the 2020 front, and the divergence compounds. Measured on nsga2 itself,
changing only the seed COUNT (which also moves the pooled knee) shifts HV_train by
up to 0.0226 on a single fold -- larger than the 0.01 margin the gate switches on.

Here every arm is chained against ONE anchor sequence, the incumbent's, so the
challengers answer the identical sequence of problems and survival selection is the
only thing that differs. Fold 1 is unanchored in both designs, so nsga2's arm here
must reproduce its arm there exactly; that equality is the harness's own check.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt import Config, load_all, make_folds, objective_box
from esgopt.algorithm_gate import (ALPHA, MARGIN, MAX_RUNTIME_RATIO,
                                   MIN_FOLDS_AHEAD, evaluate, render)
from esgopt.optimizer import ALGORITHMS
from esgopt.walkforward import run_fold

INCUMBENT = "nsga2"


def chained_arm(label, cfg, prices, carbon, box, anchors=None):
    """One walk-forward. With `anchors`, the turnover cap binds against those
    instead of this arm's own knees. Returns the arm's metrics and its knees."""
    t0 = time.perf_counter()
    res, knees, w_prev, w_by_strat = [], [], None, None
    for i, fold in enumerate(make_folds(cfg)):
        wp = w_prev if anchors is None else (anchors[i - 1] if i else None)
        r = run_fold(fold, prices, carbon, cfg, w_prev=wp, box=box,
                     verbose=False, w_prev_by_strategy=w_by_strat)
        # The turnover cap is an inequality constraint evaluated against `wp` (optimizer.py
        # _evaluate), so for a challenger arm it binds against the SHARED anchor. The
        # `knee_turnover` that run_fold reports is measured from the arm's own previous
        # knee instead -- a path it was never constrained to follow -- so on this design
        # that column can read above the cap without anything being violated. Record the
        # constrained quantity too, so the distinction is visible rather than argued.
        k = r["w_knee"]
        r["knee_turnover_vs_anchor"] = (
            float("nan") if wp is None
            else float(np.abs(k - wp.reindex(k.index).fillna(0.0)).sum()))
        res.append(r)
        knees.append(r["w_knee"])
        w_prev, w_by_strat = r["w_knee"], r["w_by_strategy"]
    elapsed = time.perf_counter() - t0

    stab = pd.concat([r["stability"].assign(test_year=r["fold"]["test_year"]) for r in res],
                     ignore_index=True)
    strat = pd.concat([r["strategies"] for r in res], ignore_index=True)
    knee = strat[strat.strategy == "NSGA-II knee"]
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
        "knee_turnover_vs_anchor": float(np.nanmean(
            [r["knee_turnover_vs_anchor"] for r in res])),
        "max_knee_turnover_vs_anchor": float(np.nanmax(
            [r["knee_turnover_vs_anchor"] for r in res])),
        "seconds_total": elapsed,
    }, stab, strat, knees


def main() -> int:
    base = Config(seeds=(0, 1, 2), last_test_year=2026)
    prices, universe, carbon, source, is_real, _ = load_all()
    box = objective_box(carbon, base)
    print(f"{prices.shape[1]} assets | {len(make_folds(base))} folds | "
          f"{len(base.seeds)} seeds | {base.n_gen} generations | CONTROLLED ANCHOR\n")

    print(f"building the anchor sequence from {INCUMBENT.upper()} ...", flush=True)
    inc_row, inc_stab, inc_strat, anchors = chained_arm(
        INCUMBENT, base.with_(algorithm=INCUMBENT), prices, carbon, box)
    print(f"  done in {inc_row['seconds_total']/60:.1f} min", flush=True)

    rows, stabs, strats = [inc_row], [inc_stab.assign(algorithm=INCUMBENT)], \
                          [inc_strat.assign(algorithm=INCUMBENT)]
    for label in ALGORITHMS:
        if label == INCUMBENT:
            continue
        print(f"running {label.upper()} on the incumbent's anchors ...", flush=True)
        row, stab, strat, _ = chained_arm(label, base.with_(algorithm=label),
                                          prices, carbon, box, anchors=anchors)
        rows.append(row); stabs.append(stab.assign(algorithm=label))
        strats.append(strat.assign(algorithm=label))
        print(f"  done in {row['seconds_total']/60:.1f} min", flush=True)

    cmp = pd.DataFrame(rows).set_index("algorithm")
    out = ROOT / "results"
    cmp.to_csv(out / "algorithm_comparison_controlled.csv")
    pd.concat(stabs, ignore_index=True).to_csv(
        out / "algorithm_comparison_controlled_stability.csv", index=False)
    pd.concat(strats, ignore_index=True).to_csv(
        out / "algorithm_comparison_controlled_strategies.csv", index=False)
    print("\n" + cmp.T.round(4).to_string())

    # controlled=True: this is the design the gate is allowed to decide on, because
    # every arm answered the identical sequence of problems. The rule itself lives in
    # esgopt.algorithm_gate.
    stab_all = pd.concat(stabs, ignore_index=True)
    strat_all = pd.concat(strats, ignore_index=True)
    verdicts = evaluate(stab_all, strat_all, incumbent=INCUMBENT,
                        runtime=cmp["seconds_total"].to_dict(), controlled=True)
    print()
    print(render(verdicts))

    (out / "algorithm_comparison_controlled_verdict.json").write_text(json.dumps(
        {"design": "common turnover anchor from the incumbent; this run decides",
         "seeds": len(base.seeds), "folds": len(make_folds(base)), "n_gen": base.n_gen,
         "incumbent": INCUMBENT, "margins": MARGIN, "alpha": ALPHA,
         "min_folds_ahead": MIN_FOLDS_AHEAD, "max_runtime_ratio": MAX_RUNTIME_RATIO,
         "challengers": {k: v.as_dict() for k, v in verdicts.items()},
         "switch": [k for k, v in verdicts.items() if v.switch]}, indent=2))
    print("\nwrote results/algorithm_comparison_controlled*.csv and _verdict.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
