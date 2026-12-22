"""Does Ledoit-Wolf shrinkage account for the out-of-sample front degradation?

THE QUESTION. This project's headline claim is that the Pareto front degrades out
of sample, measured as delta_HV = (HV_train - HV_test) / HV_train. The first
objection a reviewer will raise is that the gap is nothing but estimation error in
Sigma: 49 assets give 1,225 distinct covariances fitted to roughly 750 training
days, and a multi-objective optimiser is extremely good at exploiting whatever
noise that leaves behind. On that reading delta_HV measures the estimator, not the
front.

Shrinkage is the textbook answer to exactly that objection, and this project has
used Ledoit-Wolf from the start -- which means the headline delta_HV is ALREADY a
shrunk-covariance number. That is easy to state and easy to disbelieve. This script
turns it into a measurement by running the ablation the claim implies:

  if delta_HV were an artifact of a noisy Sigma, removing shrinkage should widen it
  substantially, and the shrinkage already in place should be what holds it down.

A large widening would say the gap is largely estimation error and that the paper
must be far more careful about what delta_HV means. A small one says the
degradation survives the standard remedy, which is the stronger result and the one
worth reporting either way. The ablation is informative in both directions, which
is why it is worth the compute.

THE DESIGN. Two estimators, three arms, because this project has already been
caught once by the turnover anchor (VERDICT.md 9d). run_walkforward binds each
fold's turnover cap against the PREVIOUS fold's knee, and the knee depends on the
front, which depends on Sigma. So a sample-covariance arm left to chain its own
knees does not merely use a different estimator -- it answers a different sequence
of problems, and the two effects are then impossible to separate.

  A  ledoit_wolf, own anchors      the incumbent, as deployed
  B  sample,      own anchors      the honest "what if we had never shrunk" arm
  C  sample,      A's anchors      the controlled contrast: estimator only

B is what the project would look like without shrinkage. C isolates the estimator's
effect on the front from the compounding anchor divergence. Reporting both is the
point: if they disagree, the anchor is doing work and that is itself worth knowing.

Fold 1 is unanchored in every arm, so B and C must agree EXACTLY on fold 1. That
equality is the harness's own check and is asserted below.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt import Config, load_all, make_folds, objective_box
from esgopt.walkforward import run_fold


def arm(label, cfg, prices, carbon, box, anchors=None):
    """One walk-forward. With `anchors`, the turnover cap binds against those
    rather than this arm's own knees."""
    t0 = time.perf_counter()
    res, knees, w_prev, w_by_strat = [], [], None, None
    for i, fold in enumerate(make_folds(cfg)):
        wp = w_prev if anchors is None else (anchors[i - 1] if i else None)
        r = run_fold(fold, prices, carbon, cfg, w_prev=wp, box=box,
                     verbose=False, w_prev_by_strategy=w_by_strat)
        res.append(r)
        knees.append(r["w_knee"])
        w_prev, w_by_strat = r["w_knee"], r["w_by_strategy"]
        print(f"    {label:22s} fold {r['fold']['test_year']} "
              f"shrink={r['shrinkage']:.3f}", flush=True)
    elapsed = time.perf_counter() - t0

    stab = pd.concat([r["stability"].assign(test_year=r["fold"]["test_year"])
                      for r in res], ignore_index=True)
    strat = pd.concat([r["strategies"] for r in res], ignore_index=True)
    knee = strat[strat.strategy == "NSGA-II knee"]
    per_fold = (stab.groupby("test_year")
                    .agg(hv_train=("hv_train", "mean"), hv_test=("hv_test", "mean"),
                         delta_hv=("delta_hv", "mean"),
                         igd=("igd_test_vs_train", "mean"))
                    .reset_index().assign(arm=label))
    per_fold["shrinkage"] = [r["shrinkage"] for r in res]
    row = {
        "arm": label,
        "cov_estimator": cfg.cov_estimator,
        "anchors": "own" if anchors is None else "ledoit_wolf",
        "mean_shrinkage": float(np.mean([r["shrinkage"] for r in res])),
        "mean_hv_train": stab.hv_train.mean(),
        "mean_hv_test": stab.hv_test.mean(),
        "mean_delta_hv": stab.delta_hv.mean(),
        "mean_igd": stab.igd_test_vs_train.mean(),
        "knee_oos_sharpe": knee.oos_sharpe.mean(),
        "knee_carbon": knee.carbon.mean(),
        "seconds_total": elapsed,
    }
    return row, per_fold, knees


def paired_t(a: np.ndarray, b: np.ndarray):
    """Paired difference a-b across folds, with a two-sided t on n-1 df."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    t = mean / se if se else float("nan")
    try:
        from scipy import stats
        p = float(2 * (1 - stats.t.cdf(abs(t), n - 1)))
    except Exception:
        p = float("nan")
    return mean, se, t, p, int(n)


def main() -> int:
    base = Config(seeds=(0, 1, 2), last_test_year=2026)
    prices, universe, carbon, source, is_real, _ = load_all()
    box = objective_box(carbon, base)
    folds = make_folds(base)
    print(f"{prices.shape[1]} assets | {len(folds)} folds | {len(base.seeds)} seeds "
          f"| {base.n_gen} generations\n")
    print("the reference box is the SAME for every arm, so hypervolumes are "
          "comparable across them\n")

    print("A  ledoit_wolf, own anchors (the incumbent)", flush=True)
    a_row, a_fold, a_knees = arm("ledoit_wolf/own", base.with_(
        cov_estimator="ledoit_wolf"), prices, carbon, box)

    print("\nB  sample, own anchors (no shrinkage, as deployed)", flush=True)
    b_row, b_fold, _ = arm("sample/own", base.with_(
        cov_estimator="sample"), prices, carbon, box)

    print("\nC  sample, anchored to A (estimator isolated)", flush=True)
    c_row, c_fold, _ = arm("sample/anchored", base.with_(
        cov_estimator="sample"), prices, carbon, box, anchors=a_knees)

    # Fold 1 is unanchored everywhere, so B and C must coincide there.
    b1 = b_fold.iloc[0][["hv_train", "hv_test", "delta_hv"]].values.astype(float)
    c1 = c_fold.iloc[0][["hv_train", "hv_test", "delta_hv"]].values.astype(float)
    gap = float(np.abs(b1 - c1).max())
    print(f"\nharness check -- B and C on the unanchored fold 1 differ by {gap:.3e}")
    assert gap < 1e-9, f"B and C must agree on fold 1, differ by {gap}"

    out = ROOT / "results"
    cmp = pd.DataFrame([a_row, b_row, c_row])
    cmp.to_csv(out / "shrinkage_ablation.csv", index=False)
    by_fold = pd.concat([a_fold, b_fold, c_fold], ignore_index=True)
    by_fold.to_csv(out / "shrinkage_ablation_by_fold.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n" + "=" * 78)
    print(cmp[["arm", "mean_shrinkage", "mean_hv_train", "mean_hv_test",
               "mean_delta_hv", "mean_igd", "knee_oos_sharpe",
               "seconds_total"]].to_string(index=False))

    print("\nper-fold delta_HV")
    piv = by_fold.pivot(index="test_year", columns="arm", values="delta_hv")
    piv["B-A"] = piv["sample/own"] - piv["ledoit_wolf/own"]
    piv["C-A"] = piv["sample/anchored"] - piv["ledoit_wolf/own"]
    print(piv.to_string())

    print("\nshrinkage intensity Ledoit-Wolf chose, by fold")
    print(a_fold[["test_year", "shrinkage"]].to_string(index=False))

    print("\n" + "=" * 78)
    for lab, arr in (("B-A  (as deployed)", piv["sample/own"].values),
                     ("C-A  (estimator isolated)", piv["sample/anchored"].values)):
        m, se, t, p, n = paired_t(arr, piv["ledoit_wolf/own"].values)
        print(f"{lab:28s} mean delta_HV change {m:+.4f}  se {se:.4f}  "
              f"t {t:+.2f}  p {p:.3f}  n {n}")
    print("=" * 78)
    print("\nread this as: a LARGE positive change means shrinkage was holding "
          "delta_HV down and\nthe gap is substantially estimation error; a SMALL "
          "one means the degradation\nsurvives the standard remedy. Neither "
          "outcome is written into the code.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
