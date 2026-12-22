"""The companion to shrinkage_ablation.py, on the input that is actually noisy.

VERDICT.md 12 removed Ledoit-Wolf shrinkage from Sigma and delta_HV did not move:
at most ~5% of its level, in opposite directions by design, nothing significant. But
the same run explained why. Ledoit-Wolf had only been shrinking by about 4%, because
~750 days for ~49 assets is already a well-conditioned covariance problem. Very
little was being done, so removing it did very little. That result is real but it
closes only one door.

mu is the other door, and the likelier one. A three-year sample mean is a famously
poor estimate of expected return -- the standard error on an annual mean return
scales like sigma/sqrt(T), which over three years leaves an interval wide enough to
contain most of the cross-section -- and mu enters the return objective directly,
where the optimiser pushes hardest. Jorion (1986) Bayes-Stein shrinks mu toward the
minimum-variance portfolio's own mean with an analytic intensity.

The asymmetry with the Sigma ablation is the point. There, the only available
outcome was "the gap survives", because shrinkage was already on and removing it
could only widen the gap or do nothing. Here shrinkage is being ADDED, so delta_HV
can genuinely fall. If it does, the project stops merely reporting that fronts
degrade out of sample and starts reporting something that reduces it.

Arms, and the anchor held fixed for the same reason as before (VERDICT.md 9d, 12d):

  A  sample mu, own anchors      the incumbent, as deployed
  B  jorion mu, own anchors      the project with mu shrinkage, as it would ship
  C  jorion mu, A's anchors      the estimator, isolated from the anchor path

Fold 1 is unanchored in every arm, so B and C must agree there exactly; asserted.
A NEGATIVE change in delta_HV is the interesting outcome here -- the opposite sign
convention to nothing, but worth saying out loud because the Sigma script's reading
note points the other way.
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
    t0 = time.perf_counter()
    res, knees, w_prev, w_by_strat = [], [], None, None
    for i, fold in enumerate(make_folds(cfg)):
        wp = w_prev if anchors is None else (anchors[i - 1] if i else None)
        r = run_fold(fold, prices, carbon, cfg, w_prev=wp, box=box,
                     verbose=False, w_prev_by_strategy=w_by_strat)
        res.append(r)
        knees.append(r["w_knee"])
        w_prev, w_by_strat = r["w_knee"], r["w_by_strategy"]
        print(f"    {label:20s} fold {r['fold']['test_year']} "
              f"mu_lambda={r['mu_shrinkage']:.3f}", flush=True)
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
    per_fold["mu_shrinkage"] = [r["mu_shrinkage"] for r in res]
    row = {
        "arm": label,
        "mu_estimator": cfg.mu_estimator,
        "anchors": "own" if anchors is None else "sample_mu",
        "mean_mu_shrinkage": float(np.mean([r["mu_shrinkage"] for r in res])),
        "mean_hv_train": stab.hv_train.mean(),
        "mean_hv_test": stab.hv_test.mean(),
        "mean_delta_hv": stab.delta_hv.mean(),
        "mean_igd": stab.igd_test_vs_train.mean(),
        "knee_oos_sharpe": knee.oos_sharpe.mean(),
        "knee_carbon": knee.carbon.mean(),
        "seconds_total": elapsed,
    }
    return row, per_fold, knees


def paired_t(a, b):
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
    print(f"{prices.shape[1]} assets | {len(make_folds(base))} folds | "
          f"{len(base.seeds)} seeds | {base.n_gen} generations\n")

    print("A  sample mu, own anchors (the incumbent)", flush=True)
    a_row, a_fold, a_knees = arm("sample_mu/own", base.with_(
        mu_estimator="sample"), prices, carbon, box)

    print("\nB  jorion mu, own anchors (as it would ship)", flush=True)
    b_row, b_fold, _ = arm("jorion_mu/own", base.with_(
        mu_estimator="jorion"), prices, carbon, box)

    print("\nC  jorion mu, anchored to A (estimator isolated)", flush=True)
    c_row, c_fold, _ = arm("jorion_mu/anchored", base.with_(
        mu_estimator="jorion"), prices, carbon, box, anchors=a_knees)

    b1 = b_fold.iloc[0][["hv_train", "hv_test", "delta_hv"]].values.astype(float)
    c1 = c_fold.iloc[0][["hv_train", "hv_test", "delta_hv"]].values.astype(float)
    gap = float(np.abs(b1 - c1).max())
    print(f"\nharness check -- B and C on the unanchored fold 1 differ by {gap:.3e}")
    assert gap < 1e-9, f"B and C must agree on fold 1, differ by {gap}"

    out = ROOT / "results"
    cmp = pd.DataFrame([a_row, b_row, c_row])
    cmp.to_csv(out / "mu_shrinkage_ablation.csv", index=False)
    by_fold = pd.concat([a_fold, b_fold, c_fold], ignore_index=True)
    by_fold.to_csv(out / "mu_shrinkage_ablation_by_fold.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n" + "=" * 78)
    print(cmp[["arm", "mean_mu_shrinkage", "mean_hv_train", "mean_hv_test",
               "mean_delta_hv", "mean_igd", "knee_oos_sharpe",
               "seconds_total"]].to_string(index=False))

    print("\nper-fold delta_HV")
    piv = by_fold.pivot(index="test_year", columns="arm", values="delta_hv")
    piv["B-A"] = piv["jorion_mu/own"] - piv["sample_mu/own"]
    piv["C-A"] = piv["jorion_mu/anchored"] - piv["sample_mu/own"]
    print(piv.to_string())

    print("\nJorion intensity by fold (how much the data asked for)")
    print(b_fold[["test_year", "mu_shrinkage"]].to_string(index=False))

    print("\nout-of-sample knee Sharpe, which must not be quietly sacrificed")
    print(cmp[["arm", "knee_oos_sharpe", "knee_carbon"]].to_string(index=False))

    print("\n" + "=" * 78)
    for lab, key in (("B-A  (as deployed)", "jorion_mu/own"),
                     ("C-A  (estimator isolated)", "jorion_mu/anchored")):
        m, se, t, p, n = paired_t(piv[key].values, piv["sample_mu/own"].values)
        print(f"{lab:28s} mean delta_HV change {m:+.4f}  se {se:.4f}  "
              f"t {t:+.2f}  p {p:.3f}  n {n}")
    print("=" * 78)
    print("\nhere a NEGATIVE change is the interesting one: it would mean shrinking mu\n"
          "narrows the train-test gap, i.e. a remedy rather than only a diagnosis.\n"
          "Check knee Sharpe alongside it -- a narrower gap bought by making the\n"
          "in-sample front worse is not the same finding.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
