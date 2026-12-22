"""Every tunable number in one place, so an experiment is a Config and nothing else."""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace


@dataclass(frozen=True)
class Config:
    # --- universe & history ---
    start: str = "2015-01-01"
    min_coverage: float = 0.98      # a ticker must trade on >=98% of window days

    # --- walk-forward ---
    train_years: int = 3
    test_years: int = 1
    first_test_year: int = 2019
    last_test_year: int = 2026

    # --- portfolio constraints ---
    w_max: float = 0.10             # per-asset cap
    turnover_cap: float = 0.50      # sum |w_t - w_{t-1}| between rebalances
    risk_free: float = 0.065        # annual, Indian 10y is the reference
    trading_days: int = 252

    # --- covariance estimation ---
    # "ledoit_wolf" or "sample". Ledoit-Wolf is the default and always has been; the
    # "sample" setting exists so the choice can be ABLATED rather than asserted.
    #
    # The reason this matters here is specific. This project's headline claim is that
    # the Pareto front degrades out of sample (delta_HV), and the first thing a reviewer
    # will ask is whether that gap is just estimation error in Sigma -- 1,225 distinct
    # covariances fitted to ~750 training days, which the optimizer is free to exploit.
    # Shrinkage is the standard answer to exactly that, so if delta_HV were an artifact
    # of a noisy Sigma, turning shrinkage OFF should widen it markedly and turning it on
    # should be what holds it down. Running both arms is what turns "we used shrinkage"
    # into a measured statement about how much of the gap shrinkage accounts for.
    # scripts/shrinkage_ablation.py runs the pair; see VERDICT.md 12.
    cov_estimator: str = "ledoit_wolf"

    # "sample" or "jorion". The companion to cov_estimator, and the more important
    # one. VERDICT.md 12 showed delta_HV barely moves when covariance shrinkage is
    # removed -- but it also showed WHY: Ledoit-Wolf was only shrinking by ~4%, because
    # ~750 days for ~49 assets is already a well-conditioned covariance problem. The
    # mean is a different story. A three-year sample mean is a famously poor estimate
    # of expected return, and mu enters the return objective directly, so if delta_HV
    # is estimation error at all this is the likelier source.
    #
    # "jorion" is Jorion (1986) Bayes-Stein: shrink mu toward the return on the
    # minimum-variance portfolio, with the intensity chosen analytically. Unlike the
    # covariance ablation, this one could plausibly REDUCE delta_HV -- which would turn
    # the project's observation into a remedy. scripts/mu_shrinkage_ablation.py.
    mu_estimator: str = "sample"

    # --- NSGA-II ---
    pop_size: int = 200
    # 2000, not 1500, and not 300. The rule (notebook 02, check A1) is that hypervolume
    # at this budget must come within 0.5% of a reference run at twice the budget.
    # 300 generations was ~2.1% short and was leaving real front on the table,
    # understating delta_HV with it. 1500 passed that test while the carbon objective
    # ran on sector priors, at ~0.4% short; once the BRSR denominators were corrected
    # (VERDICT.md 8) the same budget measured 0.59-0.64% short on all three probe folds
    # and FAILED.
    #
    # On the pre-recovery panel the rule passed on two probe folds (0.40%, 0.37%) and
    # FAILED on fold 2026 at 0.78%, and VERDICT.md 9f argued it could not pass there at
    # any budget: hypervolume grew logarithmically on that fold, each doubling adding
    # the same +0.007, leaving the shortfall budget-invariant at 0.66-0.78%.
    #
    # After the three firm-years were recovered (VERDICT.md 11) all three probe folds
    # pass. Fold 2026 is where the recovered rows actually land, so its problem changed
    # and its convergence changed with it -- 9f's analysis was true of the panel it was
    # run on and is superseded, not wrong.
    #
    # CORRECTED 15 Dec 2026 (VERDICT.md 21). The probe had been calling fold_inputs
    # WITHOUT the as-of constituent restriction, so it was converging a 73-78 name
    # problem with look-ahead while the walk-forward solves ~49 names. On the recovered
    # panel that made fold 2026 read 0.866% and FAIL. With the restriction applied, as
    # run_fold applies it, the three probe folds are 0.423%, 0.238%, 0.408% and all pass.
    # The threshold was not moved and the doubling reference was not swapped; the check
    # was pointed at the right problem. The earlier "0.397%, 0.371%, 0.492%" reading was
    # the wrong problem too, and happened to pass.
    #
    # The worst fold is 0.423% against a 0.5% threshold, so do not call it
    # comfortable. Hypervolume there still creeps 0.24%
    # between generation 2666 and 4000, so the slow-growth character has not gone away;
    # only the level has moved. A different seed set could put it back over the line.
    # Do not report it as a comfortable pass, and do not quietly move the 0.5% threshold
    # or swap the doubling reference in either direction. The residual is conservative
    # for the headline claim either way -- more optimisation was measured to WIDEN the
    # train-test gap (VERDICT.md 9b), so an under-converged run understates delta_HV.
    n_gen: int = 2000
    seeds: tuple = (0, 1, 2, 3, 4)

    # --- baseline ---
    carbon_cap_fraction: float = 0.50
    # Any of ALGORITHMS: "nsga2", "nsga3", "smsemoa", "spea2". Martinez-Barbero et al.
    # (2026) report NSGA-III ahead of NSGA-II on all three objectives of a tri-objective
    # ESG problem, so the choice cannot be left implicit. Settled on this project's own
    # data by scripts/compare_algorithms.py, and then settled properly by
    # scripts/compare_controlled.py: the first script lets each algorithm chain its own
    # knee as the next fold's turnover reference, which is a fair test of each as
    # DEPLOYED but not a controlled test of survival selection. On a common anchor every
    # challenger's margin collapses (SMS-EMOA's hypervolume lead from +0.0123 to +0.0002,
    # its Sharpe lead to -0.0032) and NSGA-II is kept -- see VERDICT.md 9d and 9e.
    algorithm: str = "nsga2"
    ref_dirs_partitions: int = 18        # Das-Dennis p=18 -> 190 directions, ~pop_size   # cap = 50% of the equal-weight carbon

    # --- hypervolume reference box (declared up front, never fitted) ---
    # Wide enough to contain a bad out-of-sample year, or HV saturates at zero
    # and delta_HV loses all resolution.
    hv_ideal_return: float = 0.60       # +60% a year: the optimistic corner
    hv_ref_return: float = -0.40        # -40% a year: the deliberately bad corner
    hv_ref_vol: float = 0.60            # 60% annualised volatility

    def n_folds(self) -> int:
        return self.last_test_year - self.first_test_year + 1

    def with_(self, **kwargs) -> "Config":
        """A copy with fields overridden. The unit of an ablation."""
        return replace(self, **kwargs)

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}
