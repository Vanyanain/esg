"""NSGA-II over the three objectives, with the simplex enforced by repair."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.algorithms.moo.spea2 import SPEA2
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize as pymoo_minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions

from .config import Config
from .metrics import hypervolume
from .portfolio import portfolio_objectives, repair_weights, sharpe


class SimplexRepair(Repair):
    """Every candidate the algorithm produces is pulled back into the feasible set."""
    def __init__(self, w_max): super().__init__(); self.w_max = w_max
    def _do(self, problem, X, **kwargs): return repair_weights(X, self.w_max)


class DirichletSampling(Sampling):
    """Uniform sampling of a hypercube crowds near equal weights once normalised.

    Mixing Dirichlet concentration parameters seeds the population with both
    diffuse and concentrated portfolios, so generation 0 already spans the space.
    """
    def __init__(self, w_max, seed=0): super().__init__(); self.w_max, self.seed = w_max, seed
    def _do(self, problem, n_samples, **kwargs):
        rng = np.random.default_rng(self.seed)
        alpha = rng.choice([0.3, 1.0, 3.0], size=n_samples)
        X = rng.gamma(alpha[:, None], 1.0, size=(n_samples, problem.n_var))
        return repair_weights(X / X.sum(axis=1, keepdims=True), self.w_max)


class ESGPortfolioProblem(Problem):
    """max mu'w, min w'Sigma w, min c'w  --  written as three minimisations."""

    def __init__(self, mu, Sigma, c, cfg: Config, w_prev: np.ndarray | None = None):
        self.mu, self.Sigma, self.c = np.asarray(mu), np.asarray(Sigma), np.asarray(c)
        self.cfg, self.w_prev = cfg, w_prev
        super().__init__(n_var=len(self.mu), n_obj=3,
                         n_ieq_constr=0 if w_prev is None else 1,
                         xl=0.0, xu=1.0)

    def _evaluate(self, X, out, *args, **kwargs):
        W = repair_weights(X, self.cfg.w_max)          # idempotent; guards direct calls
        ret, var, carb = portfolio_objectives(W, self.mu, self.Sigma, self.c)
        out["F"] = np.column_stack([-ret, var, carb])
        if self.w_prev is not None:
            out["G"] = np.abs(W - self.w_prev).sum(axis=1) - self.cfg.turnover_cap


class HypervolumeTracker(Callback):
    """Records hypervolume of the running non-dominated front, every `every` generations.

    This is the only way to tell a converged run from one that simply stopped.
    A curve still climbing at termination means the generation budget is the
    binding constraint, and every downstream number is provisional.
    """
    def __init__(self, box, every: int = 5):
        super().__init__()
        self.box, self.every, self.rows = box, every, []

    def notify(self, algorithm):
        gen = algorithm.n_gen
        if gen % self.every and gen != 1:
            return
        F = algorithm.pop.get("F")
        nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
        self.rows.append({"generation": gen, "hv": hypervolume(F[nd], self.box),
                          "front_size": len(nd), "n_eval": algorithm.evaluator.n_eval})


@dataclass
class NSGAResult:
    W: np.ndarray                      # front weights, rows sum to 1
    F: np.ndarray                      # front objectives [-return, variance, carbon]
    pop_F: np.ndarray                  # final population objectives, dominated included
    history: pd.DataFrame | None = None   # hypervolume against generation, if tracked
    seed: int = 0

    def __iter__(self):                # so `W, F, pop = result` still works
        return iter((self.W, self.F, self.pop_F))


def build_algorithm(cfg: Config, seed: int = 0):
    """NSGA-II or NSGA-III, identical in everything except survival selection.

    Same population size, sampling, repair, crossover and mutation. The two differ
    only in how they thin a merged population: NSGA-II by crowding distance within
    a front, NSGA-III by niching against reference directions. Keeping everything
    else fixed is what makes the comparison in notebook 03 attributable to the
    algorithm rather than to its operators.
    """
    shared = dict(
        pop_size=cfg.pop_size,
        sampling=DirichletSampling(cfg.w_max, seed=seed),
        repair=SimplexRepair(cfg.w_max),
        crossover=SBX(eta=15, prob=0.9),
        mutation=PM(eta=20),
        eliminate_duplicates=True,
    )
    if cfg.algorithm == "nsga2":
        return NSGA2(**shared)
    if cfg.algorithm == "nsga3":
        ref_dirs = get_reference_directions("das-dennis", 3,
                                            n_partitions=cfg.ref_dirs_partitions)
        return NSGA3(ref_dirs=ref_dirs, **shared)
    if cfg.algorithm == "smsemoa":
        return SMSEMOA(**shared)
    if cfg.algorithm == "spea2":
        return SPEA2(**shared)
    raise ValueError(f"unknown algorithm {cfg.algorithm!r}; "
                     f"use one of {', '.join(ALGORITHMS)}")


#: Each name here is an algorithm some paper in the related-work review argues for
#: over NSGA-II, so each is a question a reviewer of this paper can legitimately
#: ask. Testing them on this problem answers all of them with one experiment.
#:
#:   nsga3    Martinez-Barbero et al. (2026), ahead of NSGA-II on all three
#:            objectives of their tri-objective ESG problem
#:   smsemoa  Lara Moreno & Hernandez Castellanos (2024), reported as consistently
#:            outperforming NSGA-II (though their own Table 2 partly contradicts it)
#:   spea2    Kaucic et al. (2019), carried alongside NSGA-II throughout
#:
#: ev-MOGA, which Garcia-Bernabeu et al. (2024) prefer, has no pymoo implementation.
#: It is epsilon-dominance based, so SMS-EMOA is the nearest available stand-in --
#: a substitution the paper should state rather than quietly treat as equivalent.
#:
#: NOT TESTED, and the reasons are worth keeping explicit, because "why not MOEA/D"
#: is the first question a reviewer will ask (pymoo 0.6.2 ships all of these):
#:
#:   moead    DECOMPOSITION, the one real paradigm gap. NSGA-III is reference-POINT
#:            based, which is adjacent but not the same thing, so the four tested arms
#:            cover dominance (nsga2, spea2), indicator (smsemoa) and reference points
#:            (nsga3) and leave scalarising decomposition untouched. Zhang & Li (2007)
#:            is the second most-cited MOEA after NSGA-II. Published benchmarks report
#:            MOEA/D converging well but MISSING THE EXTREME REGIONS of the front --
#:            which on this problem is not a detail: the hypervolume box is deliberately
#:            wide (config.py), so lost extremes cost measured HV directly, and the
#:            knee is selected from the front's shape. Worth running for coverage of
#:            the paradigm, with a prediction recorded first: lower HV, smaller front.
#:   age2     GEOMETRY-ADAPTIVE (Panichella 2022). Estimates the front's curvature
#:            instead of assuming it. This is the one with explanatory value rather
#:            than coverage value: nsga3 is behind on all three criteria in every run,
#:            and the Das-Dennis directions it uses assume a simplex-like front. If
#:            age2 recovers what nsga3 loses, the reason nsga3 fails HERE is front
#:            geometry, which is a mechanism and not just an observation.
#:   ctaea    CONSTRAINED-SPECIALIST (Li et al. 2019). This problem carries a real
#:            inequality constraint -- the turnover cap -- and that constraint is what
#:            produced the whole mess in VERDICT.md 9d. An algorithm built for
#:            constrained multi-objective problems is apt for exactly that reason.
#:   rvea     Reference-vector guided; overlaps nsga3's paradigm, so it adds the least.
#:
#: Adding one is a one-line change here plus a branch in build_algorithm. The cost is
#: the comparison re-run, and it must be the CONTROLLED one (compare_controlled.py) --
#: a chained run cannot decide anything (9d), and the gate refuses to let it.
ALGORITHMS = ("nsga2", "nsga3", "smsemoa", "spea2")


def run_nsga2(mu, Sigma, c, cfg: Config, seed: int = 0, w_prev=None,
              box=None, track_every: int = 0) -> NSGAResult:
    """One multi-objective run, using whichever algorithm the Config names.

    Keeps the historical name so the notebooks and the walk-forward need no change
    when the algorithm is switched -- an ablation stays a Config and nothing else.
    """
    problem = ESGPortfolioProblem(mu, Sigma, c, cfg, w_prev=w_prev)
    algorithm = build_algorithm(cfg, seed)
    cb = HypervolumeTracker(box, track_every) if (track_every and box is not None) else None
    # pymoo installs its own no-op Callback by default; passing callback=None
    # replaces it with None and then calls it, so only pass the key when tracking.
    extra = {"callback": cb} if cb is not None else {}
    res = pymoo_minimize(problem, algorithm, ("n_gen", cfg.n_gen), seed=seed,
                         verbose=False, **extra)
    W = repair_weights(np.atleast_2d(res.X), cfg.w_max)
    hist = pd.DataFrame(cb.rows).assign(seed=seed) if cb else None
    return NSGAResult(W=W, F=np.atleast_2d(res.F), pop_F=res.pop.get("F"),
                      history=hist, seed=seed)


def front_frame(W, F, tickers, cfg: Config) -> pd.DataFrame:
    """Objectives -> the quantities a human reads."""
    ret, var, carb = -F[:, 0], F[:, 1], F[:, 2]
    vol = np.sqrt(var)
    df = pd.DataFrame({
        "ann_return": ret, "ann_vol": vol, "ann_var": var,
        "sharpe": sharpe(ret, vol, cfg.risk_free), "carbon": carb,
        "n_holdings": (W > 1e-6).sum(axis=1),
    })
    return df.join(pd.DataFrame(W, columns=[f"w_{t}" for t in tickers]))


def pool_fronts(results) -> tuple[np.ndarray, np.ndarray]:
    """Non-dominated set across several seeds' fronts."""
    F = np.vstack([r.F for r in results])
    W = np.vstack([r.W for r in results])
    nd = NonDominatedSorting().do(F, only_non_dominated_front=True)
    return F[nd], W[nd]
