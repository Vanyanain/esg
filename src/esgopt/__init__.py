"""ESG-constrained portfolio optimization: tri-objective NSGA-II on Indian equities.

The pipeline the notebooks drive. Everything is a pure function of a Config plus
data, so an ablation is a Config and nothing else.
"""
from __future__ import annotations

from .carbon_panel import PANEL_FILE, CarbonPanel, load_carbon_panel
from .config import Config
from .constituents import ConstituentHistory, load_constituents
from .data import (load_all, load_carbon, load_prices, load_prices_asof,
                   load_universe, tradeable, window)
from .estimators import daily_returns, estimate
from .frontier import (MIN_FRONTIER_POINTS, MIN_FRONTIER_SPAN, carbon_sharpe_frontier,
                       exchange_rate, knee_index)
from .metrics import MAX_HV, REF_POINT, delta_hv, hypervolume, igd, normalise, objective_box
from .optimizer import (DirichletSampling, ESGPortfolioProblem, HypervolumeTracker,
                        NSGAResult, SimplexRepair, build_algorithm, front_frame,
                        pool_fronts, run_nsga2)
from .portfolio import (backtest, evaluate_oos, max_drawdown, portfolio_daily,
                        portfolio_objectives, repair_weights, sharpe, turnover)
from .algorithm_gate import (ALPHA, MARGIN, MAX_RUNTIME_RATIO, MIN_FOLDS_AHEAD,
                             Criterion, Verdict, evaluate, paired, render)
from .baselines import equal_weight, max_sharpe
from .benchmark import INDEX_LABEL, index_metrics, load_index
from .costs import DEFAULT_ONE_WAY_BPS, apply_costs, charge, cost_sweep
from .walkforward import carbon_asof, fold_inputs, make_folds, run_fold, run_walkforward
from . import paths, plotting

__version__ = "0.1.0"

__all__ = [
    "Config", "paths", "plotting",
    "load_all", "load_prices", "load_prices_asof", "load_universe", "load_carbon",
    "window", "tradeable",
    "estimate", "daily_returns",
    "repair_weights", "portfolio_objectives", "portfolio_daily", "sharpe",
    "max_drawdown", "turnover", "backtest", "evaluate_oos",
    "equal_weight", "max_sharpe",
    "load_index", "index_metrics", "INDEX_LABEL",
    "apply_costs", "cost_sweep", "charge", "DEFAULT_ONE_WAY_BPS",
    "SimplexRepair", "DirichletSampling", "ESGPortfolioProblem", "HypervolumeTracker",
    "NSGAResult", "run_nsga2", "build_algorithm", "front_frame", "pool_fronts",
    "knee_index", "carbon_sharpe_frontier", "exchange_rate",
    "MIN_FRONTIER_POINTS", "MIN_FRONTIER_SPAN",
    "REF_POINT", "MAX_HV", "objective_box", "normalise", "hypervolume", "igd", "delta_hv",
    "make_folds", "fold_inputs", "run_fold", "run_walkforward", "carbon_asof",
    "CarbonPanel", "load_carbon_panel", "PANEL_FILE",
    "ConstituentHistory", "load_constituents",
    "MARGIN", "ALPHA", "MIN_FOLDS_AHEAD", "MAX_RUNTIME_RATIO",
    "Criterion", "Verdict", "paired", "evaluate", "render",
]
