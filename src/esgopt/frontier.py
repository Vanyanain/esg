"""Reading a front: the knee, the carbon-Sharpe staircase, and what it costs."""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_FRONTIER_POINTS = 10      # a slope through three points is not a slope
MIN_FRONTIER_SPAN = 0.25      # ...nor is one fitted across 5% of the carbon range


def knee_index(F: np.ndarray) -> int:
    """Closest point to the ideal corner, after min-max normalising each objective.

    A defensible default choice, not an optimal one: no point on a Pareto front
    is "the" right answer.
    """
    lo, hi = F.min(axis=0), F.max(axis=0)
    Z = (F - lo) / np.maximum(hi - lo, 1e-15)
    return int(np.argmin(np.linalg.norm(Z, axis=1)))


def carbon_sharpe_frontier(front: pd.DataFrame) -> np.ndarray:
    """The (low carbon, high Sharpe) non-dominated staircase.

    A portfolio survives only if nothing with LESS carbon also has MORE Sharpe.
    Sweep in ascending carbon and keep each point that beats everything cleaner
    than it. (Sweeping the other way keeps points that beat everything DIRTIER
    than them, which is the opposite set and flips the sign of the slope.)
    """
    pts = front[["carbon", "sharpe"]].sort_values("carbon").values
    keep, best = [], -np.inf
    for x, y in pts:
        if y > best:
            keep.append((x, y)); best = y
    return np.array(keep)


def exchange_rate(front: pd.DataFrame) -> dict:
    """What decarbonisation costs, in Sharpe points, along the frontier.

    A POSITIVE slope is the expected case: giving up carbon gives up Sharpe.
    A negative slope says the cleaner portfolios also earned more - possible,
    and over 2016-2026 in India not even unlikely, but worth stating plainly
    rather than burying.

    The slope is quoted per 100 units of carbon intensity, so it extrapolates
    whenever the frontier is short. Out of sample the staircase can collapse to
    a handful of points over a narrow carbon band, and a least-squares slope
    through those, scaled to 100 units, gives numbers like +13.9 that are
    arithmetic rather than economics. The fit is therefore refused unless the
    frontier has at least MIN_FRONTIER_POINTS points AND spans at least
    MIN_FRONTIER_SPAN of the front's own carbon range. A refused fold returns
    NaN and is counted, never quietly averaged in.
    """
    eff = carbon_sharpe_frontier(front)
    carbon_range = float(front["carbon"].max() - front["carbon"].min())
    span = float(eff[:, 0].max() - eff[:, 0].min()) if len(eff) > 1 else 0.0
    span_frac = span / carbon_range if carbon_range > 0 else 0.0

    out = {
        "efficient_points": eff, "n_efficient": len(eff),
        "frontier_span": span, "frontier_span_frac": span_frac,
        "lowest_carbon": {"carbon": float(eff[0, 0]), "sharpe": float(eff[0, 1])} if len(eff) else {"carbon": np.nan, "sharpe": np.nan},
        "highest_sharpe": {"carbon": float(eff[-1, 0]), "sharpe": float(eff[-1, 1])} if len(eff) else {"carbon": np.nan, "sharpe": np.nan},
    }
    if len(eff) < MIN_FRONTIER_POINTS or span_frac < MIN_FRONTIER_SPAN:
        return {**out, "slope_sharpe_per_unit_carbon": np.nan,
                "sharpe_cost_per_100_carbon": np.nan, "intercept": np.nan,
                "fit_refused": True}

    slope, intercept = np.polyfit(eff[:, 0], eff[:, 1], 1)
    return {**out, "slope_sharpe_per_unit_carbon": float(slope),
            "sharpe_cost_per_100_carbon": float(slope * 100),
            "intercept": float(intercept), "fit_refused": False}
