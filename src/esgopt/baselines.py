"""The two portfolios a practitioner would actually hold today."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize as scipy_minimize

from .config import Config
from .portfolio import repair_weights


def equal_weight(tickers, w_max) -> pd.Series:
    """1/N. Famously hard to beat out of sample, because it estimates nothing."""
    w = pd.Series(1.0 / len(tickers), index=list(tickers))
    return pd.Series(repair_weights(w.values, w_max)[0], index=w.index)


def max_sharpe(mu, Sigma, cfg: Config, carbon_vec=None, carbon_cap=None) -> pd.Series:
    """SLSQP max-Sharpe, long-only, per-asset cap, optional hard carbon cap.

    With a carbon cap this is the classical constrained approach: optimise one
    objective and push ESG into a constraint. One cap gives one portfolio; the
    Pareto front gives the whole menu and the exchange rate along it.
    """
    tickers = list(mu.index)
    n = len(tickers)
    m, S = mu.values, Sigma.values

    def neg_sharpe(w):
        vol = np.sqrt(max(w @ S @ w, 1e-16))
        return -(w @ m - cfg.risk_free) / vol

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    if carbon_cap is not None:
        cv = np.asarray(carbon_vec)
        cons.append({"type": "ineq", "fun": lambda w, cv=cv: carbon_cap - w @ cv})

    best, best_val = None, np.inf
    for x0 in (np.full(n, 1.0 / n), repair_weights(np.argsort(np.argsort(m)) + 1.0, cfg.w_max)[0]):
        res = scipy_minimize(neg_sharpe, x0, method="SLSQP",
                             bounds=[(0.0, cfg.w_max)] * n, constraints=cons,
                             options={"maxiter": 500, "ftol": 1e-10})
        if res.success and res.fun < best_val:
            best, best_val = res.x, res.fun
    if best is None:
        raise RuntimeError("SLSQP failed on every start")

    w = np.clip(best, 0, cfg.w_max)
    w = w / w.sum()
    return pd.Series(w, index=tickers)
