"""Weights, the three objectives, and what a portfolio did when it was held."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config


def repair_weights(X: np.ndarray, w_max: float, iters: int = 64) -> np.ndarray:
    """Project rows of X onto {w >= 0, sum w = 1, w <= w_max}. Idempotent.

    Clip to the cap, renormalise, redistribute the excess into the remaining
    headroom. Terminates because total headroom exceeds the excess whenever
    w_max * N >= 1, so the optimizer never evaluates an infeasible portfolio.
    """
    W = np.clip(np.atleast_2d(np.asarray(X, dtype=float)), 0.0, None)
    n = W.shape[1]
    if w_max * n < 1.0:
        raise ValueError(f"w_max={w_max} x N={n} < 1: the simplex and the cap are incompatible")
    tot = W.sum(axis=1, keepdims=True)
    W = np.where(tot <= 0, 1.0 / n, W)          # a degenerate candidate becomes equal weight
    W = W / W.sum(axis=1, keepdims=True)
    for _ in range(iters):
        over = W > w_max + 1e-12
        if not over.any():
            break
        excess = np.where(over, W - w_max, 0.0).sum(axis=1, keepdims=True)
        W = np.where(over, w_max, W)
        room = np.where(over, 0.0, w_max - W)
        W = W + room / np.maximum(room.sum(axis=1, keepdims=True), 1e-15) * excess
    return W


def portfolio_objectives(W, mu, Sigma, c):
    """Vectorised over rows of W. Returns (expected return, variance, carbon)."""
    W = np.atleast_2d(W)
    mu, c = np.asarray(mu), np.asarray(c)
    S = np.asarray(Sigma)
    return W @ mu, np.einsum("ij,jk,ik->i", W, S, W), W @ c


def sharpe(ret, vol, rf):
    return (np.asarray(ret) - rf) / np.maximum(np.asarray(vol), 1e-12)


def max_drawdown(daily: pd.Series) -> float:
    """Worst peak-to-trough fall. The number that makes investors abandon a strategy."""
    curve = (1.0 + daily).cumprod()
    return float((curve / curve.cummax() - 1.0).min())


def turnover(w_new: pd.Series, w_old: pd.Series | None) -> float:
    if w_old is None:
        return float("nan")
    a, b = w_new.align(w_old, fill_value=0.0)
    return float(np.abs(a - b).sum())


def portfolio_daily(W: np.ndarray, R: np.ndarray, rebalance: str = "fixed") -> np.ndarray:
    """Daily portfolio returns, days x n_portfolios.

    rebalance="fixed"    weights are restored every day. Simple, and what most
                         mean-variance papers silently assume.
    rebalance="buyhold"  weights drift with prices after the initial purchase.
                         This is what an investor who does nothing actually gets,
                         and it is the honest comparison for a once-a-year rebalance.
    """
    if rebalance == "fixed":
        return R @ W.T
    if rebalance == "buyhold":
        growth = np.cumprod(1.0 + R, axis=0)        # days x N
        value = growth @ W.T                        # days x P, value of 1 unit bought at w
        prev = np.vstack([np.ones((1, value.shape[1])), value[:-1]])
        return value / prev - 1.0
    raise ValueError(f"unknown rebalance mode: {rebalance!r}")


def backtest(w: pd.Series, rets: pd.DataFrame, cfg: Config, rebalance: str = "fixed") -> dict:
    """Hold one portfolio through the window and measure what actually happened."""
    cols = [t for t in w.index if t in rets.columns]
    P = portfolio_daily(np.atleast_2d(w[cols].values), rets[cols].values, rebalance)
    daily = pd.Series(P[:, 0], index=rets.index)
    ann_ret = float(daily.mean() * cfg.trading_days)
    ann_vol = float(daily.std(ddof=1) * np.sqrt(cfg.trading_days))
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "ann_var": ann_vol ** 2,
        "sharpe": float((ann_ret - cfg.risk_free) / max(ann_vol, 1e-12)),
        "max_drawdown": max_drawdown(daily),
        "daily": daily,
    }


def evaluate_oos(W: np.ndarray, rets_test: pd.DataFrame, cfg: Config,
                 rebalance: str = "fixed") -> pd.DataFrame:
    """Hold every row of W fixed through the test window. Vectorised over portfolios."""
    P = portfolio_daily(np.atleast_2d(W), rets_test.values, rebalance)
    ann_ret = P.mean(axis=0) * cfg.trading_days
    ann_vol = P.std(axis=0, ddof=1) * np.sqrt(cfg.trading_days)
    curve = np.cumprod(1.0 + P, axis=0)
    mdd = (curve / np.maximum.accumulate(curve, axis=0) - 1.0).min(axis=0)
    return pd.DataFrame({
        "ann_return": ann_ret, "ann_vol": ann_vol, "ann_var": ann_vol ** 2,
        "sharpe": sharpe(ann_ret, ann_vol, cfg.risk_free), "max_drawdown": mdd,
    })
