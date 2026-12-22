"""Expected returns and a covariance matrix you can actually optimise against."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf, empirical_covariance

from .config import Config


def estimate(px_win: pd.DataFrame, cfg: Config):
    """Returns (daily returns, mu, Sigma, Ledoit-Wolf shrinkage intensity).

    The sample covariance of 49 assets holds 1,225 distinct numbers estimated
    from ~750 training days: noise dressed as signal, which the optimizer then
    exploits. Ledoit-Wolf shrinks it toward a structured target with the
    intensity chosen analytically.
    """
    rets = px_win.ffill().pct_change().dropna(how="any")
    mu = rets.mean() * cfg.trading_days

    how = getattr(cfg, "cov_estimator", "ledoit_wolf")
    if how == "ledoit_wolf":
        lw = LedoitWolf().fit(rets.values)
        cov, shrink = lw.covariance_, float(lw.shrinkage_)
    elif how == "sample":
        # empirical_covariance, NOT np.cov: this is the exact matrix LedoitWolf shrinks
        # (same ddof=0 normalisation), so the two arms differ by the shrinkage step and
        # by nothing else. np.cov defaults to ddof=1 and would smuggle a second, tiny
        # difference into a comparison whose whole point is to isolate one.
        cov, shrink = empirical_covariance(rets.values), 0.0
    else:
        raise ValueError(
            f"cov_estimator must be 'ledoit_wolf' or 'sample', got {how!r}")

    Sigma = pd.DataFrame(
        cov * cfg.trading_days, index=rets.columns, columns=rets.columns
    )

    mu_how = getattr(cfg, "mu_estimator", "sample")
    if mu_how == "sample":
        mu_shrink = 0.0
    elif mu_how == "jorion":
        mu, mu_shrink = _jorion(rets, mu, Sigma, cfg)
    else:
        raise ValueError(
            f"mu_estimator must be 'sample' or 'jorion', got {mu_how!r}")

    # Carried as metadata rather than a fifth return value: estimate() has two callers
    # that unpack exactly four, one of them inside notebook 01, and widening the
    # signature would invalidate a result that has already been run and reported.
    mu.attrs["mu_shrinkage"] = float(mu_shrink)
    return rets, mu, Sigma, shrink


def _jorion(rets: pd.DataFrame, mu_ann: pd.Series, Sigma_ann: pd.DataFrame,
            cfg: Config):
    """Jorion (1986) Bayes-Stein shrinkage of mu toward the minimum-variance mean.

        mu_0   = (1' S^-1 mu) / (1' S^-1 1)            the MVP's own mean return
        lambda = (N+2) / [ (N+2) + T (mu-mu_0)' S^-1 (mu-mu_0) ]
        mu_BS  = (1-lambda) mu + lambda mu_0

    The quadratic form must be evaluated at the SAME frequency as T, so the whole
    calculation is done on the daily scale -- mu and Sigma arrive annualised, and
    dividing both by trading_days leaves a form that is off by exactly that factor
    otherwise. The shrinkage weight itself is scale-free, so it is applied to the
    annualised mu and the annualised target afterwards.

    pinv, not inv: with the sample covariance arm the matrix can be near-singular
    when the training window is short relative to the universe, and a LinAlgError
    there would be a crash rather than a result.
    """
    T, N = rets.shape
    mu_d = mu_ann.values / cfg.trading_days
    S_d = Sigma_ann.values / cfg.trading_days
    Sinv = np.linalg.pinv(S_d)
    one = np.ones(N)
    denom = float(one @ Sinv @ one)
    if not np.isfinite(denom) or denom <= 0:
        return mu_ann, 0.0
    mu0_d = float(one @ Sinv @ mu_d) / denom
    d = mu_d - mu0_d
    q = float(d @ Sinv @ d)
    if not np.isfinite(q) or q < 0:
        return mu_ann, 0.0
    lam = (N + 2) / ((N + 2) + T * q)
    lam = float(np.clip(lam, 0.0, 1.0))
    mu_bs = (1.0 - lam) * mu_ann + lam * (mu0_d * cfg.trading_days)
    return mu_bs, lam


def daily_returns(px_win: pd.DataFrame) -> pd.DataFrame:
    return px_win.ffill().pct_change().dropna(how="any")
