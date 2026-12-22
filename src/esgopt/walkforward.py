"""Train on an early window, test on the period after, roll forward, repeat."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baselines import equal_weight, max_sharpe
from .benchmark import INDEX_LABEL, index_metrics, load_index
from .carbon_panel import CarbonPanel
from .config import Config
from .constituents import ConstituentHistory, load_constituents
from .data import window_with_lead, tradeable, window
from .estimators import daily_returns, estimate
from .frontier import exchange_rate, knee_index
from .metrics import delta_hv, hypervolume, igd, objective_box
from .optimizer import front_frame, pool_fronts, run_nsga2
from .portfolio import backtest, evaluate_oos, portfolio_objectives, sharpe, turnover


def make_folds(cfg: Config) -> list[dict]:
    folds = []
    for y in range(cfg.first_test_year, cfg.last_test_year + 1):
        folds.append({
            "fold": len(folds) + 1,
            "test_year": y,
            "train_start": f"{y - cfg.train_years}-01-01",
            "train_end":   f"{y - 1}-12-31",
            "test_start":  f"{y}-01-01",
            "test_end":    f"{y + cfg.test_years - 1}-12-31",
        })
    return folds


def carbon_asof(carbon, date) -> pd.Series:
    """The carbon vector a fold is allowed to see.

    A plain Series is already a single point in time -- that is Phase 1, and it
    carries look-ahead by construction. A CarbonPanel is asked for the figures
    that had been published by `date`.

    Checked with isinstance rather than hasattr: pd.Series has its own unrelated
    .asof method, so duck-typing here would silently reinterpret the Series as a
    time series indexed by date and return a single float.
    """
    return carbon.asof(date) if isinstance(carbon, CarbonPanel) else carbon


def fold_inputs(fold: dict, prices: pd.DataFrame, carbon, cfg: Config,
                constituents: ConstituentHistory | None = None):
    """Everything a fold needs, with the universe restricted to names that traded
    through BOTH windows. Nothing here may look at the test window's returns.

    `constituents`, once it holds a real membership history, also restricts the
    universe to the index as it stood at the end of training -- which is what
    removes the survivorship bias rather than merely documenting it."""
    px_tr = window(prices, fold["train_start"], fold["train_end"])
    px_te = window_with_lead(prices, fold["test_start"], fold["test_end"])
    tickers = sorted(set(tradeable(px_tr, cfg.min_coverage)) & set(tradeable(px_te, cfg.min_coverage)))
    if constituents is not None and constituents.is_asof:
        tickers = sorted(set(tickers) & set(constituents.asof(fold["train_end"])))
    rets_tr, mu, Sigma, shrink = estimate(px_tr[tickers], cfg)
    rets_te = daily_returns(px_te[tickers])
    c = carbon_asof(carbon, fold["train_end"])[tickers]
    return tickers, rets_tr, rets_te, mu, Sigma, c, shrink


def run_fold(fold: dict, prices: pd.DataFrame, carbon, cfg: Config,
             w_prev: pd.Series | None = None, box=None, verbose: bool = True,
             rebalance: str = "fixed", track_every: int = 0,
             constituents: ConstituentHistory | bool | None = None,
             w_prev_by_strategy: dict[str, pd.Series] | None = None) -> dict:
    """One train-then-test fold: NSGA-II across seeds, baselines, front stability.

    Two different "previous portfolios" are in play and they must not be confused.
    `w_prev` is the knee held into this fold, and it is what the optimiser's
    turnover constraint binds against -- the rebalancing path actually being
    modelled. `w_prev_by_strategy` is each strategy's OWN last holding, and it is
    what the reported turnover is measured from. Using the knee for both makes
    every baseline's turnover read as the distance from the knee to that baseline,
    which is not trading anyone would do: 1/N holds constant weights and barely
    trades at all.
    """
    box = box if box is not None else objective_box(carbon, cfg)

    # The as-of restriction defaults ON. It used to be opt-in, and that was a trap:
    # the price cache was widened to 79 tickers so a fold COULD hold the index as it
    # stood, and a caller that forgot to pass this would instead offer every fold
    # every name that was ever a constituent -- look-ahead over 79 names, which is
    # worse than the 49-name snapshot it replaced. Pass constituents=False to opt out
    # and reproduce the pre-12-Dec-2026 numbers.
    if constituents is None:
        constituents = load_constituents()
    tickers, rets_tr, rets_te, mu, Sigma, c, shrink = fold_inputs(
        fold, prices, carbon, cfg, constituents or None)
    coverage = (carbon.coverage_asof(fold["train_end"])
                if isinstance(carbon, CarbonPanel) and carbon.is_real else None)

    wp = None
    if w_prev is not None:
        wp = w_prev.reindex(tickers).fillna(0.0).values     # names that left the universe drop out

    # --- NSGA-II, one run per seed ---------------------------------------
    results = [run_nsga2(mu, Sigma, c, cfg, seed=s, w_prev=wp, box=box, track_every=track_every)
               for s in cfg.seeds]
    F_pool, W_pool = pool_fronts(results)

    # --- front stability, per seed ---------------------------------------
    rows = []
    for r in results:
        oos = evaluate_oos(r.W, rets_te, cfg, rebalance)
        F_te = np.column_stack([-oos.ann_return.values, oos.ann_var.values, r.F[:, 2]])
        hv_tr, hv_te = hypervolume(r.F, box), hypervolume(F_te, box)
        rows.append({
            "seed": r.seed, "hv_train": hv_tr, "hv_test": hv_te,
            "delta_hv": delta_hv(hv_tr, hv_te),
            "igd_test_vs_train": igd(F_te, r.F, box),
            "front_size": len(r.F),
        })
    stability = pd.DataFrame(rows)

    # --- strategies, evaluated on the identical test window ---------------
    k = knee_index(F_pool)
    w_knee = pd.Series(W_pool[k], index=tickers)
    w_ew = equal_weight(tickers, cfg.w_max)
    cap = cfg.carbon_cap_fraction * float(w_ew @ c)
    w_cap = max_sharpe(mu, Sigma, cfg, carbon_vec=c.values, carbon_cap=cap)

    strategies = {"NSGA-II knee": w_knee, "1/N equal weight": w_ew,
                  "max-Sharpe, carbon cap": w_cap}
    strat_rows, daily = [], {}
    for name, w in strategies.items():
        bt = backtest(w, rets_te, cfg, rebalance)
        daily[name] = bt.pop("daily")
        ins_ret, ins_var, _ = portfolio_objectives(w.values, mu[tickers], Sigma.loc[tickers, tickers], c)
        strat_rows.append({
            "fold": fold["fold"], "test_year": fold["test_year"], "strategy": name,
            "is_sharpe": float(sharpe(ins_ret[0], np.sqrt(ins_var[0]), cfg.risk_free)),
            **{f"oos_{k2}": v for k2, v in bt.items()},
            "carbon": float(w @ c),
            "turnover": turnover(w, (w_prev_by_strategy or {}).get(name)),
            # A bare count at 1e-6 says 49 for a portfolio that is really about
            # fourteen names plus dust, which invites the objection that the result
            # is unimplementable. Counting at economically meaningful thresholds,
            # and recording the weight they carry, reports what the portfolio is.
            "n_holdings": int((w > 1e-6).sum()),
            "n_holdings_1pct": int((w >= 0.01).sum()),
            "n_holdings_2pct": int((w >= 0.02).sum()),
            "weight_in_2pct_names": float(w[w >= 0.02].sum()),
        })

    # the market benchmark, when its series has been cached
    idx = load_index()
    if idx is not None:
        m = index_metrics(idx, fold, cfg)
        if m is not None:
            daily[INDEX_LABEL] = m.pop("daily").reindex(rets_te.index)
            strat_rows.append({"fold": fold["fold"], "test_year": fold["test_year"], **m})

    xr_tr = exchange_rate(front_frame(W_pool, F_pool, tickers, cfg))
    oos_pool = evaluate_oos(W_pool, rets_te, cfg, rebalance)
    xr_te = exchange_rate(pd.DataFrame({"carbon": F_pool[:, 2], "sharpe": oos_pool.sharpe.values}))

    if verbose:
        print(f"  fold {fold['fold']} | test {fold['test_year']} | N={len(tickers):2d} "
              f"| delta={shrink:.2f} | front={len(F_pool):3d} "
              f"| dHV {stability.delta_hv.mean():+.3f} +/- {stability.delta_hv.std():.3f} "
              f"| knee OOS Sharpe {strat_rows[0]['oos_sharpe']:+.2f} "
              f"vs 1/N {strat_rows[1]['oos_sharpe']:+.2f}"
              + (f" | carbon {coverage['fraction_measured']:.0%} measured" if coverage else ""))

    histories = [r.history for r in results if r.history is not None]
    return {
        "fold": fold, "tickers": tickers, "shrinkage": shrink,
        "mu_shrinkage": float(getattr(mu, "attrs", {}).get("mu_shrinkage", 0.0)),
        "carbon_coverage": coverage,
        "F_train": F_pool, "W_train": W_pool, "box": box, "results": results,
        "stability": stability, "strategies": pd.DataFrame(strat_rows),
        "daily": pd.DataFrame(daily), "w_knee": w_knee,
        "w_by_strategy": {n: w for n, w in strategies.items()},
        "exchange_rate_train": xr_tr["sharpe_cost_per_100_carbon"],
        "exchange_rate_test": xr_te["sharpe_cost_per_100_carbon"],
        "n_efficient_train": xr_tr["n_efficient"],
        "n_efficient_test": xr_te["n_efficient"],
        "span_test": xr_te["frontier_span_frac"],
        "oos_front": oos_pool,
        "history": pd.concat(histories, ignore_index=True) if histories else None,
    }


def run_walkforward(prices, carbon, cfg: Config, verbose: bool = True, **kw) -> list[dict]:
    """Every fold in order, with the turnover cap binding against the previous knee."""
    box = kw.pop("box", None) or objective_box(carbon, cfg)
    out, w_prev, w_prev_by_strategy = [], None, None
    for fold in make_folds(cfg):
        res = run_fold(fold, prices, carbon, cfg, w_prev=w_prev, box=box,
                       verbose=verbose, w_prev_by_strategy=w_prev_by_strategy, **kw)
        out.append(res)
        w_prev = res["w_knee"]                         # binds the turnover constraint
        w_prev_by_strategy = res["w_by_strategy"]      # measures each strategy's own trading
    return out
