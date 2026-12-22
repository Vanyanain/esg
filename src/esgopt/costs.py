"""Transaction costs charged on measured turnover.

Reporting turnover without ever charging it invites the obvious objection, and the
objection has teeth here: the three strategies trade at very different rates, so
whichever looks best gross need not stay best net.

Turnover is `sum |w_new - w_old|`, which counts the sell and the buy on both sides
of a switch, so a complete change of portfolio is 2.0. Cost is therefore charged as
turnover x one-way rate, not turnover x round-trip rate, which would double-count.

Costs are charged once per fold, at the annual rebalance, which is the frequency the
walk-forward actually rebalances at. Drift inside a test window is not charged: under
the "fixed" convention weights are restored daily, and charging that would price a
rebalancing frequency no part of this study recommends. Ablation A4 shows the
convention moves results very little, so the omission is small -- but it is an
omission, and the paper says so rather than leaving the reader to find it.

Indian large-cap one-way all-in cost -- brokerage, STT, exchange and regulatory fees,
stamp duty, GST and market impact -- sits in the region of 20 to 30 bps. The default
below is deliberately at the pessimistic end of that, and the report spans 10 to 100
bps so the conclusion can be read off at whatever rate a reviewer prefers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

DEFAULT_ONE_WAY_BPS = 30.0
REPORT_BPS = (0.0, 10.0, 25.0, 50.0, 100.0)


def charge(turnover, one_way_bps: float = DEFAULT_ONE_WAY_BPS):
    """Annual cost as a return drag, from turnover and a one-way rate in bps."""
    return np.asarray(turnover, dtype=float) * (one_way_bps / 10_000.0)


def apply_costs(frame: pd.DataFrame, cfg: Config,
                one_way_bps: float = DEFAULT_ONE_WAY_BPS,
                turnover_col: str = "turnover",
                return_col: str = "oos_ann_return",
                vol_col: str = "oos_ann_vol") -> pd.DataFrame:
    """Add net-of-cost return and Sharpe columns.

    A NaN turnover -- the first fold, where there is no previous holding, and the
    index benchmark, which has no weights here -- stays NaN rather than becoming a
    zero charge, so an unmeasured cost never reads as a free one.
    """
    out = frame.copy()
    cost = charge(out[turnover_col], one_way_bps)
    out["cost_bps"] = one_way_bps
    out["cost_drag"] = cost
    out["net_ann_return"] = out[return_col] - cost
    out["net_sharpe"] = (out["net_ann_return"] - cfg.risk_free) / out[vol_col].clip(lower=1e-12)
    return out


def cost_sweep(frame: pd.DataFrame, cfg: Config, bps=REPORT_BPS,
               by: str = "strategy") -> pd.DataFrame:
    """Mean net Sharpe per strategy across a range of cost assumptions.

    The useful question is not what the Sharpe is at one rate but at what rate, if
    any, the ranking changes. A table makes that readable; a single number hides it.
    """
    rows = []
    for b in bps:
        netted = apply_costs(frame, cfg, one_way_bps=b)
        for name, g in netted.groupby(by):
            rows.append({by: name, "cost_bps": b,
                         "turnover": g["turnover"].mean(),
                         "net_sharpe": g["net_sharpe"].mean()})
    return (pd.DataFrame(rows)
            .pivot(index=by, columns="cost_bps", values="net_sharpe")
            .sort_values(0.0, ascending=False))
