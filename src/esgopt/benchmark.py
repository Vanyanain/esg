"""The NIFTY 50 index as a market benchmark.

Every out-of-sample study in the related-work review reports against a market
benchmark, and the closest Indian prior work uses this one. Reporting only
against 1/N and a capped max-Sharpe portfolio leaves open the question a
reviewer asks first: would an index fund have beaten this?

The index is carried as an external return series, not as a portfolio of the
cached universe. Its constituents and float-adjusted weights move through the
period, so it cannot be reconstructed from 49 price series -- and pretending
otherwise would quietly reintroduce the survivorship problem the as-of universe
exists to remove. Carbon and turnover are left undefined for it rather than
guessed: the carbon of the real index depends on weights this project does not have.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data import window, window_with_lead
from .paths import RAW
from .portfolio import max_drawdown

INDEX_FILE = "nifty50_index.parquet"
INDEX_LABEL = "NIFTY 50 index"


def load_index(path: Path | None = None) -> pd.Series | None:
    """The cached index level, or None when it has not been fetched."""
    path = path or RAW / INDEX_FILE
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    s = df.iloc[:, 0]
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def index_metrics(index_px: pd.Series, fold: dict, cfg: Config,
                  min_coverage: float = 0.95) -> dict | None:
    """Realised performance of the index over one fold's test window.

    Returns None rather than a number when the window is too sparse, so a gap in
    the index series shows up as an absent benchmark instead of a quiet distortion.
    """
    px = window_with_lead(index_px, fold["test_start"], fold["test_end"]).dropna()
    if len(px) < 2:
        return None
    expected = window_with_lead(index_px, fold["test_start"], fold["test_end"])
    if len(px) / max(len(expected), 1) < min_coverage:
        return None

    daily = px.pct_change().dropna()
    ann_ret = float(daily.mean() * cfg.trading_days)
    ann_vol = float(daily.std(ddof=1) * np.sqrt(cfg.trading_days))
    return {
        "strategy": INDEX_LABEL,
        "is_sharpe": float("nan"),            # nothing is fitted, so there is no in-sample
        "oos_ann_return": ann_ret,
        "oos_ann_vol": ann_vol,
        "oos_ann_var": ann_vol ** 2,
        "oos_sharpe": float((ann_ret - cfg.risk_free) / max(ann_vol, 1e-12)),
        "oos_max_drawdown": max_drawdown(daily),
        "carbon": float("nan"),               # needs the index's own weights
        "turnover": float("nan"),
        "n_holdings": 50,
        "daily": daily,
    }
