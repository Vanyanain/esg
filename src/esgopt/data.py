"""Prices, universe and carbon intensity, with the provenance of each."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .carbon_panel import load_carbon_panel
from .paths import DATA, RAW


def load_prices(path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Cached daily adjusted closes, plus the manifest saying when they were fetched."""
    path = path or RAW / "prices_nifty50.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run:  python scripts/fetch_prices.py")
    px = pd.read_parquet(path).sort_index()
    px.index = pd.to_datetime(px.index)
    manifest = json.loads((path.parent / "prices_manifest.json").read_text())
    return px, manifest


def load_prices_asof(main_path: Path | None = None,
                     extra_path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """The main price cache widened with the names only an as-of universe needs.

    Deliberately not the default and deliberately two files. Every number in
    `results/` was produced from `prices_nifty50.parquet` alone; widening that
    file in place would change which tickers clear the coverage filter and move
    results that are meant to be fixed. A run opts in by calling this instead.

    Returns the combined frame and a manifest carrying both halves' provenance.
    """
    main, manifest = load_prices(main_path)
    extra_path = extra_path or RAW / "prices_asof_extra.parquet"
    if not extra_path.exists():
        raise FileNotFoundError(
            f"{extra_path} not found. Run:  python scripts/fetch_asof_prices.py")
    extra = pd.read_parquet(extra_path)
    extra.index = pd.to_datetime(extra.index)

    overlap = sorted(set(main.columns) & set(extra.columns))
    if overlap:
        extra = extra.drop(columns=overlap)        # the main cache wins, always

    px = pd.concat([main, extra.reindex(main.index)], axis=1).sort_index(axis=1)
    extra_manifest = json.loads((extra_path.parent / "prices_asof_manifest.json").read_text())

    # Carry the flat keys every consumer of load_prices() already reads, so that
    # switching to this function does not break provenance reporting. The nested
    # halves stay available under "main" and "asof_extra" for anything that needs to
    # distinguish them. `dropped` is the union: a name absent from BOTH caches is
    # absent from the study, and that is the list a reader of the paper needs.
    dropped = sorted({*(manifest.get("dropped") or []), *(extra_manifest.get("dropped") or [])}
                     - set(px.columns))
    return px, {
        "fetched_on": max(manifest.get("fetched_on", ""), extra_manifest.get("fetched_on", "")),
        "source": manifest.get("source", ""),
        "start": manifest.get("start"), "end": manifest.get("end"),
        "n_tickers": int(px.shape[1]), "n_days": int(px.shape[0]),
        "first_day": manifest.get("first_day"), "last_day": manifest.get("last_day"),
        "dropped": dropped,
        "universe_basis": "as-of index membership (49 current + 30 historical names)",
        "main": manifest, "asof_extra": extra_manifest,
        "n_tickers_combined": int(px.shape[1]),
    }


def load_universe(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "universe_nifty50.csv")


def load_carbon(universe: pd.DataFrame, data_dir: Path | None = None) -> tuple[pd.Series, str, bool]:
    """Carbon intensity per ticker, in tCO2e per crore of revenue (Scope 1 + 2).

    Firm-level BRSR data is preferred whenever it exists. Sector priors are a
    labelled fallback so the pipeline is runnable before extraction is finished.
    Returns (series, provenance string, is_real).
    """
    data_dir = data_dir or DATA
    firm_file = data_dir / "carbon_intensity_brsr.csv"
    sector = (pd.read_csv(data_dir / "carbon_intensity_placeholder.csv")
                .set_index("carbon_bucket")["intensity_tco2e_per_cr_revenue"])
    by_sector = universe.set_index("ticker")["carbon_bucket"].map(sector)

    if firm_file.exists():
        firm = pd.read_csv(firm_file).set_index("ticker")["intensity_tco2e_per_cr_revenue"]
        c = firm.reindex(universe["ticker"].values)
        n_missing = int(c.isna().sum())
        c = c.fillna(by_sector)
        src = ("BRSR firm-level Scope 1+2"
               + (f"; {n_missing} names filled from sector averages" if n_missing else ""))
        return c.astype(float), src, True

    return by_sector.astype(float), "PLACEHOLDER sector priors - NOT measured emissions", False


def load_all(data_dir: Path | None = None, asof: bool = True,
             panel: bool = True):
    """Prices and carbon, aligned to the tickers that have both.

    `asof=True` (the default since 12 Dec 2026) loads the widened price cache and
    the 84-name universe, which together let a fold hold the index as it stood at
    that fold's cut-off rather than today's index applied backwards. The narrow
    50-name path is kept as `asof=False` because every file in `results/` written
    before that date came from it, and those numbers should stay reproducible.

    The switch was made because the narrow universe was measured to carry three
    separate defects, not one: 33 firm-folds of survivorship, 25 of LOOK-AHEAD
    (holding ADANIENT in 2019, which the index admitted in 2022 on the strength of
    the performance being measured), and 8 of staleness. See docs/UNIVERSE_DEFECTS.md.

    `panel=True` (the default since 13 Dec 2026) returns a `CarbonPanel` rather than
    one static intensity per firm. The walk-forward then asks it for the figures
    published by each fold's training cut-off, so a fold reads only emissions a
    portfolio manager could have known. A single vector cannot do that: it carries
    every firm's latest disclosure into folds that ended years before it was filed,
    and it carries it into the one objective the baselines do not optimise. The
    panel machinery was written for this and sat unused -- nothing in the project
    ever constructed a CarbonPanel, so every result to date ran on static priors.

    `panel=False` returns the static vector, kept so the pre-13-Dec results stay
    reproducible. Both paths return the same 6-tuple, and `run_walkforward` tells
    them apart by type.
    """
    if asof:
        prices, manifest = load_prices_asof()
        universe = load_universe((data_dir or DATA) / "universe_asof.csv")
    else:
        prices, manifest = load_prices()
        universe = load_universe()
    # `load_carbon` returns the sector priors while no firm-level vector file
    # exists, and those priors are exactly what a CarbonPanel wants as its
    # fallback: the value a firm-year falls back to when no filing was public yet.
    priors, source, is_real = load_carbon(universe, data_dir)
    priors = priors.reindex(prices.columns).dropna()
    prices = prices[priors.index]

    if not panel:
        return prices, universe, priors, source, is_real, manifest

    carbon = load_carbon_panel(priors, priors.index, data_dir)
    return prices, universe, carbon, carbon.source, carbon.is_real, manifest


def window(px: pd.DataFrame, start, end) -> pd.DataFrame:
    return px.loc[str(start):str(end)]


def window_with_lead(px, start, end):
    """The window, plus the one observation immediately before it.

    Returns computed inside a window lose its first day: `pct_change` has nothing
    to difference the opening price against, so that row is dropped. For an
    estimation sample this costs nothing. For a *held* window it quietly deletes a
    day of performance, because the position is already on the books when the
    market opens -- weights are set from data through the training window's final
    close, so the first session's move is earned.

    The cost is not negligible. Across eight folds it discards eight trading days,
    and they are not random days: 3 January 2022 returned +1.57% on the index. With
    that day restored this study's 2022 NIFTY 50 return is +4.33%, against the +4.3%
    reported by Gaurav et al. (2025) for the same index and year. Without it, +2.72%.

    No look-ahead is introduced. The lead-in observation is the last price of the
    training window, already known at the moment the portfolio is formed.
    """
    upto = px.loc[:str(end)]
    pos = int(upto.index.searchsorted(pd.Timestamp(start)))
    return upto.iloc[max(pos - 1, 0):]


def tradeable(px_win: pd.DataFrame, min_coverage: float) -> list[str]:
    """Tickers that actually traded through the window.

    This is what keeps a 2017 IPO out of a 2016 training window, instead of
    silently forward-filling a price that did not exist.
    """
    cov = px_win.notna().mean()
    return sorted(cov[cov >= min_coverage].index)
