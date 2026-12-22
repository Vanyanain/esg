"""Firm-year carbon intensities, visible only once they were actually published.

Phase 1 ran on one static carbon vector. That is wrong twice over. A firm's
intensity moves year to year, so a single number cannot describe 2019 and 2026
at once. And the figure for a fiscal year is not public until the report is
filed, months after the year ends -- so a fold training on data up to
2018-12-31 that uses an intensity first disclosed in 2024 is reading the future.

That second error flatters the optimiser exactly where this project claims a
contribution: the carbon objective is the one the baselines do not optimise, so
look-ahead in the carbon column inflates the one axis the method is judged on.

This module is the contract for fixing it. The panel carries, per firm-year,
the raw Scope 1 and Scope 2 figures, the revenue they are divided by, and
`published_on` -- the date the number became public. `asof(date)` returns only
what a portfolio manager could have known on that date.

`published_on` is the honest mechanism, not a fixed lag. A uniform
"one-year lag" is a guess that is wrong in both directions: BRSR filings cluster
but do not coincide, and a firm that files late would still be read early.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DATA

#: The panel's columns and what each one means. `required` columns must be
#: present and non-null for a row to be usable; the rest are provenance that
#: makes a number checkable by someone who was not there when it was extracted.
SCHEMA: dict[str, dict] = {
    "ticker":            {"dtype": "str",   "required": True,  "unit": None,
                          "desc": "Yahoo symbol, matching data/universe_nifty50.csv"},
    "fiscal_year":       {"dtype": "str",   "required": True,  "unit": None,
                          "desc": "Indian FY label, e.g. 2023-24"},
    "fy_end":            {"dtype": "date",  "required": True,  "unit": None,
                          "desc": "Last day of that fiscal year, usually 31 March"},
    "scope1_tco2e":      {"dtype": "float", "required": True,  "unit": "tCO2e",
                          "desc": "BRSR Principle 6: direct emissions"},
    "scope2_tco2e":      {"dtype": "float", "required": True,  "unit": "tCO2e",
                          "desc": "BRSR Principle 6: purchased electricity, market or location based"},
    "revenue_cr":        {"dtype": "float", "required": True,  "unit": "INR crore",
                          "desc": "Turnover for the same fiscal year, same consolidation basis"},
    "intensity_tco2e_per_cr_revenue": {"dtype": "float", "required": True, "unit": "tCO2e/INR crore",
                          "desc": "Stored, not derived on load, so the validator can re-derive "
                                  "it and catch a mistyped revenue"},
    "revenue_tag":       {"dtype": "str",   "required": False, "unit": None,
                          "desc": "Which XBRL tag the denominator came from. The panel "
                                  "forces RevenueFromOperations wherever a filing tags it, "
                                  "because the objective compares intensity ACROSS firms and "
                                  "a mixture of gross turnover and net revenue would make "
                                  "part of that comparison accounting convention"},
    "intensity_scale":   {"dtype": "str",   "required": False, "unit": None,
                          "desc": "Which convention the filed intensity turned out to be in -- "
                                  "per_crore, per_million, per_lakh or per_rupee. The SEBI "
                                  "taxonomy mixes all four, and the same company switches "
                                  "between them across years, so the scale that reconciled is "
                                  "recorded rather than assumed"},
    "intensity_filed":   {"dtype": "float", "required": False, "unit": "tCO2e/INR crore",
                          "desc": "The intensity the company itself disclosed, kept for audit. "
                                  "It differs from the stored intensity exactly when the firm "
                                  "divided by something other than revenue from operations"},
    "published_on":      {"dtype": "date",  "required": True,  "unit": None,
                          "desc": "Date the report carrying this figure became public. "
                                  "This is what makes the panel free of look-ahead"},
    "scope2_basis":      {"dtype": "str",   "required": False, "unit": None,
                          "desc": "market | location -- they are not comparable across firms"},
    "consolidation":     {"dtype": "str",   "required": False, "unit": None,
                          "desc": "standalone | consolidated, matching revenue_cr"},
    "source_url":        {"dtype": "str",   "required": False, "unit": None,
                          "desc": "Link to the filing itself, not to a summary of it"},
    "source_page":       {"dtype": "str",   "required": False, "unit": None,
                          "desc": "Page or section, so a reviewer can find the number"},
    "extraction_method": {"dtype": "str",   "required": False, "unit": None,
                          "desc": "manual | parsed | vendor"},
    "notes":             {"dtype": "str",   "required": False, "unit": None,
                          "desc": "Restatements, scope changes, anything that breaks comparability"},
}

REQUIRED = [k for k, v in SCHEMA.items() if v["required"]]

#: The cells that say whether a row has been extracted yet. A skeleton row has all
#: of them blank and means "not done"; a row with some but not all is a half-finished
#: extraction, which is the one state that should stop a run.
DATA_COLS = ["scope1_tco2e", "scope2_tco2e", "revenue_cr",
             "intensity_tco2e_per_cr_revenue", "published_on"]
PANEL_FILE = "carbon_panel_brsr.csv"


@dataclass(frozen=True)
class CarbonPanel:
    """Firm-year intensities plus the sector priors used where a firm is missing."""

    frame: pd.DataFrame
    fallback: pd.Series          # sector-prior intensity per ticker
    tickers: tuple[str, ...]

    # ---- what a fold is allowed to see ---------------------------------
    def asof(self, date) -> pd.Series:
        """Intensity per ticker as known on `date`: the latest fiscal year whose
        report had been published by then, sector prior where there is none."""
        date = pd.Timestamp(date)
        visible = self.frame[self.frame["published_on"] <= date]
        c = pd.Series(np.nan, index=list(self.tickers), dtype=float)
        if not visible.empty:
            latest = (visible.sort_values("fy_end")
                             .groupby("ticker", as_index=True).tail(1)
                             .set_index("ticker")["intensity_tco2e_per_cr_revenue"])
            c = latest.reindex(self.tickers).astype(float)
        return c.fillna(self.fallback.reindex(self.tickers)).astype(float)

    def __getitem__(self, tickers) -> "CarbonPanel":
        """The same panel restricted to `tickers`, for a universe-size ablation.

        A plain Series was subsettable, so code written before the panel existed says
        `carbon[top30]` and means "the carbon of these thirty names". That has to keep
        working and has to keep meaning the same thing: a panel, still publication-date
        gated, not a vector of today's values. Returning a Series here would silently
        un-gate the ablation arm and let it see filings its folds could not have read.
        """
        want = [t for t in (tickers if not isinstance(tickers, str) else [tickers])]
        missing = [t for t in want if t not in self.tickers]
        if missing:
            raise KeyError(f"not in this panel: {missing[:5]}")
        return CarbonPanel(frame=self.frame[self.frame["ticker"].isin(want)].copy(),
                           fallback=self.fallback.reindex(want),
                           tickers=tuple(want))

    def coverage_asof(self, date) -> dict:
        """How much of the vector at `date` is measured rather than assumed.

        Reported per fold rather than once, because early folds will be almost
        entirely sector priors -- BRSR was only mandated for the top 1000 listed
        firms from FY2022-23 -- and a single headline coverage number would hide that.
        """
        date = pd.Timestamp(date)
        visible = self.frame[self.frame["published_on"] <= date]
        n_real = int(visible.loc[visible["ticker"].isin(self.tickers), "ticker"].nunique())
        n = len(self.tickers)
        return {"date": date.date().isoformat(), "n_tickers": n, "n_measured": n_real,
                "n_sector_prior": n - n_real, "fraction_measured": n_real / n if n else 0.0}

    # ---- fold-independent quantities ------------------------------------
    def max(self) -> float:
        """Global maximum over every firm-year AND the priors.

        The hypervolume box must not move between folds, so it is built from the
        whole panel rather than from whatever a given fold happens to see.
        """
        vals = [float(self.fallback.max())]
        if not self.frame.empty:
            vals.append(float(self.frame["intensity_tco2e_per_cr_revenue"].max()))
        return max(vals)

    @property
    def is_real(self) -> bool:
        return not self.frame.empty

    @property
    def source(self) -> str:
        if self.frame.empty:
            return "PLACEHOLDER sector priors - NOT measured emissions"
        n_firms = self.frame["ticker"].nunique()
        yrs = sorted(self.frame["fiscal_year"].unique())
        return (f"BRSR firm-level Scope 1+2, {n_firms} firms, FY{yrs[0]}..FY{yrs[-1]}, "
                f"as-of by publication date")


def _coerce(df: pd.DataFrame) -> pd.DataFrame:
    for col, spec in SCHEMA.items():
        if col not in df.columns:
            df[col] = pd.NA
        if spec["dtype"] == "date":
            df[col] = pd.to_datetime(df[col], errors="coerce")
        elif spec["dtype"] == "float":
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = df[col].astype("string")
    return df[list(SCHEMA)]


def load_carbon_panel(fallback: pd.Series, tickers, data_dir: Path | None = None) -> CarbonPanel:
    """The panel if it has been extracted, an empty one carrying only priors if not.

    An empty panel is not an error. It makes `asof(date)` return the sector priors
    for every date, which is exactly Phase 1's behaviour -- so the walk-forward can
    be wired for as-of carbon now and the numbers will not move until real rows land.
    """
    data_dir = data_dir or DATA
    path = data_dir / PANEL_FILE
    tickers = tuple(tickers)

    if not path.exists():
        empty = _coerce(pd.DataFrame(columns=list(SCHEMA)))
        return CarbonPanel(empty, fallback.astype(float), tickers)

    df = _coerce(pd.read_csv(path))
    df = df.dropna(subset=REQUIRED)
    df = df[df["ticker"].isin(tickers)]
    return CarbonPanel(df.reset_index(drop=True), fallback.astype(float), tickers)
