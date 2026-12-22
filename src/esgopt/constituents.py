"""Who was actually in the index on a given date.

Phase 1 optimises over today's NIFTY 50 across a 2016-2026 walk-forward. Every
name in it survived to today, which is the survivorship bias the PRD lists as a
known defect: firms that were dropped from the index -- usually after falling --
never enter the backtest, so every fold is picking from a cohort already known
to have done well.

The fix is a membership history: ticker, the date it entered, the date it left.
`asof(date)` then returns the index as it stood, including names that are gone.

This module is deliberately usable before that history exists. A file marked
`provenance = current_membership` is accepted and `is_asof` comes back False,
so the bias is still there but it is now in ONE auditable place with a flag on
it, rather than implied by the absence of a file.

Fixing it properly also needs prices for the delisted names, which is a
separate problem: yfinance drops most of them.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .paths import DATA

CONSTITUENTS_FILE = "nifty50_constituents.csv"

SCHEMA: dict[str, str] = {
    "ticker":         "Yahoo symbol",
    "company":        "Name as it appeared in the index",
    "effective_from": "Date it entered the index; blank means 'before the sample starts'",
    "effective_to":   "Date it left; blank means still a member",
    "change_event":   "Why it changed, e.g. 'replaced ZEEL, Sep 2021 review'",
    "provenance":     "nse_review | manual | current_membership",
}


DATE_COLS = ("effective_from", "effective_to")


@dataclass(frozen=True)
class ConstituentHistory:
    frame: pd.DataFrame

    def __post_init__(self):
        """Coerce the date columns here rather than trusting the caller.

        `asof` compares these against a Timestamp. Read straight from CSV they are
        strings, and comparing a string column to a Timestamp raises -- so the class
        only worked when the caller happened to parse dates first. Doing it here
        means any DataFrame with the right columns is usable, however it was loaded.
        """
        f = self.frame.copy()
        for c in DATE_COLS:
            if c in f.columns:
                f[c] = pd.to_datetime(f[c], errors="coerce")
        object.__setattr__(self, "frame", f)   # frozen dataclass

    @property
    def is_asof(self) -> bool:
        """True only once the file records real entries and exits.

        A file that is just today's 50 names with no dates is still survivorship
        biased; saying so here stops it being mistaken for a fix.
        """
        if self.frame.empty:
            return False
        if (self.frame["provenance"] == "current_membership").all():
            return False
        return self.frame["effective_from"].notna().any() or self.frame["effective_to"].notna().any()

    def asof(self, date) -> list[str]:
        """Index membership on `date`. A blank bound is treated as open."""
        d = pd.Timestamp(date)
        f = self.frame
        started = f["effective_from"].isna() | (f["effective_from"] <= d)
        not_ended = f["effective_to"].isna() | (f["effective_to"] > d)
        return sorted(f.loc[started & not_ended, "ticker"].unique())

    def ever(self) -> list[str]:
        """Every name that was in the index at any point in the sample."""
        return sorted(self.frame["ticker"].unique())


def load_constituents(data_dir: Path | None = None) -> ConstituentHistory | None:
    """The membership history, or None when the file has not been built yet."""
    path = (data_dir or DATA) / CONSTITUENTS_FILE
    if not path.exists():
        return None
    df = pd.read_csv(path)
    for col in SCHEMA:
        if col not in df.columns:
            df[col] = pd.NA
    for col in ("effective_from", "effective_to"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["provenance"] = df["provenance"].astype("string").fillna("manual")
    return ConstituentHistory(df[list(SCHEMA)].reset_index(drop=True))
