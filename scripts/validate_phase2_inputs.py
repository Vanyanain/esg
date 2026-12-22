"""Check the Phase 2 data files before anything is run on them.

Extraction from a few hundred PDFs goes wrong quietly: a revenue in millions
instead of crore, a Scope 2 figure copied from the wrong row, a filing date
typed as the fiscal year end. None of those raise an exception -- they just
produce a carbon vector that is wrong, and a result that looks fine.

So every check here is one that catches a plausible transcription error rather
than a schema violation. The intensity cross-check is the important one: it
re-derives (scope1 + scope2) / revenue and compares against the stored column,
which only agrees if all three were read correctly.

Exits non-zero if anything fails, so it can gate a run.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt import Config, load_universe, make_folds
from esgopt.carbon_panel import DATA_COLS, PANEL_FILE, REQUIRED, SCHEMA
from esgopt.constituents import CONSTITUENTS_FILE, load_constituents

DATA = ROOT / "data"
TOL = 0.01          # 1% relative, enough for rounding in the filing, not for a unit slip

problems: list[str] = []
notes: list[str] = []


def fail(msg): problems.append(msg)
def note(msg): notes.append(msg)


def check_panel(universe: pd.DataFrame, cfg: Config) -> None:
    path = DATA / PANEL_FILE
    if not path.exists():
        note(f"{PANEL_FILE} not present - the pipeline runs on sector priors. "
             f"Start from data/templates/{PANEL_FILE.replace('.csv','')}.template.csv")
        return

    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        fail(f"{PANEL_FILE}: missing required columns {missing}")
        return

    print(f"{PANEL_FILE}: {len(df)} rows, {df['ticker'].nunique()} firms")

    for col in ("fy_end", "published_on"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in ("scope1_tco2e", "scope2_tco2e", "revenue_cr",
                "intensity_tco2e_per_cr_revenue"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # A skeleton row is not an error, it is work outstanding. A row with SOME of
    # its data cells filled is an error, because it means an extraction stopped
    # half way and the gap will be silently papered over by a sector prior.
    n_present = df[DATA_COLS].notna().sum(axis=1)
    pending = df[n_present == 0]
    partial = df[(n_present > 0) & (n_present < len(DATA_COLS))]
    df = df[n_present == len(DATA_COLS)].copy()

    total = len(pending) + len(partial) + len(df)
    pct = 100.0 * len(df) / total if total else 0.0
    print(f"  extraction progress: {len(df)}/{total} rows complete ({pct:.0f}%), "
          f"{len(pending)} not started, {len(partial)} half-filled")

    if len(partial):
        r = partial.iloc[0]
        gaps = [c for c in DATA_COLS if pd.isna(r[c])]
        fail(f"{PANEL_FILE}: {len(partial)} half-filled rows. First: {r['ticker']} "
             f"{r['fiscal_year']} missing {gaps}. Finish or clear the row - a partial "
             f"row is dropped on load and silently replaced by a sector prior")

    if df.empty:
        note(f"{PANEL_FILE}: no complete rows yet, so the pipeline still runs on "
             f"sector priors. Remaining checks need data to check")
        return

    dup = df.duplicated(subset=["ticker", "fiscal_year"], keep=False)
    if dup.any():
        pairs = df.loc[dup, ["ticker", "fiscal_year"]].drop_duplicates().values.tolist()
        fail(f"{PANEL_FILE}: duplicate (ticker, fiscal_year): {pairs[:5]}")

    # Negative is always an error. Zero is not: a firm on 100% renewable grid power
    # reports a market-based Scope 2 of exactly zero, and Hindustan Unilever does.
    # Failing the run on that would reject a true disclosure as if it were a bad parse.
    for col in ("scope1_tco2e", "scope2_tco2e", "revenue_cr"):
        bad = df[df[col] < 0]
        if len(bad):
            fail(f"{PANEL_FILE}: {len(bad)} rows with {col} < 0 "
                 f"(first: {bad.iloc[0]['ticker']} {bad.iloc[0]['fiscal_year']})")

    zero_rev = df[df["revenue_cr"] <= 0]
    if len(zero_rev):
        fail(f"{PANEL_FILE}: {len(zero_rev)} rows with revenue_cr <= 0 - "
             f"intensity cannot be formed (first: {zero_rev.iloc[0]['ticker']})")

    for col in ("scope1_tco2e", "scope2_tco2e"):
        z = df[df[col] == 0]
        if len(z):
            who = ", ".join(f"{r.ticker} {r.fiscal_year}" for r in z.head(4).itertuples())
            note(f"{PANEL_FILE}: {len(z)} rows report {col} as exactly 0 ({who}). "
                 f"Legitimate under market-based accounting on 100% renewable supply - "
                 f"confirm against the filing rather than assume a parse error")

    # the cross-check that catches a unit slip
    ok = df[["scope1_tco2e", "scope2_tco2e", "revenue_cr"]].notna().all(axis=1) & (df["revenue_cr"] > 0)
    derived = (df.loc[ok, "scope1_tco2e"] + df.loc[ok, "scope2_tco2e"]) / df.loc[ok, "revenue_cr"]
    stored = df.loc[ok, "intensity_tco2e_per_cr_revenue"]
    rel = (derived - stored).abs() / stored.abs().clip(lower=1e-9)
    off = df.loc[ok][rel > TOL]
    if len(off):
        r = off.iloc[0]
        fail(f"{PANEL_FILE}: {len(off)} rows where intensity does not match "
             f"(scope1+scope2)/revenue within {TOL:.0%}. First: {r['ticker']} "
             f"{r['fiscal_year']}, stored {r['intensity_tco2e_per_cr_revenue']:.2f}, "
             f"derived {(r['scope1_tco2e'] + r['scope2_tco2e']) / r['revenue_cr']:.2f}. "
             f"A factor near 10 means crore vs million; near 1000 means tonnes vs kt")

    early = df[df["published_on"] <= df["fy_end"]]
    if len(early):
        fail(f"{PANEL_FILE}: {len(early)} rows published on or before the fiscal year "
             f"ended - a report cannot predate the year it reports on")

    future = df[df["published_on"] > pd.Timestamp.today()]
    if len(future):
        fail(f"{PANEL_FILE}: {len(future)} rows with published_on in the future")

    lag_days = (df["published_on"] - df["fy_end"]).dt.days
    if lag_days.notna().any():
        print(f"  publication lag: median {lag_days.median():.0f} days, "
              f"range {lag_days.min():.0f}-{lag_days.max():.0f}")
        if (lag_days > 900).any():
            note(f"{PANEL_FILE}: {(lag_days > 900).sum()} rows lag over 900 days - check "
                 f"whether published_on holds a restatement date")

    unknown = sorted(set(df["ticker"]) - set(universe["ticker"]))
    if unknown:
        fail(f"{PANEL_FILE}: tickers not in the universe: {unknown[:5]}")

    if "scope2_basis" in df.columns:
        bases = set(df["scope2_basis"].dropna().astype(str).str.lower()) - {"", "nan"}
        if len(bases) > 1:
            note(f"{PANEL_FILE}: Scope 2 mixes {sorted(bases)} - market and location "
                 f"based figures are not comparable across firms; say which the paper uses")

    # what each fold would actually see
    print("\n  measured coverage at each fold's training cut-off:")
    for fold in make_folds(cfg):
        cut = pd.Timestamp(fold["train_end"])
        seen = df[df["published_on"] <= cut]["ticker"].nunique()   # complete rows only
        print(f"    test {fold['test_year']}  cut {fold['train_end']}  "
              f"{seen:2d}/{len(universe)} firms measured")


def check_constituents() -> None:
    path = DATA / CONSTITUENTS_FILE
    if not path.exists():
        note(f"{CONSTITUENTS_FILE} not present - the universe is today's index at every "
             f"fold, which is the survivorship bias")
        return

    hist = load_constituents(DATA)
    df = hist.frame
    print(f"\n{CONSTITUENTS_FILE}: {len(df)} rows, {df['ticker'].nunique()} tickers, "
          f"is_asof={hist.is_asof}")

    if not hist.is_asof:
        note(f"{CONSTITUENTS_FILE} is current membership only, so it does NOT yet fix "
             f"survivorship bias. Add effective_from / effective_to from the NSE index "
             f"review history and set provenance=nse_review")
        return

    bad = df[df["effective_to"].notna() & df["effective_from"].notna()
             & (df["effective_to"] <= df["effective_from"])]
    if len(bad):
        fail(f"{CONSTITUENTS_FILE}: {len(bad)} rows leave the index before joining it")

    for tkr, g in df.groupby("ticker"):
        # na_position="first", because a blank effective_from means "a member since
        # before this history begins", which is the EARLIEST spell, not the latest.
        # Pandas sorts NaT last by default, which reversed Grasim's two spells -- it
        # left in May 2017 and rejoined in April 2018 -- and then read the open
        # effective_to of the current spell as overlapping the one before it. The
        # check was reporting the only ticker in the file with a genuine gap.
        g = g.sort_values("effective_from", na_position="first")
        for a, b in zip(g.itertuples(), list(g.itertuples())[1:]):
            if pd.isna(a.effective_to) or a.effective_to > b.effective_from:
                fail(f"{CONSTITUENTS_FILE}: overlapping spells for {tkr}")
                break

    sizes = {f["test_year"]: len(hist.asof(f["train_end"])) for f in make_folds(Config())}
    print("  index size at each cut-off:", ", ".join(f"{y}:{n}" for y, n in sizes.items()))
    odd = {y: n for y, n in sizes.items() if not 45 <= n <= 55}
    if odd:
        fail(f"{CONSTITUENTS_FILE}: NIFTY 50 should hold ~50 names; got {odd}")


def main(argv=None) -> int:
    global DATA
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DATA,
                    help="where the Phase 2 files live; used by the self-test to point "
                         "the checks at a deliberately broken fixture")
    args = ap.parse_args(argv)
    DATA = args.data_dir

    cfg = Config()
    # The as-of universe when it exists. Validating an 84-name panel against the
    # 50-name snapshot reported every name the index has since admitted as an
    # unknown ticker, and divided fold coverage by 50, which is how a cut-off came
    # to read "74/50 firms measured".
    uni_path = DATA / "universe_asof.csv"
    if not uni_path.exists():
        uni_path = DATA / "universe_nifty50.csv"
    universe = load_universe(uni_path)
    print(f"universe: {uni_path.name} ({len(universe)} tickers)\n")

    check_panel(universe, cfg)
    check_constituents()

    print("\n" + "=" * 68)
    for n in notes:
        print(f"  NOTE  {n}")
    for p in problems:
        print(f"  FAIL  {p}")
    if not problems:
        print("  no blocking problems" + (" (see notes above)" if notes else ""))
    print("=" * 68)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
