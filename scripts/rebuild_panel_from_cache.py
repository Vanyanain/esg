"""Rebuild the carbon panel from the cached XBRL, with no network access.

The panel in `data/carbon_panel_brsr.csv` was filled across several runs, and the
denominator-forcing rule in `fetch_brsr._select` landed partway through. Rows
written before it kept whichever revenue figure reconciled against the firm's own
filed intensity, which is right for one row and wrong for a cross-section: 44 rows
sat on `Turnover` or `TotalRevenueOfTheCompany` and 30 carried no `revenue_tag` at
all, because the column did not exist when they were written.

A panel that mixes extraction vintages cannot be reasoned about, so this rebuilds
every row through the CURRENT logic. `fetch_brsr.main` cannot do it: it calls the
NSE filing-list endpoint for each symbol even when the XBRL is already cached, so
a rebuild would be 84 network round trips and would fail differently each time.
Everything needed is on disk -- 346 filings, 284 MB -- so this walks the cache and
reuses `parse_xbrl` and `_select` unchanged.

Two things the online path knows and the cache does not:

  published_on  NSE's submissionDate, which is not in the XBRL. Taken from the
                existing panel by (ticker, fiscal_year), and only where that is
                absent read off the filename, which embeds the upload timestamp
                in one of two layouts. A row whose date cannot be established is
                dropped rather than guessed, because `published_on` is the whole
                basis of the as-of gating.

  is_own_year   whether a fiscal year is the filing's own or its comparative.
                The listing gives fyFrom/fyTo; here it is the latest year the
                filing reports, which is the same thing for every file checked.

Writes nothing unless --apply is passed. Without it, prints what would change.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from fetch_brsr import MIN_REVENUE_CR, parse_xbrl          # noqa: E402
from esgopt.carbon_panel import DATA_COLS, PANEL_FILE, SCHEMA   # noqa: E402
from esgopt.carbon_scale import (apply_scale, choose_denominator,      # noqa: E402
                                resolve, revenue_anchor)

CACHE = ROOT / "data/raw/brsr_xbrl"
PANEL = ROOT / "data" / PANEL_FILE
MACHINE = "NSE BRSR XBRL"

# ACC_BRSR_500410_305202622442_BRSR_WebXMLFile_20260530_224416865.xml -> 2026-05-30
_YMD = re.compile(r"WebXMLFile_(\d{8})_")
# ACC_BRSR_1145030_29052024055308_WEB.xml -> 29-05-2024
_DMY = re.compile(r"_(\d{2})(\d{2})(\d{4})\d{6}_WEB")


def published_from_name(name: str) -> str | None:
    if m := _YMD.search(name):
        try:
            return pd.Timestamp(m.group(1)).date().isoformat()
        except ValueError:
            return None
    if m := _DMY.search(name):
        d, mo, y = m.groups()
        try:
            return pd.Timestamp(f"{y}-{mo}-{d}").date().isoformat()
        except ValueError:
            return None
    return None


def harvest() -> pd.DataFrame:
    """Every (symbol, fiscal_year) the cache can produce, through current _select."""
    rows, unparsable = [], []
    files = sorted(CACHE.glob("*.xml"))
    for i, path in enumerate(files, 1):
        sym = path.name.split("_")[0]
        try:
            facts, recovered = parse_xbrl(path)
        except Exception as e:                    # noqa: BLE001 - report, never abort
            unparsable.append((path.name, type(e).__name__))
            continue
        if not facts:
            continue
        own = max(facts)                          # the filing's own year
        pub = published_from_name(path.name)
        for fy, v in facts.items():
            rows.append({"symbol": sym, "fiscal_year": fy, "file": path.name,
                         "published_name": pub, "is_own_year": fy == own,
                         "recovered": recovered, **v})
        if i % 100 == 0:
            print(f"  parsed {i}/{len(files)} filings", flush=True)
    if unparsable:
        print(f"  {len(unparsable)} unparsable: "
              + ", ".join(f"{n} ({e})" for n, e in unparsable[:5]))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write the rebuilt panel")
    args = ap.parse_args()

    print(f"reading {len(list(CACHE.glob('*.xml')))} cached filings from {CACHE.name}/")
    df = harvest()
    if df.empty:
        print("nothing parsed")
        return 1
    df["ticker"] = df["symbol"] + ".NS"

    panel = pd.read_csv(PANEL)
    # published_on is NSE's submissionDate and is not recoverable from the XBRL.
    known = (panel.dropna(subset=["published_on"])
                  .set_index(["ticker", "fiscal_year"])["published_on"])
    idx = pd.MultiIndex.from_frame(df[["ticker", "fiscal_year"]])
    df["published_on"] = known.reindex(idx).values
    from_name = df["published_on"].isna() & df["published_name"].notna()
    df.loc[from_name, "published_on"] = df.loc[from_name, "published_name"]
    n_named = int(from_name.sum())
    dropped_nodate = int(df["published_on"].isna().sum())
    df = df.dropna(subset=["published_on"])

    # Same preference as the online path: a year's own filing beats another
    # filing's comparative, and among equals the earliest publication wins.
    # Candidates are pooled across every filing that reports a year BEFORE one
    # row per year is kept, because a BRSR covers the current year and the
    # previous one and a year's clearest figure is often in the NEXT filing.
    # Coal India's FY2022-23 revenue from operations is tagged only in its
    # FY2023-24 return, where it reconciles against that filing's own disclosed
    # intensity to six decimals; the FY2022-23 filing itself tags gross turnover
    # and nothing else. Collapsing first and pooling after would throw the
    # better figure away.
    pooled_cands: dict = {}
    if "revenue_cands" in df.columns:
        for j in df.index:
            cs = df.at[j, "revenue_cands"]
            if isinstance(cs, list):
                pooled_cands.setdefault((df.at[j, "ticker"], df.at[j, "fiscal_year"]),
                                        []).extend(cs)
    df = (df.sort_values(["ticker", "fiscal_year", "is_own_year", "published_on"],
                         ascending=[True, True, False, True])
            .groupby(["ticker", "fiscal_year"], as_index=False).first())
    if pooled_cands:
        df["revenue_cands"] = [pooled_cands.get((t, fy))
                               for t, fy in zip(df["ticker"], df["fiscal_year"])]

    # ---- the same validity gates main() applies, in the same order -----------
    df = df.dropna(subset=["scope1", "scope2", "revenue_cr"])
    df = df[df.revenue_cr > 0]

    # The same two post-passes `fetch_brsr.main` applies, in the same order. They live
    # in `esgopt.carbon_scale` precisely so this offline twin cannot drift from the
    # online path: an earlier version of this script predated both, and re-running it
    # would have quietly undone every unit and numerator repair in the panel.
    if "revenue_cands" in df.columns:
        # Candidates are POOLED across every filing that reports a year, not taken from
        # the one filing in hand. A BRSR reports the current year and the previous one,
        # so a year's best figure is often in the NEXT year's filing: Coal India's
        # FY2022-23 revenue from operations is tagged in its FY2023-24 return, and a
        # per-filing view never sees it. This is what `scripts/resolve_revenue_units.py`
        # does over the assembled panel, and the two must agree or they will drift.
        flat = [{"ticker": df.at[i, "ticker"], "fiscal_year": df.at[i, "fiscal_year"],
                 "raw": raw}
                for i in df.index if isinstance(df.at[i, "revenue_cands"], list)
                for raw, _tag in df.at[i, "revenue_cands"]]
        anchors = revenue_anchor(pd.DataFrame(flat))
        n_den = 0
        for idx in df.index:
            cands = df.at[idx, "revenue_cands"]
            if not isinstance(cands, list) or not cands:
                continue
            found = choose_denominator(cands, anchors.get(df.at[idx, "ticker"], float("nan")))
            if found is None:
                continue
            cr, unit, tag = found
            if abs(cr - float(df.at[idx, "revenue_cr"])) <= 0.01 * max(cr, 1.0):
                continue
            df.at[idx, "revenue_cr"] = cr
            df.at[idx, "revenue_tag"] = tag
            df.at[idx, "intensity"] = ((float(df.at[idx, "scope1"])
                                        + float(df.at[idx, "scope2"])) / cr)
            n_den += 1
        print(f"  denominator re-chosen on {n_den} rows")
        df = df.drop(columns=["revenue_cands"])

    panel_now = pd.read_csv(PANEL)
    priors = (pd.read_csv(ROOT / "data/carbon_intensity_placeholder.csv")
                .set_index("carbon_bucket")["intensity_tco2e_per_cr_revenue"])
    buckets = (pd.read_csv(ROOT / "data/universe_asof.csv")
                 .set_index("ticker")["carbon_bucket"])
    scaled = df.rename(columns={"scope1": "scope1_tco2e", "scope2": "scope2_tco2e",
                                "intensity": "intensity_tco2e_per_cr_revenue"})
    scaled = apply_scale(resolve(scaled, panel_now, priors, buckets))
    df["scope1"] = scaled["scope1_tco2e"].values
    df["scope2"] = scaled["scope2_tco2e"].values
    df["intensity"] = scaled["intensity_tco2e_per_cr_revenue"].values
    print(f"  numerator rescaled on {int(scaled['scope_scale'].notna().sum())} rows")

    df["derived"] = df["intensity"]
    df["forced"] = df["forced"].fillna(False).astype(bool)

    rejected_gap = (~df.forced) & df.gap.notna() & (df.gap >= 0.02)
    df = df[~rejected_gap].copy()
    df["reconciled"] = (~df.forced) & df.gap.notna()

    df = df[df.revenue_cr >= MIN_REVENUE_CR]
    med = df.groupby("symbol")["revenue_cr"].transform("median")
    off = (df.revenue_cr / med).clip(lower=1e-12)
    implausible = (off > 3) | (off < 1 / 3)
    df = df[~implausible].copy()

    df["scope1_tco2e"] = df.scope1
    df["scope2_tco2e"] = df.scope2
    df["intensity_tco2e_per_cr_revenue"] = df.derived
    df["extraction_method"] = "parsed"

    def _note(r):
        if r.forced:
            if r.gap == r.gap and r.gap >= 0.02:
                return (f"{MACHINE}; denominator FORCED to RevenueFromOperations. "
                        f"The firm filed an intensity of {r.intensity_filed:.4g}, implying "
                        f"it divided by a different revenue figure; this panel uses "
                        f"{r.derived:.4g} for cross-firm comparability")
            return (f"{MACHINE}; denominator forced to RevenueFromOperations; the "
                    "filing tagged no usable intensity to reconcile against")
        if r.reconciled:
            return f"{MACHINE}; {r.revenue_tag} reconciled against the filed figure"
        return (f"{MACHINE}; filing did not tag an intensity, so this row is "
                "UNRECONCILED - scope1+scope2 and revenue taken as filed")

    df["notes"] = [_note(r) for r in df.itertuples()]

    print(f"\nrebuilt {len(df)} firm-years from cache "
          f"({int(df.reconciled.sum())} reconciled, {int(df.forced.sum())} forced, "
          f"{int((~df.reconciled & ~df.forced).sum())} unreconciled)")
    print(f"  rejected on reconciliation: {int(rejected_gap.sum())}, "
          f"implausible revenue: {int(implausible.sum())}")
    print(f"  published_on: {len(df) - n_named} from the existing panel, "
          f"{n_named} read off filenames, {dropped_nodate} rows dropped for want of one")
    print("  denominator: " + ", ".join(
        f"{t} {n}" for t, n in df.revenue_tag.value_counts().items()))

    # ---- what changes against the panel as it stands -------------------------
    old = panel.set_index(["ticker", "fiscal_year"])
    new = df.set_index(["ticker", "fiscal_year"])
    both = old.index.intersection(new.index)
    cmp = pd.DataFrame({
        "old_tag": old.loc[both, "revenue_tag"],
        "new_tag": new.loc[both, "revenue_tag"],
        "old_i": pd.to_numeric(old.loc[both, "intensity_tco2e_per_cr_revenue"], errors="coerce"),
        "new_i": new.loc[both, "intensity_tco2e_per_cr_revenue"],
    })
    had = cmp["old_i"].notna()
    cmp["pct"] = (cmp.new_i - cmp.old_i) / cmp.old_i.abs() * 100
    moved = cmp[had & (cmp["pct"].abs() >= 1)].sort_values("pct", key=abs, ascending=False)
    print(f"\n{len(both)} rows in both; {int(had.sum())} were already filled")
    print(f"{len(moved)} of those move by >=1%:")
    for (t, fy), r in moved.head(20).iterrows():
        print(f"  {t:<16} {fy}  {str(r.old_tag):<24} -> {str(r.new_tag):<22} "
              f"{r.old_i:>10.2f} -> {r.new_i:>10.2f}  {r.pct:+7.1f}%")
    gained = int((~had).sum())
    print(f"{gained} rows filled that were blank; "
          f"{len(new.index.difference(old.index))} outside the skeleton")

    if not args.apply:
        print("\nnothing written. re-run with --apply to write the rebuilt panel.")
        return 0

    for c in list(SCHEMA):
        if c not in panel.columns:
            panel[c] = pd.NA
        if SCHEMA[c]["dtype"] != "float":
            panel[c] = panel[c].astype("object")
    panel = panel.set_index(["ticker", "fiscal_year"])
    cols = ["fy_end", "scope1_tco2e", "scope2_tco2e", "revenue_cr", "revenue_tag",
            "intensity_scale", "intensity_tco2e_per_cr_revenue", "intensity_filed",
            "published_on", "extraction_method", "notes"]
    hit = new.index.intersection(panel.index)

    existing = panel.loc[hit, "notes"]
    human = existing.notna() & ~existing.astype(str).str.startswith(MACHINE)
    panel.loc[hit, cols] = new.loc[hit, cols]
    if human.any():
        keep = existing[human]
        panel.loc[keep.index, "notes"] = (
            keep.astype(str) + "  ||  " + panel.loc[keep.index, "notes"].astype(str))
        print(f"preserved {int(human.sum())} hand-written note(s)")

    panel = panel.reset_index()[list(SCHEMA)]
    backup = PANEL.with_suffix(f".before_rebuild_{pd.Timestamp.now():%Y%m%d_%H%M}.csv")
    pd.read_csv(PANEL).to_csv(backup, index=False)
    panel.to_csv(PANEL, index=False)
    filled = panel[DATA_COLS].notna().all(axis=1).sum()
    print(f"\nbacked up to {backup.name}")
    print(f"panel now {filled}/{len(panel)} complete ({100 * filled / len(panel):.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
