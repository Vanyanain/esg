"""Recover the quarantined firm-years: re-extract from cache, then validate scale.

Two jobs, because the 50 quarantined rows failed for two different reasons.

Rows quarantined for MISSING PROVENANCE were numerically plausible; what they lacked
was `revenue_tag`, so there was no way to tell whether the emissions had been divided
by revenue from operations or by gross turnover. Re-extracting them through the
current `_select` supplies it, because that forces RevenueFromOperations wherever a
filing tags it. This needs no network: all 346 filings are cached.

Rows quarantined for a BROKEN SCALE need `esgopt.carbon_scale`, which picks the power
of a thousand bringing a row closest to the same firm's reconciled years. See that
module for why the candidate set stops at a thousand and cannot touch a firm that is
merely unusual for its sector.

A third fault surfaced while checking the references: some filings report revenue IN
MILLIONS, or in lakhs. Dr Reddy's FY2024-25 is tagged 326,439, which is 326,439
million, or 32,644 crore, exactly its published figure; read as crore the firm comes
out ten times too large. `_to_crore` tries rupees and crore and neither of the other
two. This was handled by a hand-checked list until 14 Dec 2026 and is now decided by
`resolve_revenue_unit`, which places an ambiguous figure against the firm's own
rupee-filed facts -- those have only one plausible reading, and every firm in this
universe files at least one.

Run:  python3 -I scripts/recover_quarantined.py [--apply]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from fetch_brsr import MIN_REVENUE_CR, parse_xbrl                      # noqa: E402
from rebuild_panel_from_cache import published_from_name               # noqa: E402
from esgopt.carbon_panel import DATA_COLS, PANEL_FILE, SCHEMA          # noqa: E402
from esgopt.carbon_scale import (RUPEE_FLOOR, apply_scale, resolve,    # noqa: E402
                                resolve_revenue_unit, revenue_anchor)

CACHE = ROOT / "data/raw/brsr_xbrl"
PANEL = ROOT / "data" / PANEL_FILE
QUARANTINE = ROOT / "data" / "carbon_panel_quarantined.csv"
MACHINE = "NSE BRSR XBRL"

#: Revenue tagged in a unit `_to_crore` does not try, each checked against the
#: company's published accounts. The divisor converts the filed figure to crore:
#: 10 for millions, 100 for lakhs.
#:
#: Found by screening every firm for an internal revenue spread above 5x, which is
#: what a mixed unit convention looks like from inside one company's own history.
#: Nine firms showed one; the extractor had already resolved Nestle, Tata Consumer
#: and Zee correctly, because those filings tagged an intensity and reconciliation
#: pins the denominator. Four more were rejected outright by the median check and
#: never entered the panel. What is left is listed here.
#: (filed figure, divisor, note). The filed figure is part of the key, not decoration:
#: the fix must only fire on the value that was actually verified. Re-extraction can
#: legitimately choose a different revenue tag for the same firm-year than the one
#: inspected by hand -- HCL Technologies FY2022-23 resolves to 46,276 by one tag and
#: 1,014,560 by another -- and dividing the wrong one by ten turns a correct row into
#: a tenfold error pointing the other way. Matching on the value makes that impossible.
#: The revenue unit is no longer decided by a hand-checked list. `resolve_revenue_unit`
#: places each ambiguous figure against the firm's own unambiguously rupee-filed facts;
#: see `esgopt.carbon_scale` for why that works and why the band is as wide as it is.
#: The list this replaced had to be keyed on the filed VALUE as well as the firm-year,
#: because the same year is reported once by its own filing and again as the comparative
#: in the next one and the two are not always in the same unit -- a subtlety the anchor
#: rule handles without being told.


def reextract(pairs: set[tuple[str, str]], published: dict) -> pd.DataFrame:
    """Re-run the current selector over the cached filings for these firm-years."""
    syms = {t.replace(".NS", "") for t, _ in pairs}
    rows = []
    for path in sorted(CACHE.glob("*.xml")):
        sym = path.name.split("_")[0]
        if sym not in syms:
            continue
        try:
            facts, _ = parse_xbrl(path)
        except Exception:                                   # noqa: BLE001
            continue
        own = max(facts) if facts else None
        for fy, v in facts.items():
            if (sym + ".NS", fy) not in pairs:
                continue
            rows.append({"ticker": sym + ".NS", "fiscal_year": fy,
                         "is_own_year": fy == own,
                         "published_on": published.get((sym + ".NS", fy))
                                         or published_from_name(path.name),
                         **v})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).dropna(subset=["published_on"])
    # The extractor's own preference: a year's own filing beats another filing's
    # comparative, and among equals the earliest publication wins.
    return (df.sort_values(["ticker", "fiscal_year", "is_own_year", "published_on"],
                           ascending=[True, True, False, True])
              .groupby(["ticker", "fiscal_year"], as_index=False).first())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    panel = pd.read_csv(PANEL)
    quar = pd.read_csv(QUARANTINE)
    priors = (pd.read_csv(ROOT / "data/carbon_intensity_placeholder.csv")
                .set_index("carbon_bucket")["intensity_tco2e_per_cr_revenue"])
    buckets = (pd.read_csv(ROOT / "data/universe_asof.csv")
                 .set_index("ticker")["carbon_bucket"])

    # The unit pass lands on the live panel first, because `resolve` takes each firm's
    # reference from it. Dr Reddy's reads 1.09 tCO2e per crore while its revenue is ten
    # times too large; left uncorrected that becomes the reference its other years are
    # judged against, and the correct FY2021-22 row gets rejected for disagreeing.
    # `scripts/resolve_revenue_units.py` does this standalone and reports what it changes.
    import subprocess
    cmd = [sys.executable, "-I", str(ROOT / "scripts/resolve_revenue_units.py")]
    if args.apply:
        cmd.append("--apply")
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for line in r.stdout.splitlines():
        if "->" in line or "re-read" in line or "needs its unit" in line:
            print("  " + line.strip())
    panel = pd.read_csv(PANEL)

    pairs = set(zip(quar["ticker"], quar["fiscal_year"]))
    published = dict(zip(zip(quar["ticker"], quar["fiscal_year"]), quar["published_on"]))
    print(f"{len(pairs)} quarantined firm-years; re-extracting from {CACHE.name}/")

    fresh = reextract(pairs, published)
    print(f"  cache yielded {len(fresh)} of them\n")
    if fresh.empty:
        print("nothing to recover")
        return 1

    fresh = fresh.rename(columns={"scope1": "scope1_tco2e", "scope2": "scope2_tco2e",
                                  "intensity": "intensity_tco2e_per_cr_revenue"})
    fresh = fresh.dropna(subset=["scope1_tco2e", "scope2_tco2e", "revenue_cr"])
    fresh = fresh[fresh.revenue_cr > 0]

    # The denominator's unit, by anchor, before anything derives an intensity from it.
    fixed_units = {}
    if "revenue_raw" in fresh.columns:
        anchors = revenue_anchor(fresh.assign(raw=fresh["revenue_raw"]))
        for i in fresh.index[fresh["revenue_raw"].notna()]:
            raw = float(fresh.at[i, "revenue_raw"])
            if raw >= RUPEE_FLOOR:
                continue
            found = resolve_revenue_unit(raw, anchors.get(fresh.at[i, "ticker"], float("nan")))
            if found is None or abs(found[0] - float(fresh.at[i, "revenue_cr"])) < 1e-6:
                continue
            fresh.at[i, "revenue_cr"] = found[0]
            fixed_units[(fresh.at[i, "ticker"], fresh.at[i, "fiscal_year"])] = found

    fresh = resolve(fresh, panel, priors, buckets)
    fresh = apply_scale(fresh)

    print("verdict per firm-year:")
    for r in fresh.sort_values(["ticker", "fiscal_year"]).itertuples():
        mark = "OK " if pd.notna(r.scope_scale) or "already" in r.scale_verdict else "-- "
        print(f"  {mark}{r.ticker:<16}{r.fiscal_year}  "
              f"{r.intensity_tco2e_per_cr_revenue:>10.2f}  {r.revenue_tag or '?':<24}"
              f"{r.scale_verdict}")

    # Gates, as main() applies them, now that scale has been settled.
    before = len(fresh)
    fresh = fresh[fresh.revenue_cr >= MIN_REVENUE_CR]
    total = fresh.scope1_tco2e + fresh.scope2_tco2e
    fresh = fresh[(total >= 1e3) & (total <= 5e8)]
    ratio = fresh["intensity_tco2e_per_cr_revenue"] / buckets.reindex(
        fresh["ticker"].values).map(priors).values
    fresh = fresh[(ratio <= 100) & (ratio >= 1 / 100)]
    print(f"\n{len(fresh)} of {before} pass the revenue floor, the physical band "
          f"and the 100x screen")

    fresh["extraction_method"] = "parsed"
    def _note(r):
        base = f"{MACHINE}; recovered 13 Dec 2026"
        if pd.notna(r.scope_scale):
            base += (f"; numerator rescaled by {r.scope_scale:g} against "
                     f"{r.scale_basis} (reference {r.scale_reference:.3g})")
        if (r.ticker, r.fiscal_year) in fixed_units:
            cr, unit = fixed_units[(r.ticker, r.fiscal_year)]
            base += f"; revenue re-read as {unit} = {cr:,.0f} cr against the firm's anchor"
        if r.revenue_tag:
            base += f"; denominator {r.revenue_tag}"
        return base
    fresh["notes"] = [_note(r) for r in fresh.itertuples()]

    if not args.apply:
        print("\nnothing written. re-run with --apply.")
        return 0

    for c in list(SCHEMA):
        if c not in panel.columns:
            panel[c] = pd.NA
        if SCHEMA[c]["dtype"] != "float":
            panel[c] = panel[c].astype("object")
    panel = panel.set_index(["ticker", "fiscal_year"])
    new = fresh.set_index(["ticker", "fiscal_year"])
    cols = ["fy_end", "scope1_tco2e", "scope2_tco2e", "revenue_cr", "revenue_tag",
            "intensity_scale", "intensity_tco2e_per_cr_revenue", "intensity_filed",
            "published_on", "extraction_method", "notes"]
    hit = new.index.intersection(panel.index)
    panel.loc[hit, cols] = new.loc[hit, cols]

    panel = panel.reset_index()[list(SCHEMA)]
    panel.to_csv(PANEL, index=False)
    left = quar[~quar.set_index(["ticker", "fiscal_year"]).index.isin(hit)]
    left.to_csv(QUARANTINE, index=False)

    filled = panel[DATA_COLS].notna().all(axis=1).sum()
    print(f"\nrecovered {len(hit)} firm-years; {len(left)} stay quarantined")
    print(f"panel now {filled}/{len(panel)} complete ({100 * filled / len(panel):.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
