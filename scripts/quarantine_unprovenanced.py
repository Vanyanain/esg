"""Remove panel rows that carry no denominator provenance.

30 of the 250 filled rows were written before `revenue_tag` and `intensity_scale`
existed. Both columns are the panel's audit trail -- which revenue figure the
emissions were divided by, and which of the four filed unit conventions the
intensity turned out to be in -- and the schema's stated purpose is that a number
be checkable by someone who was not there when it was extracted. A row missing
both cannot be checked at all.

They are also, in part, provably wrong. The current extractor applies a revenue
floor of 500 crore and a per-firm median check; these rows predate both and
several would not survive them:

    NTPC      2022-23   0.0020 tCO2e/cr   a coal generator, cleaner than Infosys
    LT        2022-23   0.0000087         eight orders of magnitude out
    GRASIM    2022-23   0.00024
    BPCL      2022-23   0.0000205         per-rupee intensity never rescaled
    HINDALCO  2022-23   0.00036           an aluminium smelter reading as clean
    SBILIFE   2022-23   74112            the same error inverted
    DRREDDY   2022-23   2.07e+07          revenue parsed as 0.017 crore

Left in place these would invert the carbon objective for exactly the names it
matters most for: the optimiser would read NTPC and Hindalco as cleaner than an IT
services firm and buy them for their carbon score.

The rows are blanked rather than repaired. The cached filings can supply correct
figures for most of them, but doing it needs the extractor's own filing-preference
logic -- a year's own filing before another filing's comparative -- and a selection
taken without it substitutes a segment's turnover for the entity's, which is the
1000x error `parse_xbrl` was written to avoid. A hasty repair is worse than an
honest gap, so these become a gap and `asof` falls back to the sector prior or to
an adjacent good year for them.

Blanking only the data columns keeps the skeleton row, so coverage still counts
these firm-years as outstanding rather than silently shrinking the denominator.

Run:  python3 -I scripts/quarantine_unprovenanced.py [--apply]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt.carbon_panel import DATA_COLS, PANEL_FILE   # noqa: E402

PANEL = ROOT / "data" / PANEL_FILE
QUARANTINE = ROOT / "data" / "carbon_panel_quarantined.csv"
PROVENANCE = ["revenue_tag", "intensity_scale"]

# A second rule, on physics rather than provenance. `_to_crore` validates the scale
# of the DENOMINATOR and `SCALES` validates the scale of the FILED INTENSITY, but
# nothing validates the scale of the NUMERATOR, and a filing that reports Scope 1 in
# million tonnes is read as tonnes. Reconciliation cannot catch it: the filed
# intensity is then wrong by the same factor and the two agree.
#
# No listed company emits less than a thousand tonnes of CO2e a year -- that is a
# single office block -- and none emits more than about 5e8, which is already above
# Saudi Aramco's operational total. Rows outside that band are unit errors, and the
# band is wide enough that it decides nothing a sector prior would decide.
MIN_TCO2E = 1e3
MAX_TCO2E = 5e8

# A third rule, sector-relative, for scale errors small enough to pass the physical
# band. ITC files Scope 1+2 as about 1,300 tCO2e against 74,000 crore of revenue;
# the true figure is in the millions, so the numerator is a thousand-fold out and
# still lands inside [1e3, 5e8]. Left in, ITC reads as the cleanest company in the
# universe and the knee buys it for that.
#
# K is deliberately blunt and deliberately wide. A firm is allowed to be a hundred
# times cleaner or dirtier than its bucket's prior before the row is doubted, because
# the priors are crude and a measured figure departing from one is the POINT of the
# exercise, not evidence against it. At K=100 four rows fall out; at K=30 eighteen do,
# and those eighteen are Power Grid, Bosch, Asian Paints, NMDC and Hindustan Unilever,
# every one a firm whose bucket is a poor proxy -- transmission priced as generation,
# components as assembly, paint as bulk chemicals. Those are the rows the panel exists
# to produce, so the screen must not reach them.
SECTOR_K = 100.0

# Scale errors that no rule above catches, each verified by hand against the firm's
# published accounts. Listed rather than fitted into a rule, so the exception stays
# countable and a reader can check it.
# EMPTIED 15 Dec 2026. It held the two HCLTECH rows, for a defect that was real when
# it was written and has since been repaired upstream -- see HAND_VERIFIED_SOUND.
# Keep the mechanism: a scale error that no rule catches belongs here, named.
KNOWN_BAD: dict[tuple[str, str], str] = {}

# The mirror of KNOWN_BAD, and listed for the same reason: countable, checkable, and
# carrying its justification rather than hiding inside a threshold. These rows were read
# back against their own BRSR XBRL on 14 Dec 2026; the check is recorded separately.
# and are sound; each was caught by a screen whose PREMISE fails for that firm.
#
# An entry here exempts a row from the two statistical screens above -- the physical
# band and the sector ratio -- and from NOTHING else. Provenance is still required, and
# a row may never be in both this and KNOWN_BAD (asserted below). The screens stay as
# they are: they are right in general and the exception is the point.
HAND_VERIFIED_SOUND = {
    ("JIOFIN.NS", "2023-24"):
        "MIN_TCO2E assumes no listed firm is 'a single office block'; a financial "
        "holding company is exactly that. Scope 2 80.9 tCO2e against 406.25 units of "
        "non-renewable electricity and 1.37 of fuel -- the energy block corroborates "
        "the emissions instead of contradicting them, which is what separates this "
        "from the ITC case the floor exists to catch. 80.9/638.07cr = 0.126789 against "
        "a filed 1.27e-8/rupee, which reconciles to the three figures the filing states.",
    ("JIOFIN.NS", "2024-25"):
        "As FY2023-24. Scope 2 128.0 tCO2e against 633.65 units of non-renewable "
        "electricity, 91 renewable and 3.62 of fuel; energy and emissions both grow "
        "with the business. 128.0/805.56cr = 0.158896 against a filed 1.59e-8/rupee.",
    ("HINDUNILVR.NS", "2024-25"):
        "Caught at 151x below the PLACEHOLDER fmcg prior of 22.0, while the same firm's "
        "2022-23 (64x) and 2023-24 (90x) rows sit inside the band and were kept -- a "
        "threshold crossing, not a difference in kind, on a smooth declining series "
        "(0.3410, 0.2439, 0.1454). Zero non-renewable electricity purchased is why "
        "market-based Scope 2 is zero, and Scope 1 falls 14,622->8,944 as non-renewable "
        "fuel falls 154,980->102,998. Intensity reconciles to 5.8e-11 relative error.",
    # Moved here from KNOWN_BAD on 15 Dec 2026 after re-extraction. These two are a
    # different case from the three above: they were not caught by a screen whose
    # premise fails, they were listed by hand for a defect that genuinely existed and
    # has since been fixed upstream.
    ("HCLTECH.NS", "2023-24"):
        "KNOWN_BAD said 'revenue 1,099,130 cr is 10x the reported 109,913 cr', and on "
        "13 Dec that was true: the extractor stored the RevenueFromOperations tag as "
        "crore when the filing states it in millions. The denominator re-choosing added "
        "14 Dec reads the unit, and re-extraction on 15 Dec writes 109,913 cr. "
        "Scope 1 12,507.61 + Scope 2 154,918 over 109,913 cr = 1.523256, and the firm "
        "files 0.0152326 per lakh of revenue (167,425.61 / 10,991,300 lakh), the same "
        "figure. Corroborated by the firm's own series across four years -- 1.819, "
        "1.712, 1.523, 1.042 -- of which the first two were never withheld.",
    ("HCLTECH.NS", "2024-25"):
        "As FY2023-24: the tag reads 1,170,550 millions = 117,055 cr, not 1,170,550 cr. "
        "Scope 1 12,900.50 + Scope 2 109,074.02 over 117,055 cr = 1.042027. "
        "NOT caused by the SCALES per_lakh correction of the same date -- re-extracting "
        "under the old and the corrected multiplier gives a bit-identical panel.",
}

assert not (set(KNOWN_BAD) & set(HAND_VERIFIED_SOUND)), \
    "a row cannot be both a known scale error and hand-verified sound"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    panel = pd.read_csv(PANEL)
    filled = panel[DATA_COLS].notna().all(axis=1)
    unprov = filled & panel[PROVENANCE].isna().all(axis=1)
    total = panel["scope1_tco2e"] + panel["scope2_tco2e"]
    unphysical = filled & ((total < MIN_TCO2E) | (total > MAX_TCO2E))

    universe = pd.read_csv(ROOT / "data/universe_asof.csv").set_index("ticker")
    priors = (pd.read_csv(ROOT / "data/carbon_intensity_placeholder.csv")
                .set_index("carbon_bucket")["intensity_tco2e_per_cr_revenue"])
    prior = panel["ticker"].map(universe["carbon_bucket"]).map(priors)
    ratio = panel["intensity_tco2e_per_cr_revenue"] / prior
    offsector = filled & ((ratio > SECTOR_K) | (ratio < 1 / SECTOR_K))

    listed = pd.Series(
        [(t, fy) in KNOWN_BAD for t, fy in zip(panel["ticker"], panel["fiscal_year"])],
        index=panel.index) & filled

    # Exempts from the two statistical screens only. Never from provenance, never from
    # KNOWN_BAD -- a hand-verified scale error outranks a hand-verified soundness claim.
    sound = pd.Series(
        [(t, fy) in HAND_VERIFIED_SOUND
         for t, fy in zip(panel["ticker"], panel["fiscal_year"])], index=panel.index)
    rescued = (unphysical | offsector) & sound & ~listed

    drop = unprov | ((unphysical | offsector) & ~sound) | listed

    print(f"panel {len(panel)} rows, {int(filled.sum())} filled")
    print(f"{int(unprov.sum())} carry neither {' nor '.join(PROVENANCE)}")
    print(f"{int(unphysical.sum())} report Scope 1+2 outside "
          f"[{MIN_TCO2E:,.0f}, {MAX_TCO2E:,.0f}] tCO2e")
    print(f"{int(offsector.sum())} sit beyond {SECTOR_K:.0f}x their sector prior")
    print(f"{int(listed.sum())} are hand-verified scale errors")
    print(f"{int(rescued.sum())} are hand-verified SOUND and exempt from the two "
          f"statistical screens:")
    for t, fy in zip(panel.loc[rescued, "ticker"], panel.loc[rescued, "fiscal_year"]):
        print(f"    {t} {fy}")
    print(f"{int(drop.sum())} rows to quarantine ({int((unprov & unphysical).sum())} "
          f"fail both)\n")
    out = panel.loc[drop, ["ticker", "fiscal_year", "revenue_cr",
                           "intensity_tco2e_per_cr_revenue"]].assign(
        tot=total[drop],
        why=["hand-verified scale error" if k else
             "no provenance" if u else
             "unphysical Scope 1+2" if f else
             f"beyond {SECTOR_K:.0f}x sector prior"
             for u, f, k in zip(unprov[drop], unphysical[drop], listed[drop])])
    for r in out.sort_values("tot").itertuples():
        print(f"  {r.ticker:<16} {r.fiscal_year}  Scope1+2 {r.tot:>16,.0f}  "
              f"intensity {r.intensity_tco2e_per_cr_revenue:>12.4g}   {r.why}")

    if not args.apply:
        print("\nnothing written. re-run with --apply.")
        return 0

    keep_old = pd.read_csv(QUARANTINE) if QUARANTINE.exists() else None
    out_rows = panel.loc[drop].copy()
    out_rows["quarantine_reason"] = out.set_index(out_rows.index)["why"] if len(out_rows) else []
    if keep_old is not None:
        out_rows = pd.concat([keep_old, out_rows], ignore_index=True)
    out_rows.to_csv(QUARANTINE, index=False)

    panel.loc[unprov, "notes"] = (
        "QUARANTINED 13 Dec 2026: extracted before revenue_tag and intensity_scale "
        "existed, so the denominator and the filed unit convention are both unknown "
        "and the row cannot be audited. Re-extract through fetch_brsr before using.")
    panel.loc[unphysical, "notes"] = (
        "QUARANTINED 13 Dec 2026: Scope 1+2 as filed is not a possible annual total "
        "for a listed company, so the numerator's unit was misread -- almost always "
        "million tonnes parsed as tonnes. Recoverable by rescaling the numerator, "
        "which fetch_brsr does not yet validate.")
    panel.loc[offsector, "notes"] = (
        f"QUARANTINED 13 Dec 2026: intensity is beyond {SECTOR_K:.0f}x this firm's "
        "sector prior, which at this width means a unit error rather than a firm "
        "that is unusually clean or dirty. Re-extract before using.")
    for (t, fy), why in KNOWN_BAD.items():
        m = (panel["ticker"] == t) & (panel["fiscal_year"] == fy)
        panel.loc[m, "notes"] = f"QUARANTINED 13 Dec 2026: {why}."
    panel.loc[drop, DATA_COLS] = pd.NA
    panel.to_csv(PANEL, index=False)

    now = panel[DATA_COLS].notna().all(axis=1).sum()
    print(f"\nquarantined {int(drop.sum())} rows -> {QUARANTINE.name}")
    print(f"panel now {now}/{len(panel)} complete ({100 * now / len(panel):.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
