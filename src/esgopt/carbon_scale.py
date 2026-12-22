"""Validating the SCALE of the emissions numerator, which nothing else does.

`fetch_brsr._to_crore` validates the scale of the revenue denominator against a
magnitude band, and `SCALES` validates the filed intensity against the four
conventions the SEBI taxonomy mixes. Scope 1 and Scope 2 are taken exactly as
filed, and a filing that reports them in million tonnes is read as tonnes.

Reconciliation cannot catch it. A filing that states emissions in million tonnes
usually states its own intensity on the same basis, so numerator and denominator
agree, the row reconciles, and the error passes as verified. Where the filing tags
no intensity at all there is no check whatsoever -- and those are the rows that
were wrong: Tata Steel's 56 Mt of Scope 1 stored as 56 t, NTPC's 352 Mt as 352 t.

The check has to be a POST-PASS over the assembled panel, not part of `_select`.
`_select` sees one fiscal year of one filing and cannot know what the same firm
reported in the years either side of it, which is the only evidence available.

HOW A SCALE IS CHOSEN

Each candidate is a power of a thousand, because that is what the error is: tonnes,
thousand tonnes, million tonnes. The scale chosen is the one bringing the row's
intensity closest to a reference, and the correction is accepted only when the row
was more than `ACCEPT_DECADES` away from that reference to begin with and lands
inside it afterwards.

Restricting the candidates to powers of a thousand is what makes this safe. The
smallest correction available is a factor of 1000, so a row can only be touched if
it sits at least two orders of magnitude from its reference. A firm that is merely
unusual for its sector -- Power Grid transmitting rather than generating, Bosch
making components rather than cars -- is nowhere near that far out and cannot be
rescaled by this rule. A tenfold error, which the denominator does suffer, is
deliberately NOT in the candidate set: at that distance a real firm and a mis-scaled
one are no longer distinguishable, and guessing would start overwriting measurements.

THE REFERENCE

The firm's own reconciled rows, by median, when it has any: those had numerator and
denominator checked against each other, and NTPC rescaled by 1e6 lands at 1946
against its own reconciled 1923. Where every row of a firm was rejected -- Tata
Steel -- the sector prior stands in, which is weaker and is recorded as such in
`scale_basis` so the two cases stay countable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

#: Powers of a thousand, in both directions: tonnes, thousand tonnes, million tonnes.
NUMERATOR_SCALES: tuple[float, ...] = (1e-6, 1e-3, 1.0, 1e3, 1e6)

#: How far from the reference a row may land and still be called repaired, in orders
#: of magnitude. One decade: within a factor of ten.
ACCEPT_DECADES = 1.0


def firm_reference(panel: pd.DataFrame) -> pd.Series:
    """Median intensity per ticker over rows whose scale was confirmed.

    A row carrying `intensity_scale` reconciled against the filed intensity under a
    named convention, so its numerator and denominator were checked against each
    other. Rows without it are the ones in question and must not vote on their own
    reference.
    """
    ok = panel.dropna(subset=["intensity_tco2e_per_cr_revenue"])
    ok = ok[ok["intensity_scale"].notna()]
    return ok.groupby("ticker")["intensity_tco2e_per_cr_revenue"].median()


def resolve(rows: pd.DataFrame, panel: pd.DataFrame, priors: pd.Series,
            buckets: pd.Series) -> pd.DataFrame:
    """Add `scope_scale`, `scale_basis` and `scale_reference` to `rows`.

    `rows` are candidates for repair; `panel` supplies the reference. A row the rule
    declines keeps `scope_scale` of NaN, which the caller reads as "leave it alone".
    """
    out = rows.copy()
    ref_firm = firm_reference(panel)
    ref_prior = buckets.reindex(out["ticker"].values).map(priors).values
    ref = out["ticker"].map(ref_firm).values
    basis = np.where(pd.notna(ref), "firm reconciled rows", "sector prior")
    ref = np.where(pd.notna(ref), ref, ref_prior).astype(float)

    scales, verdicts = [], []
    for i, (intensity, r) in enumerate(zip(out["intensity_tco2e_per_cr_revenue"], ref)):
        if not (np.isfinite(intensity) and intensity > 0 and np.isfinite(r) and r > 0):
            scales.append(np.nan)
            verdicts.append("no reference, or a zero that cannot be rescaled")
            continue
        off0 = abs(np.log10(intensity / r))
        best = min(NUMERATOR_SCALES, key=lambda s: abs(np.log10(intensity * s / r)))
        off1 = abs(np.log10(intensity * best / r))
        if best == 1.0 or off0 <= ACCEPT_DECADES:
            scales.append(np.nan)
            verdicts.append("already within a decade of its reference")
        elif off1 <= ACCEPT_DECADES:
            scales.append(best)
            verdicts.append(f"numerator rescaled by {best:g}")
        else:
            scales.append(np.nan)
            verdicts.append("no power of a thousand brings it into range")
        _ = i

    out["scope_scale"] = scales
    out["scale_basis"] = np.where(pd.notna(scales), basis, "")
    out["scale_reference"] = np.where(pd.notna(scales), ref, np.nan)
    out["scale_verdict"] = verdicts
    return out


def apply_scale(rows: pd.DataFrame) -> pd.DataFrame:
    """Multiply the numerator through and recompute the intensity from it.

    The intensity is recomputed rather than scaled directly, so the stored value
    stays exactly `(scope1 + scope2) / revenue_cr` and the validator's re-derivation
    check still passes.
    """
    out = rows.copy()
    s = out["scope_scale"].astype(float)
    hit = s.notna()
    for col in ("scope1_tco2e", "scope2_tco2e"):
        out.loc[hit, col] = out.loc[hit, col] * s[hit]
    out.loc[hit, "intensity_tco2e_per_cr_revenue"] = (
        (out.loc[hit, "scope1_tco2e"] + out.loc[hit, "scope2_tco2e"])
        / out.loc[hit, "revenue_cr"])
    return out


# ---------------------------------------------------------------------------
# The revenue denominator's unit, resolved by anchoring rather than by a list.
# ---------------------------------------------------------------------------
#
# `fetch_brsr._to_crore` reads the denominator's scale off its magnitude, trying
# rupees and crore. Those two bands do not overlap, so the reading is unambiguous --
# but they are not the only units in the taxonomy. `SCALES` already recognises
# per_million and per_lakh for the filed INTENSITY, and the same filings use them for
# revenue: Dr Reddy's FY2024-25 is tagged 326,439, which is 326,439 million, or 32,644
# crore, exactly its published figure. Read as crore the firm comes out ten times too
# large, and because the resulting intensity then becomes the reference its other
# years are judged against, the one correct year is the one that gets rejected.
#
# Magnitude alone cannot settle this. 326,439 is a plausible revenue in crore and a
# plausible revenue in millions, and the two readings differ by the same factor as a
# firm that is genuinely cleaner than its sector -- the one thing no rule here may
# overwrite. What does settle it is the firm's own history.
#
# A raw value at or above RUPEE_FLOOR can ONLY be rupees: as millions it would imply
# a revenue above fifty thousand crore of crore, and as lakhs more still, both far
# outside the plausible band. So every such fact is an unambiguous anchor, and all 83
# firms in this universe file at least one. The anchor fixes the firm's order of
# magnitude; an ambiguous year is then read in whichever unit lands within
# ANCHOR_FACTOR of it.
#
# ANCHOR_FACTOR is 4, which is wide on purpose. Revenue grows, and these filings
# switch between standalone and consolidated across years -- HCL Technologies files
# 85,651 crore consolidated for FY2021-22 and 46,276 crore standalone for FY2022-23 --
# so a factor of two between neighbouring years is ordinary and must not be "fixed".
# The candidate readings differ by factors of ten and a hundred, so a band of four
# separates the unit question from the consolidation question cleanly: at most one
# reading can satisfy it.

#: At or above this, a raw revenue figure can only be rupees.
RUPEE_FLOOR = 5e9
#: Plausible annual revenue for a listed Indian large cap, in crore.
MIN_REVENUE_CR, MAX_REVENUE_CR = 500.0, 1_500_000.0
#: Divisors taking a filed figure to crore.
REVENUE_UNITS: dict[str, float] = {"rupees": 1e7, "crore": 1.0,
                                   "millions": 10.0, "lakhs": 100.0}
#: How far from the anchor a reading may sit and still be accepted.
ANCHOR_FACTOR = 4.0


def revenue_anchor(raw_facts: pd.DataFrame) -> pd.Series:
    """Each firm's revenue scale in crore, from its unambiguously rupee-filed facts.

    `raw_facts` needs `ticker`, `fiscal_year` and `raw`. Within a year the largest
    reading is taken, because a BRSR tags revenue for the entity and again per
    segment and an entity total is never smaller than one of its own parts; across
    years the median, so one odd filing cannot move the anchor.
    """
    a = raw_facts[raw_facts["raw"] >= RUPEE_FLOOR].copy()
    a["cr"] = a["raw"] / REVENUE_UNITS["rupees"]
    a = a[(a["cr"] >= MIN_REVENUE_CR) & (a["cr"] <= MAX_REVENUE_CR)]
    if a.empty:
        return pd.Series(dtype=float)
    per_year = a.groupby(["ticker", "fiscal_year"])["cr"].max()
    return per_year.groupby("ticker").median()


def resolve_revenue_unit(raw: float, anchor: float) -> tuple[float, str] | None:
    """The filed figure in crore, and the unit it was filed in.

    Returns None when no reading lands within `ANCHOR_FACTOR` of the anchor, which
    is the honest answer for a figure this rule cannot place -- a segment total, or
    a firm whose anchor is itself wrong.
    """
    if not (np.isfinite(raw) and raw > 0 and np.isfinite(anchor) and anchor > 0):
        return None
    best, best_off = None, np.inf
    for name, div in REVENUE_UNITS.items():
        cr = raw / div
        if not (MIN_REVENUE_CR <= cr <= MAX_REVENUE_CR):
            continue
        off = abs(np.log10(cr / anchor))
        if off < best_off:
            best, best_off = (cr, name), off
    if best is None or best_off > np.log10(ANCHOR_FACTOR):
        return None
    return best


#: The revenue line to prefer when a filing tags more than one.
PREFERRED_TAG = "RevenueFromOperations"


def choose_denominator(facts, anchor: float, prefer: str = PREFERRED_TAG):
    """The revenue denominator: the largest in-band reading of the preferred line.

    `facts` is an iterable of (raw, tag) pairs -- every revenue figure the filings
    tag for one firm-year, in whatever units they were filed in. Returns
    (crore, unit, tag), or None when the anchor cannot place any of them.

    Three things are decided here at once, and the order matters.

    **Which unit.** As `resolve_revenue_unit`, but across every candidate rather than
    one: only readings within `ANCHOR_FACTOR` of the firm's own rupee-filed anchor
    survive.

    **Which line.** A BRSR may tag RevenueFromOperations, Turnover and
    TotalRevenueOfTheCompany for the same year, and they are not the same quantity.
    Coal India FY2023-24 files 142,324 crore of revenue from operations and 193,907
    crore of turnover; the difference is levies, and dividing emissions by the larger
    makes the firm look 27% cleaner than it is. So the preferred line wins whenever it
    is present, and the others are a fallback rather than a competitor. Taking the
    largest reading regardless of line moves 44 firm-years in this panel and lowers
    the intensity on every single one -- a one-sided shift is the signature of an
    inflated denominator, not a corrected one, and it lands hardest on exactly the
    heavy emitters the carbon objective exists to penalise.

    **Which entity.** Within the preferred line the largest in-band reading is taken,
    because a filing tags revenue for the group and again for the parent alone or for
    one segment, and a consolidated total is never smaller than its own parts. This is
    what makes the rule agree with published accounts: on FY2022-23 it recovers
    Infosys at 146,767 crore, Cipla at 22,753, Tech Mahindra at 53,290 and Coal India
    at 138,252, each matching the figure in that company's annual report, where
    choosing the smaller reading had given the standalone entity or the gross sales.
    """
    if not np.isfinite(anchor) or anchor <= 0:
        return None
    band = np.log10(ANCHOR_FACTOR)
    cands = []
    for raw, tag in facts:
        if not (np.isfinite(raw) and raw > 0):
            continue
        for unit, div in REVENUE_UNITS.items():
            cr = raw / div
            if (MIN_REVENUE_CR <= cr <= MAX_REVENUE_CR
                    and abs(np.log10(cr / anchor)) <= band):
                cands.append((cr, unit, tag))
    if not cands:
        return None
    preferred = [c for c in cands if c[2] == prefer]
    return max(preferred or cands, key=lambda c: c[0])
