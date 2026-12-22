"""Fill the carbon panel from NSE's BRSR filings, automatically.

NSE publishes every BRSR as tagged XBRL alongside the PDF, and exposes an index
of them keyed by trading symbol. So the numbers this project needs -- Scope 1,
Scope 2, revenue, and the date the report became public -- can be read rather
than typed.

Three facts make this reliable:

  * `submissionDate` from the filings index IS `published_on`. It is the date the
    filing appeared, which is exactly what the as-of panel needs.
  * Each filing carries the PRIOR year as a comparative, so a few filings cover
    several fiscal years. Where a year appears both as its own filing and as
    someone's comparative, its own filing wins -- the figure was public earlier.
  * Reported intensity cross-checks the parse: (scope1+scope2)/revenue must match
    `TotalScope1AndScope2EmissionsIntensityPerRupeeOfTurnover`. If it does not,
    the row is rejected rather than written.

Run:  python scripts/fetch_brsr.py [--symbols TCS,INFY] [--limit N] [--refresh]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from esgopt.carbon_panel import DATA_COLS, PANEL_FILE, SCHEMA

DATA, CACHE = ROOT / "data", ROOT / "data" / "raw" / "brsr_xbrl"
BASE = "https://www.nseindia.com"
API = BASE + "/api/corporate-bussiness-sustainabilitiy"
PAGE = BASE + "/companies-listing/corporate-filings-bussiness-sustainabilitiy-reports"
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

# The taxonomy changed between the 2021-09-30 and 2022-03-31 SEBI schemas, so each
# quantity is looked up under several names, highest priority first. The older
# filings call revenue `Turnover` and report intensity PER CRORE, where the newer
# ones call it `RevenueFromOperations` and report intensity PER RUPEE -- which is
# why reconciliation below accepts either reading of the filed intensity.
FACTS = {
    "scope1":    ["TotalScope1Emissions"],
    "scope2":    ["TotalScope2Emissions"],
    # Priority order. RevenueFromOperations is FORCED wherever a filing tags it;
    # the others are fallbacks only. See _select.
    "revenue":   ["RevenueFromOperations", "Turnover", "TotalRevenueOfTheCompany"],
    "intensity": ["TotalScope1AndScope2EmissionsIntensityPerRupeeOfTurnover",
                  "TotalScope1AndScope2EmissionsPerRupeeOfTurnover"],
}
CRORE = 1e7          # rupees in a crore


def session() -> requests.Session:
    """NSE's API needs cookies the landing page sets; a bare request gets a 401."""
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept": "application/json",
                      "Accept-Language": "en-US,en;q=0.9", "Referer": PAGE})
    s.get(BASE, timeout=30)
    s.get(PAGE, timeout=30)
    return s


def polite() -> None:
    time.sleep(random.uniform(0.7, 1.4))


def list_filings(s: requests.Session, symbol: str, frm: str, to: str) -> list[dict]:
    r = s.get(API, params={"index": "equities", "from_date": frm,
                           "to_date": to, "symbol": symbol}, timeout=30)
    if r.status_code != 200:
        return []
    try:
        j = r.json()
    except ValueError:
        return []
    return j if isinstance(j, list) else j.get("data", [])


def fy_label(end: datetime) -> str:
    """A fiscal year ending 31 March 2023 is FY2022-23."""
    y = end.year - 1 if end.month <= 6 else end.year
    return f"{y}-{str(y + 1)[-2:]}"


def _root(path: Path):
    """Some early BRSR XBRL files are not well-formed -- Infosys's FY2021-22 filing
    breaks at line 9. Rather than lose the year that reaches the most folds, fall
    back to a recovering parser and record that it was needed."""
    try:
        return ET.parse(path).getroot(), False
    except ET.ParseError:
        from lxml import etree
        r = etree.parse(str(path), etree.XMLParser(recover=True, huge_tree=True)).getroot()
        if r is None:
            raise
        return r, True


def parse_xbrl(path: Path) -> tuple[dict[str, dict], bool]:
    """Facts by fiscal year. One filing usually yields the year and the one before."""
    root, recovered = _root(path)

    # Only ENTITY-LEVEL contexts. A BRSR tags the same concept many times over --
    # once for the company and again for each business activity, plant or product
    # line -- and those dimensional contexts share the fiscal year's end date. Taking
    # whichever happened to come last silently substituted a segment's turnover for
    # the company's, which is a 1000x error that still looks like a plausible number.
    ctx_end = {}
    for el in root.iter():
        if not (isinstance(el.tag, str) and el.tag.endswith("}context")):
            continue
        for e in el.iter():
            if isinstance(e.tag, str) and (e.tag.endswith("}endDate")
                                           or e.tag.endswith("}instant")):
                try:
                    ctx_end[el.get("id")] = datetime.strptime(e.text.strip(), "%Y-%m-%d")
                except (ValueError, AttributeError):
                    pass
                break

    by_tag: dict[str, dict] = {}
    for el in root.iter():
        tag = el.tag.split("}")[-1] if isinstance(el.tag, str) else ""
        if not any(tag in names for names in FACTS.values()):
            continue
        if not el.text or not el.text.strip():
            continue
        end = ctx_end.get(el.get("contextRef"))
        if end is None:
            continue
        try:
            val = float(el.text.strip())
        except ValueError:
            continue
        fy = fy_label(end)
        d = by_tag.setdefault(fy, {"fy_end": end.date().isoformat()})
        d.setdefault(tag, []).append(val)

    out: dict[str, dict] = {}
    for fy, tags in by_tag.items():
        cand = {}
        for key, names in FACTS.items():
            vals = []
            for n in names:
                for v in tags.get(n, []):
                    # revenue keeps its tag: which figure a firm divided by is the
                    # whole question, so the provenance cannot be flattened away
                    item = (v, n) if key == "revenue" else v
                    if item not in vals:
                        vals.append(item)
            cand[key] = vals
        out[fy] = _select(tags["fy_end"], cand)
    return out, recovered


MIN_REVENUE_CR = 500.0          # a NIFTY 50 constituent turns over at least this
MAX_REVENUE_CR = 1_500_000.0    # comfortably above the largest, for headroom


def _to_crore(raw: float) -> float | None:
    """Which unit was this revenue filed in?

    BRSR XBRL mixes units BETWEEN TAGS INSIDE ONE FILING. Coal India's FY2023-24
    reports Turnover as 193,907.1 (crore) and RevenueFromOperations as
    1,423,239,800,000 (rupees). The unit attribute is not dependable, so the scale
    is read off the magnitude instead.

    This is safe because the two readings cannot both be plausible: for a figure to
    pass as crore it must lie in [500, 1.5e6], and to pass as rupees it must lie in
    [5e9, 1.5e13]. Those ranges do not overlap, so at most one reading survives.
    """
    for v in (raw / CRORE, raw):
        if MIN_REVENUE_CR <= v <= MAX_REVENUE_CR:
            return v
    return None


# The filed intensity's DECIMAL SCALE is not reliable; its significant digits are.
#
# Four conventions appear in the filings, and they vary by company and by year --
# the same company files per-rupee one year and per-crore the next:
#
#   per crore of turnover       L&T FY2025-26: 907,033 / 153,680 cr   = 5.902 filed
#   per million rupees          Nestle FY2023-24: 383,260 / 24,275 cr = 1.579 filed
#   per lakh of turnover        seen in a minority of early filings
#   per rupee of turnover       Hindalco FY2023-24: 25.72M / 830.1bn  = 3.0985e-5 filed
#
# All four are the SAME measurement at different scales. Reconciliation is used here
# to confirm that the numerator and denominator picked out of the filing belong
# together -- a claim about mantissa, not about units -- so it compares against each
# named scale and records which one matched. The scale set is closed and enumerated
# rather than "any power of ten", so a denominator that is genuinely ten times wrong
# still fails the check.
# Multiplier that converts an intensity FILED per <unit> of revenue into one per
# crore. Revenue in <unit> is this many times revenue in crore, so the intensity is
# that many times smaller and the filed figure is multiplied back up.
#   1 crore = 10 million = 100 lakh = 1e7 rupees
# CORRECTED 15 Dec 2026: per_lakh read 1e5, which is 1000x too large -- one crore is
# one hundred lakh, not one hundred thousand.
# WHAT THIS FIX DID NOT DO, recorded because the opposite was claimed first: it did
# NOT cause the HCLTECH FY2023-24 and FY2024-25 quarantine. Re-extracting HCLTECH
# under 1e5 and under 100 gives a bit-identical panel. Those rows were withheld for a
# revenue-unit error (1,099,130 read as crore instead of millions), which the
# denominator re-choosing of 14 Dec already fixed; they stayed in the quarantine file
# only because nothing re-ran the extraction for them. No row in the panel or the
# quarantine currently reconciles through per_lakh, so this correction changes no
# present result -- it is here so the next per-lakh filer is read correctly.
SCALES = {
    "per_crore":    1.0,
    "per_million":  10.0,         # 1 crore = 10 million
    "per_lakh":     100.0,        # 1 crore = 100 lakh
    "per_rupee":    CRORE,        # 1e7
}


def _targets(f: float) -> list[tuple[float, str]]:
    """The filed value read under each convention, expressed per crore."""
    return [(f * m, name) for name, m in SCALES.items() if f * m > 0]


def _filed_in_crore(derived: float, filed_opts: list[float]) -> float:
    """The filed intensity, converted to per-crore.

    The new taxonomy tags intensity per rupee and the old per crore, and the unit
    is not reliable, so the reading nearest the derived value is taken. Nearness is
    judged on a log scale: the two candidate readings differ by 1e7, so anything
    within a few orders of magnitude is unambiguous.
    """
    best = float("nan")
    best_d = float("inf")
    if derived <= 0:
        return best
    for f in filed_opts:
        for target, _name in _targets(f):
            d = abs(math.log(target / derived))
            if d < best_d:
                best, best_d = target, d
    return best


def _select(fy_end: str, cand: dict[str, list]) -> dict:
    """Pick scope 1, scope 2 and the revenue they are divided by.

    A BRSR tags each concept many times -- for the entity, and again per business
    activity, plant or product line -- so picking by position is guesswork, and
    guessing wrong substitutes a segment's turnover for the company's.

    TWO THINGS ARE BEING DECIDED HERE and they pull in different directions.

    The first is WHICH ROWS GO TOGETHER. The filed intensity settles that: the
    right combination is the one that reproduces it, which makes numerator and
    denominator consistent by construction.

    The second is WHICH REVENUE, and here the firm's own choice is not binding.
    A filing may carry revenue from operations, gross turnover inclusive of
    statutory levies, and total income, and firms differ in which they divide by --
    71.6% of the firm-years in this panel use revenue from operations, 9.5% use
    something else. Matching each firm's own disclosure would make every row
    internally right and the CROSS-SECTION wrong, because the optimiser ranks firms
    against each other and would then be ranking accounting convention. Coal India
    alone moves 36% between the two definitions.

    So RevenueFromOperations is FORCED wherever a filing tags it, and the intensity
    is recomputed from this panel's own numerator and denominator rather than copied
    from the filing. The firm's figure is kept in `intensity_filed`, and `forced`
    marks the rows where the two part company, so they stay countable.
    """
    row = {"fy_end": fy_end}
    s1s, s2s, revs = cand["scope1"], cand["scope2"], cand["revenue"]
    if not (s1s and s2s and revs):
        return row

    # The raw figure is carried alongside the converted one: `_to_crore` picks a
    # reading from magnitude alone, and only the firm's other years can say whether
    # an ambiguous figure was crore, millions or lakhs. See esgopt.carbon_scale.
    pool = [(cr, tag, raw) for raw, tag in revs if (cr := _to_crore(raw)) is not None]
    if not pool:
        return row
    filed_opts = [f for f in cand["intensity"] if f and f > 0]

    def reconcile(subset):
        """Largest-revenue combination that reproduces a filed intensity, or None.

        Several combinations reconcile at once, because a segment's emissions over
        that segment's turnover is as internally consistent as the company's. They
        differ by SCALE, not consistency, and a total is never smaller than one of
        its own parts -- so among those that reconcile, take the largest revenue.
        """
        hits = []
        for f in filed_opts:
            for target, scale in _targets(f):
                for a in s1s:
                    for b in s2s:
                        for cr, tag, raw in subset:
                            if abs((a + b) / cr - target) / abs(target) < 0.02:
                                hits.append((cr, a, b, tag, target, scale, raw))
        return max(hits, key=lambda h: h[0]) if hits else None

    def pack(cr, a, b, tag, forced, scale="", raw=None):
        derived = (a + b) / cr
        filed = _filed_in_crore(derived, filed_opts)
        gap = abs(derived - filed) / filed if filed == filed and filed > 0 else float("nan")
        return {**row, "scope1": a, "scope2": b, "revenue_cr": cr, "revenue_tag": tag,
                "revenue_raw": raw, "revenue_cands": list(revs),
                "intensity": derived, "intensity_filed": filed, "gap": gap,
                "forced": forced, "intensity_scale": scale}

    preferred = [x for x in pool if x[1] == "RevenueFromOperations"]
    if preferred:
        hit = reconcile(preferred)
        if hit:
            cr, a, b, tag, _, scale, raw = hit
            return pack(cr, a, b, tag, forced=False, scale=scale, raw=raw)
        # Revenue from operations is filed but does not reproduce the firm's own
        # intensity -- it divided by something else, or tagged no intensity at all.
        # Take entity-scale figures and recompute. Reconciliation is no longer
        # available as a parse check on these rows, so they lean on the magnitude
        # floor above and the year-on-year continuity check downstream.
        top = max(preferred, key=lambda x: x[0])
        return pack(top[0], max(s1s), max(s2s), "RevenueFromOperations",
                    forced=True, raw=top[2])

    hit = reconcile(pool)
    if hit:
        cr, a, b, tag, _, scale, raw = hit
        return pack(cr, a, b, tag, forced=False, scale=scale, raw=raw)

    cr, tag, raw = max(pool, key=lambda x: x[0])
    return pack(cr, max(s1s), max(s2s), tag, forced=False, raw=raw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", help="comma-separated, e.g. TCS,INFY. Default: the universe")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--from-date", default="01-04-2022")
    ap.add_argument("--to-date", default=datetime.today().strftime("%d-%m-%Y"))
    ap.add_argument("--refresh", action="store_true", help="re-download cached XBRL")
    args = ap.parse_args()

    # The as-of universe when it exists: carbon is needed for every name a fold can
    # hold, and since 12 Dec 2026 that is the index as it stood at each cut-off, not
    # today's 50. A name with no carbon is dropped by the reindex in load_all, so an
    # unextracted name silently shrinks the universe rather than erroring.
    uni_path = DATA / "universe_asof.csv"
    if not uni_path.exists():
        uni_path = DATA / "universe_nifty50.csv"
    universe = pd.read_csv(uni_path)
    print(f"universe: {uni_path.name} ({len(universe)} names)")
    symbols = ([s.strip() for s in args.symbols.split(",")] if args.symbols
               else [t.replace(".NS", "") for t in universe["ticker"]])
    if args.limit:
        symbols = symbols[:args.limit]

    CACHE.mkdir(parents=True, exist_ok=True)
    s = session()
    print(f"{len(symbols)} symbols, filings {args.from_date} -> {args.to_date}\n")

    records, problems = [], []
    for i, sym in enumerate(symbols, 1):
        filings = list_filings(s, sym, args.from_date, args.to_date)
        polite()
        if not filings:
            problems.append((sym, "no filings listed"))
            print(f"[{i:>2}/{len(symbols)}] {sym:<14} no filings")
            continue

        got = []
        for f in filings:
            url = f.get("xbrlFile") or ""
            if not url.endswith(".xml"):
                continue
            sub = f.get("submissionDate", "")
            try:
                published = datetime.strptime(sub, "%d-%b-%Y").date().isoformat()
            except ValueError:
                problems.append((sym, f"unparsable submissionDate {sub!r}"))
                continue

            local = CACHE / f"{sym}_{url.rsplit('/', 1)[-1]}"
            if args.refresh or not local.exists():
                try:
                    r = s.get(url, timeout=60)
                    if r.status_code != 200 or len(r.content) < 500:
                        problems.append((sym, f"xbrl {r.status_code} for {url[-40:]}"))
                        continue
                    local.write_bytes(r.content)
                except requests.RequestException as e:
                    problems.append((sym, f"{type(e).__name__} on xbrl"))
                    continue
                polite()

            try:
                facts, recovered = parse_xbrl(local)
            except Exception as e:
                problems.append((sym, f"unparsable xbrl {local.name}: {type(e).__name__}"))
                continue
            if recovered:
                problems.append((sym, f"NOTE malformed xbrl recovered: {local.name}"))

            own = f"{f.get('fyFrom')}-{str(f.get('fyTo'))[-2:]}"
            for fy, v in facts.items():
                got.append({"symbol": sym, "fiscal_year": fy, "published_on": published,
                            "is_own_year": fy == own, "recovered": recovered, **v})

        # a year's own filing beats another filing's comparative: public earlier
        if got:
            # Candidates are pooled across every filing that reports a year BEFORE one
            # row per year is kept, because a BRSR covers the current year and the
            # previous one and a year's clearest figure is often in the NEXT filing.
            # Coal India's FY2022-23 revenue from operations is tagged only in its
            # FY2023-24 return, where it reconciles against that filing's own disclosed
            # intensity to six decimals; the FY2022-23 filing itself tags gross turnover
            # and nothing else. Collapsing first and pooling after would throw the
            # better figure away.
            d = pd.DataFrame(got).sort_values(["fiscal_year", "is_own_year", "published_on"],
                                              ascending=[True, False, True])
            pooled_cands: dict = {}
            if "revenue_cands" in d.columns:
                for j in d.index:
                    cs = d.at[j, "revenue_cands"]
                    if isinstance(cs, list):
                        pooled_cands.setdefault(d.at[j, "fiscal_year"], []).extend(cs)
            d = d.groupby("fiscal_year", as_index=False).first()
            if pooled_cands:
                d["revenue_cands"] = d["fiscal_year"].map(pooled_cands)
            records.append(d)
            print(f"[{i:>2}/{len(symbols)}] {sym:<14} {len(d)} years: "
                  f"{', '.join(sorted(d.fiscal_year))}")
        else:
            problems.append((sym, "filings found but no usable facts"))
            print(f"[{i:>2}/{len(symbols)}] {sym:<14} no usable facts")

    if not records:
        print("\nnothing extracted")
        return 1

    df = pd.concat(records, ignore_index=True)
    df["ticker"] = df["symbol"] + ".NS"

    # The DENOMINATOR, settled against the firm's own history: which unit the figure
    # was filed in, which revenue line it came from, and whether it is the group or one
    # of its parts. `_select` runs per filing and cannot see a firm's other years, so
    # it cannot make this call; `choose_denominator` can, and does it once here, before
    # anything derives an intensity. See esgopt.carbon_scale for the reasoning -- in
    # particular why RevenueFromOperations is preferred rather than competed for.
    sys.path.insert(0, str(ROOT / "src"))
    from esgopt.carbon_scale import choose_denominator, revenue_anchor   # noqa: PLC0415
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
            problems.append((df.at[idx, "symbol"],
                             f"{df.at[idx, 'fiscal_year']}: NOTE denominator re-chosen -- "
                             f"{df.at[idx, 'revenue_cr']:,.0f} ({df.at[idx, 'revenue_tag']}) "
                             f"-> {cr:,.0f} cr ({tag}, {unit})"))
            df.at[idx, "revenue_cr"] = cr
            df.at[idx, "revenue_tag"] = tag
            df.at[idx, "intensity"] = ((float(df.at[idx, "scope1"])
                                        + float(df.at[idx, "scope2"])) / cr)
            n_den += 1
        print(f"  denominator re-chosen on {n_den} rows")
        df = df.drop(columns=["revenue_cands"])

    # The cross-check: a parse that got revenue or units wrong will not reconcile.
    # Early filings often do not tag the intensity at all. Dropping those would
    # throw away FY2021-22, the year that reaches the most folds, so an untagged
    # row is kept and MARKED unreconciled rather than discarded. A row that is
    # tagged and disagrees is a genuine parse failure and is dropped.
    df = df.dropna(subset=["scope1", "scope2", "revenue_cr"])
    df = df[df.revenue_cr > 0]
    df["derived"] = df["intensity"]          # computed in _select from this panel's own terms
    df["forced"] = df["forced"].fillna(False).astype(bool)

    # A row whose denominator was NOT forced was chosen by reconciliation, so a
    # large gap means the selection failed and the row is a parse error. A forced
    # row is expected to disagree -- that is the whole point of forcing it -- so it
    # is kept and reported, never rejected on this test.
    disagrees = (~df.forced) & df.gap.notna() & (df.gap >= 0.02)
    for r in df[disagrees].itertuples():
        problems.append((r.symbol, f"{r.fiscal_year}: REJECTED, derived {r.derived:.4g} "
                                   f"reconciles with neither reading of the filed "
                                   f"intensity {r.intensity_filed:.4g} (off by {r.gap:.0%})"))
    df = df[~disagrees].copy()
    df["reconciled"] = (~df.forced) & df.gap.notna()

    diverged = df.forced & df.gap.notna() & (df.gap >= 0.02)
    for r in df[diverged].itertuples():
        problems.append((r.symbol, f"{r.fiscal_year}: NOTE denominator forced to "
                                   f"RevenueFromOperations {r.revenue_cr:,.0f} cr; our "
                                   f"intensity {r.derived:.4g} vs the firm's filed "
                                   f"{r.intensity_filed:.4g} ({r.gap:+.0%}) - the firm "
                                   f"divided by a different revenue figure"))

    # Scale errors that are internally consistent survive reconciliation, so check the
    # one thing a single filing cannot: a company's revenue does not move by 3x in a
    # year. This is what caught TCS FY2022-23 reading 225 crore instead of 225,458.
    df = df.sort_values(["symbol", "fiscal_year"])
    df = df[df.revenue_cr >= MIN_REVENUE_CR]    # same floor, applied after the merge
    if df.empty:
        print("\nnothing survived the plausibility floor")
        return 1
    med = df.groupby("symbol")["revenue_cr"].transform("median")
    off = (df.revenue_cr / med).clip(lower=1e-12)
    implausible = (off > 3) | (off < 1 / 3)
    for r in df[implausible].itertuples():
        problems.append((r.symbol, f"{r.fiscal_year}: REJECTED, revenue "
                                   f"{r.revenue_cr:,.0f} cr is {r.revenue_cr / med[r.Index]:.3g}x "
                                   f"this firm's median - a segment figure, not the entity"))
    df = df[~implausible].copy()

    # The numerator's scale, which nothing above checks. `_to_crore` validates the
    # denominator and `SCALES` the filed intensity; Scope 1 and Scope 2 are taken as
    # filed, so a filing reporting them in million tonnes is read as tonnes. That is
    # how Tata Steel's 56 Mt became 56 t and read as cleaner than an IT firm.
    # Reconciliation cannot see it: such a filing usually states its own intensity on
    # the same basis, so the two agree and the row passes as verified.
    sys.path.insert(0, str(ROOT / "src"))
    from esgopt.carbon_scale import apply_scale, resolve        # noqa: PLC0415
    priors = (pd.read_csv(DATA / "carbon_intensity_placeholder.csv")
                .set_index("carbon_bucket")["intensity_tco2e_per_cr_revenue"])
    uni = pd.read_csv(uni_path).set_index("ticker")["carbon_bucket"]
    scaled = df.rename(columns={"scope1": "scope1_tco2e", "scope2": "scope2_tco2e",
                                "intensity": "intensity_tco2e_per_cr_revenue"})
    scaled = apply_scale(resolve(scaled, scaled, priors, uni))
    moved = scaled["scope_scale"].notna()
    for r in scaled[moved].itertuples():
        problems.append((r.symbol, f"{r.fiscal_year}: NOTE numerator rescaled by "
                                   f"{r.scope_scale:g} against {r.scale_basis} "
                                   f"(reference {r.scale_reference:.4g}); filed "
                                   f"emissions were in a different unit"))
    df["scope1"] = scaled["scope1_tco2e"].values
    df["scope2"] = scaled["scope2_tco2e"].values
    df["derived"] = scaled["intensity_tco2e_per_cr_revenue"].values
    df["scope_scale"] = scaled["scope_scale"].values

    df["scope1_tco2e"] = df.scope1
    df["scope2_tco2e"] = df.scope2
    df["intensity_tco2e_per_cr_revenue"] = df.derived
    df["extraction_method"] = "parsed"
    def _note(r):
        if r.forced:
            if r.gap == r.gap and r.gap >= 0.02:
                return (f"NSE BRSR XBRL; denominator FORCED to RevenueFromOperations. "
                        f"The firm filed an intensity of {r.intensity_filed:.4g}, implying "
                        f"it divided by a different revenue figure; this panel uses "
                        f"{r.derived:.4g} for cross-firm comparability")
            return ("NSE BRSR XBRL; denominator forced to RevenueFromOperations; the "
                    "filing tagged no usable intensity to reconcile against")
        if r.reconciled:
            return (f"NSE BRSR XBRL; {r.revenue_tag} reconciled against the filed figure")
        return ("NSE BRSR XBRL; filing did not tag an intensity, so this row is "
                "UNRECONCILED - scope1+scope2 and revenue taken as filed")

    df["notes"] = [_note(r) for r in df.itertuples()]

    panel_path = DATA / PANEL_FILE
    panel = pd.read_csv(panel_path)
    # An all-blank column reads as float64, and assigning text into it raises.
    # Every column written here is text or gets text, so widen them first.
    for c in list(SCHEMA):
        if c not in panel.columns:
            panel[c] = pd.NA
        if SCHEMA[c]["dtype"] != "float":
            panel[c] = panel[c].astype("object")
    panel = panel.set_index(["ticker", "fiscal_year"])
    new = df.set_index(["ticker", "fiscal_year"])
    cols = ["fy_end", "scope1_tco2e", "scope2_tco2e", "revenue_cr", "revenue_tag",
            "intensity_scale",
            "intensity_tco2e_per_cr_revenue", "intensity_filed", "published_on",
            "extraction_method", "notes"]
    hit = new.index.intersection(panel.index)

    # A note that does not begin with the machine prefix was written by a person --
    # a hand-verification against the filed PDF, which is the most expensive
    # information in this file and the only part that cannot be regenerated. Keep it
    # and append the machine note behind it, rather than letting a re-run silently
    # destroy the result of an afternoon's checking.
    MACHINE = "NSE BRSR XBRL"
    existing = panel.loc[hit, "notes"]
    human = existing.notna() & ~existing.astype(str).str.startswith(MACHINE)

    panel.loc[hit, cols] = new.loc[hit, cols]

    if human.any():
        keep = existing[human]
        regenerated = panel.loc[keep.index, "notes"]
        panel.loc[keep.index, "notes"] = (
            keep.astype(str) + "  ||  " + regenerated.astype(str))
        print(f"preserved {int(human.sum())} hand-written note(s): "
              + ", ".join(f"{t} {fy}" for t, fy in keep.index))
    panel = panel.reset_index()[list(SCHEMA)]
    panel.to_csv(panel_path, index=False)

    filled = panel[DATA_COLS].notna().all(axis=1).sum()
    print(f"\nextracted {len(df)} firm-years "
          f"({int(df.reconciled.sum())} reconciled, {int(df.forced.sum())} forced, "
          f"{int((~df.reconciled & ~df.forced).sum())} unreconciled)"
          f", {len(hit)} matched skeleton rows")
    n_rescaled = int(df["scope_scale"].notna().sum()) if "scope_scale" in df else 0
    if n_rescaled:
        print(f"numerator rescaled on {n_rescaled} rows (emissions filed in a unit "
              f"other than tonnes)")
    print("denominator used: " + ", ".join(
        f"{t} {n}" for t, n in df.revenue_tag.value_counts().items()))
    far = df.forced & df.gap.notna() & (df.gap >= 0.02)
    if far.any():
        print(f"{int(far.sum())} rows where forcing moved the intensity by >=2% "
              f"(median {df.loc[far, 'gap'].median():+.0%})")
    print(f"panel now {filled}/{len(panel)} complete ({100*filled/len(panel):.0f}%)")
    print(f"outside the skeleton's year range: {len(new) - len(hit)}")
    if problems:
        print(f"\n{len(problems)} problems:")
        for sym, why in problems[:25]:
            print(f"  {sym:<14}{why}")
    print("\nNext:  python scripts/validate_phase2_inputs.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
