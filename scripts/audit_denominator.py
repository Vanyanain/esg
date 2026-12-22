"""Which revenue figure did each company divide its emissions by?

Coal India's FY2023-24 filing carries three different revenue figures, in two
different units: Turnover 193,907.1 (crore), TotalRevenueOfTheCompany 150,293
(crore) and RevenueFromOperations 1,423,239,800,000 (rupees, = 142,324 crore).
Its own disclosed intensity reconciles against the last of these, not against the
turnover its Section A prints.

That is fine for reproducing Coal India's own number and a problem for everything
else. The optimiser compares carbon intensity ACROSS firms. If one firm divides by
net revenue from operations and another by gross turnover inclusive of statutory
levies, then part of what the carbon objective ranks is accounting convention
rather than emissions. For Coal India the two denominators differ by 36%.

This script measures how often that happens, by asking of each filing: which
candidate denominator, at which unit scaling, reproduces the intensity the company
itself filed?

Run:  python3 -I scripts/audit_denominator.py
"""
from __future__ import annotations

import glob
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
CRORE = 1e7
TOL = 0.02

SCOPE1 = "TotalScope1Emissions"
SCOPE2 = "TotalScope2Emissions"
INTENSITY = ("TotalScope1AndScope2EmissionsIntensityPerRupeeOfTurnover",
             "TotalScope1AndScope2EmissionsPerRupeeOfTurnover")
DENOMINATORS = ("RevenueFromOperations", "Turnover", "TotalRevenueOfTheCompany")


def facts_by_context(path: str) -> dict:
    root = etree.parse(path, etree.XMLParser(recover=True, huge_tree=True)).getroot()
    out: dict[str, dict[str, float]] = {}
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        tag = el.tag.split("}")[-1]
        ctx = el.get("contextRef", "")
        if ctx not in ("DCYMain", "DPYMain"):
            continue
        if tag != SCOPE1 and tag != SCOPE2 and tag not in INTENSITY and tag not in DENOMINATORS:
            continue
        try:
            v = float((el.text or "").strip())
        except ValueError:
            continue
        out.setdefault(ctx, {})[tag] = v
    return out


def main() -> int:
    rows = []
    for path in sorted(glob.glob(str(ROOT / "data/raw/brsr_xbrl/*.xml"))):
        sym = Path(path).name.split("_")[0]
        for ctx, d in facts_by_context(path).items():
            s1, s2 = d.get(SCOPE1), d.get(SCOPE2)
            filed = next((d[t] for t in INTENSITY if t in d), None)
            if s1 is None or s2 is None or not filed:
                continue
            total = s1 + s2
            winner, winner_cr = None, None
            for tag in DENOMINATORS:
                raw = d.get(tag)
                if not raw or raw <= 0:
                    continue
                # the same tag is filed in rupees by some and in crore by others,
                # so both readings are tested and whichever reconciles is believed
                for rev_cr in (raw / CRORE, raw):
                    if rev_cr < 100:
                        continue
                    for target in (filed * CRORE, filed):
                        if target <= 0:
                            continue
                        if abs(total / rev_cr / target - 1.0) < TOL:
                            winner, winner_cr = tag, rev_cr
                            break
                    if winner:
                        break
                if winner:
                    break
            avail = {t: d[t] for t in DENOMINATORS if d.get(t, 0) > 0}
            rows.append({"symbol": sym, "context": ctx, "reconciles_with": winner or "none",
                         "revenue_cr": winner_cr, "n_denominators_filed": len(avail),
                         **{f"has_{t}": t in avail for t in DENOMINATORS}})

    df = pd.DataFrame(rows).drop_duplicates(subset=["symbol", "context", "revenue_cr"])
    print(f"{len(df)} firm-years parsed from {len(set(df.symbol))} companies\n")

    print("which denominator reproduces the company's own filed intensity:")
    for k, v in Counter(df.reconciles_with).most_common():
        print(f"  {k:<28} {v:4d}  ({v/len(df):5.1%})")

    print("\nhow many revenue figures each filing carries:")
    for k, v in sorted(Counter(df.n_denominators_filed).items()):
        print(f"  {k} figure(s): {v:4d} filings")

    multi = df[(df.n_denominators_filed > 1) & (df.reconciles_with != "none")]
    print(f"\n{len(multi)} filings carry more than one revenue figure AND reconcile.")
    print("For those, the denominator the company chose is a real choice, not the")
    print("only number available - so the cross-firm comparability question is live.")

    out = ROOT / "results" / "denominator_audit.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
