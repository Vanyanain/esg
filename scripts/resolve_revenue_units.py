"""Resolve the revenue denominator -- its unit, its line and its entity -- by anchoring.

`esgopt.carbon_scale.resolve_revenue_unit` decides, for one filed figure, which unit
it was filed in, by placing it against the firm's own unambiguously rupee-filed facts.
See that module for why the anchor works and why the acceptance band is as wide as it
is. This script applies it to the panel as it stands.

Every revenue figure the cached filings tag for a firm-year is gathered and handed to
`choose_denominator`, which keeps the readings its firm's rupee-filed anchor can place,
prefers RevenueFromOperations over the other lines, and takes the largest reading of
that line. See that function for why each of those three steps is the way it is; the
short version is that the unit comes from the anchor, the line must be preferred rather
than competed for or heavy emitters get a 27% discount, and the largest reading of the
preferred line is the consolidated entity rather than one of its parts.

`_select` picks a denominator per filing and cannot see the firm's other years, so it
cannot do this; that is why it happens here, over the assembled panel.

Run:  python3 -I scripts/resolve_revenue_units.py [--apply]
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from fetch_brsr import FACTS, fy_label                                   # noqa: E402
from esgopt.carbon_panel import DATA_COLS, PANEL_FILE                    # noqa: E402
from esgopt.carbon_scale import choose_denominator, revenue_anchor     # noqa: E402

CACHE = ROOT / "data/raw/brsr_xbrl"
PANEL = ROOT / "data" / PANEL_FILE
DENOMINATORS = tuple(FACTS["revenue"])
MATCH_TOL = 1e-6


def raw_revenue_facts() -> pd.DataFrame:
    """Every raw revenue figure in the cache, by firm and fiscal year."""
    rows = []
    for path in sorted(CACHE.glob("*.xml")):
        sym = path.name.split("_")[0]
        try:
            root = etree.parse(str(path),
                               etree.XMLParser(recover=True, huge_tree=True)).getroot()
        except Exception:                                        # noqa: BLE001
            continue
        ends = {}
        for el in root.iter():
            if not (isinstance(el.tag, str) and el.tag.endswith("}context")):
                continue
            for e in el.iter():
                if isinstance(e.tag, str) and (e.tag.endswith("}endDate")
                                               or e.tag.endswith("}instant")):
                    try:
                        ends[el.get("id")] = datetime.strptime(e.text.strip(), "%Y-%m-%d")
                    except (ValueError, AttributeError):
                        pass
                    break
        for el in root.iter():
            if not isinstance(el.tag, str):
                continue
            tag = el.tag.split("}")[-1]
            if tag not in DENOMINATORS:
                continue
            end = ends.get(el.get("contextRef"))
            if end is None or not el.text:
                continue
            try:
                raw = float(el.text.strip())
            except ValueError:
                continue
            rows.append({"ticker": sym + ".NS", "fiscal_year": fy_label(end),
                         "tag": tag, "raw": raw})
    return pd.DataFrame(rows).drop_duplicates()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    panel = pd.read_csv(PANEL)
    filled = panel[DATA_COLS].notna().all(axis=1)
    print(f"panel {len(panel)} rows, {int(filled.sum())} filled")

    facts = raw_revenue_facts()
    anchors = revenue_anchor(facts)
    print(f"{len(facts)} raw revenue facts; anchors for {len(anchors)} firms "
          f"(every firm needs one unambiguously rupee-filed figure)\n")

    by_year = {k: list(zip(g["raw"], g["tag"]))
               for k, g in facts.groupby(["ticker", "fiscal_year"])}

    changes, unplaced = [], 0
    for i in panel.index[filled]:
        t, fy = panel.at[i, "ticker"], panel.at[i, "fiscal_year"]
        stored = float(panel.at[i, "revenue_cr"])
        facts = by_year.get((t, fy), [])
        if not facts:
            continue

        found = choose_denominator(facts, anchors.get(t, float("nan")))
        if found is None:
            unplaced += 1
            continue
        cr, unit, tag = found
        if abs(cr - stored) <= 0.01 * max(stored, 1.0):
            continue
        changes.append({"i": i, "ticker": t, "fiscal_year": fy,
                        "was": stored, "was_tag": panel.at[i, "revenue_tag"],
                        "now": cr, "unit": unit, "tag": tag,
                        "anchor": anchors.get(t, float("nan"))})

    print(f"{unplaced} filled rows had no reading the anchor could place and were "
          f"left alone")
    if not changes:
        print("\nno row needs a different denominator")
        return 0

    ch = pd.DataFrame(changes)
    # A bigger denominator means a smaller intensity, so the sign flips here. Stated
    # as the change in INTENSITY, which is the quantity the optimiser sees.
    ch["pct"] = 100 * (ch["was"] / ch["now"] - 1)
    print(f"\n{len(ch)} rows take a different denominator "
          f"(intensity falls on {int((ch['pct'] < 0).sum())}, "
          f"rises on {int((ch['pct'] > 0).sum())}):")
    for r in ch.sort_values("pct").itertuples():
        moved = "" if r.was_tag == r.tag else f"  {r.was_tag} -> {r.tag}"
        print(f"  {r.ticker:<16}{r.fiscal_year}  {r.was:>12,.0f} -> {r.now:>10,.0f} cr  "
              f"({r.unit}; intensity {r.pct:+6.1f}%){moved}")

    if not args.apply:
        print("\nnothing written. re-run with --apply.")
        return 0

    for r in ch.itertuples():
        s1 = float(panel.at[r.i, "scope1_tco2e"])
        s2 = float(panel.at[r.i, "scope2_tco2e"])
        panel.at[r.i, "revenue_cr"] = r.now
        panel.at[r.i, "intensity_tco2e_per_cr_revenue"] = (s1 + s2) / r.now
        panel.at[r.i, "revenue_tag"] = r.tag
        note = str(panel.at[r.i, "notes"] or "")
        panel.at[r.i, "notes"] = (
            f"{note}  ||  denominator resolved by anchoring 14 Dec 2026: {r.tag} read "
            f"as {r.unit} = {r.now:,.0f} cr (was {r.was:,.0f} from {r.was_tag}), "
            f"against this firm's rupee-filed anchor of {r.anchor:,.0f} cr").strip(" |")
    panel.to_csv(PANEL, index=False)
    print(f"\nwrote {PANEL.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
