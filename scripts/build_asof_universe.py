"""Extend the universe to every name the as-of membership ever contained.

`universe_nifty50.csv` describes today's 50 constituents. An as-of study also holds
names that have since left, and `load_carbon` maps ticker -> carbon_bucket through
this file, so a name absent from it gets no carbon and is silently dropped by the
reindex in `load_all`. The universe therefore has to be widened before the as-of
membership can be used at all.

Written as a separate file, not an edit to the existing one, for the same reason
`load_prices_asof` is a separate function: every number in `results/` came from the
50-name universe, and widening it in place would move results that are meant to be
fixed until a run deliberately opts in.

THE SECTOR BUCKETS HERE ARE PROVISIONAL. They are placeholder carbon priors, and
three of them are poor fits flagged in `bucket_fit`: an airline's Scope 1 is far
above any available bucket, and defence electronics and heavy engineering have no
natural home among these sixteen. Those three names must come from BRSR before any
result is reported. Extraction currently covers the 50 current constituents only;
extending it to these 33 is the outstanding data task.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt.constituents import ConstituentHistory

# ticker -> (company, nse_sector, carbon_bucket, bucket_fit)
ADDED = {
    "ACC":        ("ACC",                        "Construction Materials", "cement",        "good"),
    "AMBUJACEM":  ("Ambuja Cements",              "Construction Materials", "cement",        "good"),
    "AUROPHARMA": ("Aurobindo Pharma",            "Healthcare",             "pharma",        "good"),
    "BANKBARODA": ("Bank of Baroda",              "Financial Services",     "financials",    "good"),
    "BEL":        ("Bharat Electronics",          "Capital Goods",          "consumer_durables", "POOR - defence electronics has no bucket; this is an assembly-intensity guess"),
    "BHEL":       ("Bharat Heavy Electricals",    "Capital Goods",          "construction",  "POOR - heavy engineering; between construction and metals"),
    "BOSCHLTD":   ("Bosch",                       "Automobile",             "auto",          "good"),
    "BSE":        ("BSE",                         "Financial Services",     "financials",    "good"),
    "CAIRN":      ("Cairn India",                 "Oil Gas & Consumable Fuels", "oil_gas",   "good"),
    "DLF":        ("DLF",                         "Realty",                 "construction",  "good"),
    "ETERNAL":    ("Eternal (formerly Zomato)",   "Consumer Services",      "it",            "fair - platform business, low direct emissions"),
    "GAIL":       ("GAIL India",                  "Oil Gas & Consumable Fuels", "oil_gas",   "good"),
    "HDFC":       ("Housing Development Finance", "Financial Services",     "financials",    "good"),
    "HINDPETRO":  ("Hindustan Petroleum",         "Oil Gas & Consumable Fuels", "oil_gas",   "good"),
    "IDEA":       ("Vodafone Idea",               "Telecommunication",      "telecom",       "good"),
    "IDFC":       ("IDFC",                        "Financial Services",     "financials",    "good"),
    "INDIGO":     ("InterGlobe Aviation",         "Services",               "logistics",     "POOR - aviation Scope 1 far exceeds every bucket here"),
    "INDUSTOWER": ("Indus Towers",                "Telecommunication",      "telecom",       "good"),
    "IOC":        ("Indian Oil",                  "Oil Gas & Consumable Fuels", "oil_gas",   "good"),
    "JINDALSTEL": ("Jindal Steel & Power",        "Metals & Mining",        "metals",        "good"),
    "JIOFIN":     ("Jio Financial Services",      "Financial Services",     "financials",    "good"),
    "LTIM":       ("LTIMindtree",                 "Information Technology", "it",            "good"),
    "LUPIN":      ("Lupin",                       "Healthcare",             "pharma",        "good"),
    "MAXHEALTH":  ("Max Healthcare",              "Healthcare",             "healthcare_svc","good"),
    "NMDC":       ("NMDC",                        "Metals & Mining",        "mining",        "good"),
    "PNB":        ("Punjab National Bank",        "Financial Services",     "financials",    "good"),
    "SAMMAANCAP": ("Sammaan Capital",             "Financial Services",     "financials",    "good"),
    "SHREECEM":   ("Shree Cement",                "Construction Materials", "cement",        "good"),
    "TATAPOWER":  ("Tata Power",                  "Power",                  "power",         "good"),
    "TMPV":       ("Tata Motors Passenger Vehicles", "Automobile",          "auto",          "good"),
    "TRENT":      ("Trent",                       "Consumer Services",      "fmcg",          "fair - apparel retail, little direct emission"),
    "VEDL":       ("Vedanta",                     "Metals & Mining",        "metals",        "good"),
    "YESBANK":    ("Yes Bank",                    "Financial Services",     "financials",    "good"),
    "ZEEL":       ("Zee Entertainment",           "Media",                  "it",            "fair - broadcasting, low direct emission"),
}


def main() -> int:
    cur = pd.read_csv(ROOT / "data" / "universe_nifty50.csv")
    cur["provenance"] = "current_membership"
    cur["bucket_fit"] = "good"

    hist = ConstituentHistory(pd.read_csv(ROOT / "data" / "nifty50_constituents_wikipedia.csv"))
    ever = {t.replace(".NS", "") for t in hist.ever()}
    need = sorted(ever - {t.replace(".NS", "") for t in cur.ticker})

    unmapped = [t for t in need if t not in ADDED]
    if unmapped:
        print(f"ERROR: no sector mapping for {unmapped}")
        print("Add them to ADDED above; guessing a bucket in code is not acceptable here.")
        return 1

    rows = [{"ticker": f"{t}.NS", "company": ADDED[t][0], "nse_sector": ADDED[t][1],
             "carbon_bucket": ADDED[t][2], "provenance": "left_index_or_added_later",
             "bucket_fit": ADDED[t][3]} for t in need]
    out = pd.concat([cur, pd.DataFrame(rows)], ignore_index=True)

    sector = pd.read_csv(ROOT / "data" / "carbon_intensity_placeholder.csv")
    unknown = set(out.carbon_bucket) - set(sector.carbon_bucket)
    if unknown:
        print(f"ERROR: buckets not in the prior table: {sorted(unknown)}")
        return 1

    path = ROOT / "data" / "universe_asof.csv"
    out.to_csv(path, index=False)
    print(f"{len(out)} names ({len(cur)} current + {len(rows)} historical) -> {path.name}")
    poor = out[out.bucket_fit.str.startswith(("POOR", "fair"))]
    print(f"\n{len(poor)} names whose placeholder bucket is a poor or fair fit:")
    for r in poor.itertuples():
        print(f"   {r.ticker.replace('.NS',''):<12} {r.carbon_bucket:<18} {r.bucket_fit}")
    print("\nThese must come from BRSR before any result is reported.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
