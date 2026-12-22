"""Where things live. Resolved from this file, so it works from any working directory."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
NOTEBOOKS = ROOT / "notebooks"


def ensure_dirs() -> None:
    for p in (RESULTS, FIGURES):
        p.mkdir(parents=True, exist_ok=True)
