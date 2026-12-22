# ESG-Constrained Portfolio Optimization

Tri-objective NSGA-II portfolio optimization on Indian equities, with walk-forward
evaluation of Pareto front stability.

Three objectives are optimized at once: **maximise expected return, minimise
variance, minimise portfolio carbon intensity.** Carbon intensity is measured from
firm-level BRSR disclosures (Scope 1 + Scope 2 per rupee crore of revenue) rather
than taken from a vendor ESG rating.

## Layout

| Path | What it holds |
|---|---|
| `src/esgopt/` | The library: data loading, estimators, the optimizer, walk-forward, metrics |
| `scripts/` | One job per file: fetch data, build the panel, run an ablation, compare algorithms |
| `notebooks/` | Three analysis notebooks, run in order |
| `data/` | The as-of universe, price cache and carbon panel |
| `results/` | Outputs of the scripts and notebooks, as CSV and JSON |

Key modules:

- `optimizer.py` — the NSGA-II problem, constraints and run loop
- `walkforward.py` — the rolling train/test split
- `metrics.py` — hypervolume, IGD and the train-to-test degradation measure
- `estimators.py` — sample and Bayes–Stein means, sample and Ledoit–Wolf covariance
- `frontier.py` — knee selection on the Pareto front
- `carbon_panel.py` — assembles the firm-year emissions panel, gated on filing date

## Setup

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running

The notebooks are the entry point and run in order:

1. `01_prototype_end_to_end.ipynb` — one fold, start to finish
2. `02_convergence_and_ablation.ipynb` — search budget, seeds, estimator ablations
3. `03_comparison_and_ablations.ipynb` — strategy comparison and algorithm comparison

Individual scripts can be run on their own, for example:

```
python3 scripts/mu_shrinkage_ablation.py
python3 scripts/compare_algorithms.py
```

`results/` already contains the outputs, so the notebooks can be read without
re-running anything.

## Method notes

- The universe is reconstructed **as of each decision date** from NSE index reviews,
  so a name that left the index leaves the universe from that date. Using today's
  constituents for every fold would be survivorship bias.
- A carbon filing enters a fold only if it was **public at that fold's decision
  date**. This is what separates a usable backtest from look-ahead, since a report
  is filed months after the year it describes.
- Weights are long-only and sum to one, with a maximum position of 0.10 and turnover
  capped at 0.50 per rebalance.
- The hypervolume reference point is fixed at (1.1, 1.1, 1.1) on the normalised
  objectives, **before any run**. It sits outside the unit box, so hypervolume can
  exceed 1; that is a property of the reference choice, not an error.

## License

**All rights reserved.** This repository accompanies an unpublished research
paper and is published so the method and results can be read, checked and
cited. It is **not** open-source software: no permission is granted to use,
copy, modify or redistribute any part of it. See [`LICENSE`](LICENSE), and
contact the copyright holder if you need permission.

The cached data is not ours to license either. Prices and the NIFTY 50 index
under `data/raw/` were fetched from Yahoo Finance via `yfinance`, and the carbon
panel is derived from SEBI BRSR filings published by NSE. Both stay subject to
their original providers' terms.
