# Superseded results — do not quote these

Files moved here on 15 December 2026. They are kept so the record is complete, not
because they are usable.

## `universe30_*.csv` — written 10 December 2026

These predate four changes that each moved the numbers:

1. the switch from today's constituent list to the as-of index membership (13–14 Dec)
2. the recovery of the carbon panel from placeholders to measured BRSR Scope 1+2
3. the revenue-denominator fix (VERDICT §8)
4. the turnover fix, which had been measuring every strategy's turnover against the
   knee's previous weights rather than its own

The turnover column in `universe30_strategy_summary.csv` is wrong for the two
baselines for reason 4. It reads 1.113 for 1/N; equal weight barely trades.

**The current 30-asset ablation is `results/phase3_universe_ablation.csv`**, regenerated
15 Dec 2026, and that is what the paper should cite. For the record, what changed:

| | these files (10 Dec) | current |
|---|---|---|
| knee OOS Sharpe, small universe | 0.810 | **0.758** |
| 1/N OOS Sharpe, small universe | 0.792 | see `phase3_universe_ablation_by_fold.csv` |
| knee carbon, small universe | 32.33 | **30.68** |
| mean ΔHV, small universe | — | **0.1387** |

Note also that the arm labelled "30 assets" has a realised universe of **28** once the
coverage filter is applied.

To regenerate rather than cite these, run `python scripts/run_universe30.py`.
