"""The 30-asset arm at full production settings, with its own baselines.

The Phase 3 ablation compared only the NSGA-II knee across universes. Deciding
which universe the paper should report needs the baselines on the SAME 30 names:
a knee that beats 1/N on 49 names but loses to 1/N on 30 has not beaten anything.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt import Config, load_all, objective_box, run_walkforward

cfg = Config()                                   # 5 seeds, 1500 generations
prices, universe, carbon, source, is_real, _ = load_all()
box = objective_box(carbon, cfg)                 # the 49-asset box, for comparability

top30 = [t for t in universe["ticker"].head(30) if t in prices.columns]
print(f"{len(top30)} assets, {cfg.n_gen} generations, seeds {list(cfg.seeds)}")

res = run_walkforward(prices[top30], carbon[top30], cfg, box=box, verbose=True)

strat = pd.concat([r["strategies"] for r in res], ignore_index=True)
stab = pd.concat([r["stability"].assign(test_year=r["fold"]["test_year"]) for r in res],
                 ignore_index=True)
strat.to_csv(ROOT / "results" / "universe30_strategy_metrics.csv", index=False)
stab.to_csv(ROOT / "results" / "universe30_stability.csv", index=False)

summary = (strat.groupby("strategy")
           .agg(oos_sharpe=("oos_sharpe", "mean"), oos_return=("oos_ann_return", "mean"),
                oos_vol=("oos_ann_vol", "mean"), max_drawdown=("oos_max_drawdown", "mean"),
                carbon=("carbon", "mean"), turnover=("turnover", "mean"),
                n_holdings=("n_holdings", "mean"))
           .sort_values("oos_sharpe", ascending=False))
summary.to_csv(ROOT / "results" / "universe30_strategy_summary.csv")
print("\n", summary.round(4).to_string())
print(f"\nmean delta_HV: {stab.delta_hv.mean():+.4f}")
print(f"carbon source: {source}")
