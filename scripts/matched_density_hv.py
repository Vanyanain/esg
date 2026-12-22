"""Is SMS-EMOA's hypervolume advantage a better front, or just a denser one?

SMS-EMOA's survival operator IS hypervolume contribution, so ranking it by
hypervolume ranks it by its own objective. It also returns ~553 front points to
NSGA-II's ~416, and hypervolume rises with sampling density on a FIXED front: more
points means less of the dominated region is missed by the inner approximation.
So the raw gap confounds "found a better front" with "reported more of it".

This recomputes HV for both algorithms on fronts randomly subsampled to a common
size, per fold and per seed. Random, not hypervolume-greedy: greedy selection
would re-introduce the very advantage being tested. Everything else -- folds,
seeds, box, budget, operators, turnover chaining -- is the comparison's own run.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esgopt import Config, load_all, make_folds, objective_box, run_walkforward
from esgopt.metrics import hypervolume

N_DRAWS = 20          # subsamples per (fold, seed); the mean is the matched HV
RNG = np.random.default_rng(0)


def matched_hv(F: np.ndarray, m: int, box) -> float:
    """Mean HV over N_DRAWS random m-point subsamples of F."""
    n = len(F)
    if m >= n:
        return float(hypervolume(F, box))
    return float(np.mean([hypervolume(F[RNG.choice(n, m, replace=False)], box)
                          for _ in range(N_DRAWS)]))


def main() -> int:
    base = Config(seeds=(0, 1, 2), last_test_year=2026)
    prices, universe, carbon, source, is_real, _ = load_all()
    box = objective_box(carbon, base)
    print(f"{prices.shape[1]} assets | {len(make_folds(base))} folds | "
          f"{len(base.seeds)} seeds | {base.n_gen} generations\n")

    # Cached: the two walk-forwards cost ~13 min and the analysis below is the part
    # likely to need another pass. Keyed label/year/seed so a reload is unambiguous.
    cache = ROOT / f"results/.fronts_{base.n_gen}.npz"
    fronts = {}
    if cache.exists():
        z = np.load(cache)
        for k in z.files:
            label, year, seed = k.split("|")
            fronts[(label, int(year), int(seed))] = z[k]
        print(f"loaded {len(fronts)} cached fronts from {cache}\n", flush=True)
    else:
        for label in ("nsga2", "smsemoa"):
            print(f"running {label.upper()} ...", flush=True)
            res = run_walkforward(prices, carbon, base.with_(algorithm=label),
                                  box=box, verbose=False)
            for r in res:
                for pr in r["results"]:
                    fronts[(label, r["fold"]["test_year"], pr.seed)] = pr.F
            print("  done", flush=True)
        np.savez_compressed(cache, **{f"{a}|{b}|{c}": v for (a, b, c), v in fronts.items()})
        print(f"cached {len(fronts)} fronts to {cache}\n", flush=True)

    rows = []
    for year, seed in sorted(k[1:] for k in fronts if k[0] == "nsga2"):
        Fa, Fb = fronts[("nsga2", year, seed)], fronts[("smsemoa", year, seed)]
        m = min(len(Fa), len(Fb))
        rows.append({
            "test_year": year, "seed": seed, "matched_size": m,
            "n_nsga2": len(Fa), "n_smsemoa": len(Fb),
            "hv_nsga2_full": float(hypervolume(Fa, box)),
            "hv_smsemoa_full": float(hypervolume(Fb, box)),
            "hv_nsga2_matched": matched_hv(Fa, m, box),
            "hv_smsemoa_matched": matched_hv(Fb, m, box),
        })
    d = pd.DataFrame(rows)
    d["gap_full"] = d.hv_smsemoa_full - d.hv_nsga2_full
    d["gap_matched"] = d.hv_smsemoa_matched - d.hv_nsga2_matched
    out = ROOT / "results/algorithm_matched_density.csv"
    d.to_csv(out, index=False)

    print(d.round(4).to_string(index=False))
    print(f"\nfront size: nsga2 {d.n_nsga2.mean():.1f}  smsemoa {d.n_smsemoa.mean():.1f}"
          f"  matched to {d.matched_size.mean():.1f}")
    print(f"HV_train gap at full size    {d.gap_full.mean():+.4f}")
    print(f"HV_train gap at matched size {d.gap_matched.mean():+.4f}")
    share = 1 - d.gap_matched.mean() / d.gap_full.mean() if d.gap_full.mean() else float("nan")
    print(f"share of the gap explained by front density: {share:.0%}")
    print(f"smsemoa ahead at matched size on {int((d.gap_matched > 0).sum())} of {len(d)} runs")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
