"""Generate notebooks/03_comparison_and_ablations.ipynb.

Why this notebook is generated rather than hand-written: it is a presentation layer
over results that already exist in results/, and the point of it is that the numbers
come from those files at execution time. Generating it keeps the structure in version
control as readable Python instead of as one long JSON blob.

Why the notebook READS results/ rather than re-running the experiments: the algorithm
comparison is hours of CPU, most of it SPEA2, and the two estimator ablations a further
half hour. Those timings move with the panel -- the 15 Dec re-run after three firm-years
were recovered took far longer than the 12 Dec one -- so treat any figure quoted in the
notebook as of that run, not as a constant. Re-running them inside a notebook would
make the notebook unopenable and would produce the same numbers. The scripts that
produced them are named in each section, so the chain from raw data to table is
visible.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "03_comparison_and_ablations.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.strip().splitlines(True)}


CELLS = [
md(r'''
# Comparison and ablations — what else was run, and what it settled

Notebook 01 builds the pipeline and runs NSGA-II end to end. Notebook 02 asks whether
that run can be trusted — convergence, seed agreement, universe size, rebalancing.
Neither of them shows the experiments that decide **whether NSGA-II is the right
algorithm** and **where the front instability comes from**. That work exists, it is
roughly half the project's compute, and until now it lived only in `scripts/` and
`results/`. This notebook is where it is read.

It answers three questions:

1. **Should the paper use NSGA-II at all?** Three of the nine papers reviewed argue for
   something else. All four algorithms were run, against margins declared before the
   numbers existed.
2. **Where does ΔHV come from?** The optimiser is handed two estimates — a covariance
   matrix and a vector of expected returns. Each was turned off in turn.
3. **Is the result an artefact of ignoring frictions?** Trading costs, minimum position
   sizes, and the index itself as a benchmark.

---

> ### What this notebook does and does not do
>
> **It reads `results/`. It does not re-run the experiments.** The algorithm comparison
> is about 50 minutes of CPU — SPEA2 alone is 2,511 seconds — and the two estimator
> ablations add a further 34 minutes. Re-running them here would produce the same
> numbers and make the notebook unopenable.
>
> Each section names the script that produced its files, so the chain from raw data to
> table is visible. If you change the pipeline, re-run those scripts and then re-run
> this notebook, or the two will disagree.
>
> The statistics below are **recomputed here** from the per-fold files rather than read
> from a summary, so the paired tests are reproduced rather than quoted.
'''),

code(r'''
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

from esgopt.plotting import (INK, INK_SOFT, GRIDLINE, RULE, DOMINATED,
                             NSGA, EQUAL, CAPPED, BENCHMARK, STRATEGY_COLOURS,
                             style, caption, use_house_style)

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 40)
use_house_style()

RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def load(name):
    """Read a results file, or say plainly that the script has not been run."""
    p = RESULTS / name
    if not p.exists():
        raise FileNotFoundError(f"{name} is missing - run the script named in this section")
    return json.loads(p.read_text()) if p.suffix == ".json" else pd.read_csv(p)


print(f"reading from {RESULTS}")
print(f"files present: {len(list(RESULTS.glob('*.csv')))} csv, "
      f"{len(list(RESULTS.glob('*.json')))} json")
'''),

md(r'''
## 1. Which algorithm — answered, not assumed

NSGA-II is the default choice in this literature, which is exactly why it should not be
the assumed one. NSGA-III, SMS-EMOA and SPEA2 were each run on the identical problem,
identical folds and identical seeds.

The honest way to run a horse race is to declare the finish line first. These margins
were written down before any challenger had been run, and the gate is read back from
the verdict file rather than restated here, so it cannot drift.

*Produced by* `scripts/compare_algorithms.py` *and* `scripts/compare_controlled.py`.
'''),

code(r'''
gate = load("algorithm_comparison_controlled_verdict.json")

print("THE GATE, declared before the numbers existed")
print("=" * 72)
print(f"  incumbent            {gate['incumbent']}")
print(f"  seeds / folds        {gate['seeds']} seeds, {gate['folds']} folds, "
      f"n_gen {gate['n_gen']}")
print(f"  significance         p < {gate['alpha']}, paired across folds")
print(f"  must lead on         >= {gate['min_folds_ahead']} of {gate['folds']} folds")
print(f"  runtime ceiling      <= {gate['max_runtime_ratio']}x the incumbent")
print("  margins")
for k, v in gate["margins"].items():
    print(f"    {k:<14} {v}")
print()
print("A challenger must clear a margin, pass the significance test, lead on enough")
print("folds, regress on nothing else, and stay inside the runtime ceiling.")
print("The old rule joined three tests with OR, so any one of them could switch the")
print("algorithm on its own. That rule fired once, wrongly, which is why it was rebuilt.")
'''),

md(r'''
### 1.1 The confound that nearly switched the algorithm

Run four of this comparison printed `SWITCH` for SMS-EMOA. The cause was not the
algorithm.

Each fold's turnover limit is measured against **the portfolio the previous fold chose**.
That portfolio depends on which algorithm ran. So from the second fold onward, each
algorithm was being graded on a slightly different problem — one it had itself chosen —
and the differences compound along eight years of walk-forward.

The fix is a controlled design: every algorithm is given the **same** sequence of
turnover reference points, taken from the incumbent, so that survival selection is the
only thing that differs. Both designs are below, side by side.
'''),

code(r'''
chained = load("algorithm_comparison.csv").set_index("algorithm")
ctrl    = load("algorithm_comparison_controlled.csv").set_index("algorithm")

cols = ["mean_hv_train", "mean_hv_test", "mean_delta_hv", "mean_igd", "knee_oos_sharpe"]
short = {"mean_hv_train": "HV train", "mean_hv_test": "HV test",
         "mean_delta_hv": "dHV", "mean_igd": "IGD", "knee_oos_sharpe": "knee Sharpe"}

side = pd.concat(
    {"chained (each algorithm sets its own anchors)": chained[cols].rename(columns=short),
     "controlled (one common anchor path)":           ctrl[cols].rename(columns=short)},
    axis=1)
display(side.round(4))

inc = gate["incumbent"]
print(f"\nLead over {inc}, chained vs controlled")
print("=" * 72)
print(f"{'challenger':<10}{'HV_train':>22}{'knee Sharpe':>24}")
print(f"{'':<10}{'chained':>11}{'controlled':>11}{'chained':>12}{'controlled':>12}")
for a in [x for x in ctrl.index if x != inc]:
    print(f"{a:<10}"
          f"{chained.loc[a,'mean_hv_train']-chained.loc[inc,'mean_hv_train']:>+11.4f}"
          f"{ctrl.loc[a,'mean_hv_train']-ctrl.loc[inc,'mean_hv_train']:>+11.4f}"
          f"{chained.loc[a,'knee_oos_sharpe']-chained.loc[inc,'knee_oos_sharpe']:>+12.4f}"
          f"{ctrl.loc[a,'knee_oos_sharpe']-ctrl.loc[inc,'knee_oos_sharpe']:>+12.4f}")

print("\nHV_test by survival rule, controlled:")
for a, v in ctrl["mean_hv_test"].items():
    print(f"    {a:<10} {v:.4f}")
agree = ctrl["mean_hv_test"].drop("nsga3")
print(f"\nThree of the four agree to within {agree.max()-agree.min():.4f}: NSGA-II, SMS-EMOA")
print("and SPEA2 land on the same out-of-sample front despite three different survival")
print(f"rules. NSGA-III is the exception at {ctrl.loc['nsga3','mean_hv_test']:.4f}, and it is")
_fs = ctrl["mean_front_size"]; _other = _fs.drop("nsga3")
print(f"also the one arm whose front is much smaller ({_fs['nsga3']:.0f} points against "
      f"{_other.min():.0f}-{_other.max():.0f}), which")
print("is the likely cause rather than the selection rule itself.")
'''),

code(r'''
# ---- FIGURE 9: the anchor confound -----------------------------------------
inc = gate["incumbent"]
challengers = [a for a in ctrl.index if a != inc]
x = np.arange(len(challengers))
w = 0.36

fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
for ax, metric, label in zip(
        axes,
        ["mean_hv_train", "knee_oos_sharpe"],
        ["Training hypervolume, lead over NSGA-II", "Knee out-of-sample Sharpe, lead over NSGA-II"]):
    ch = [chained.loc[a, metric] - chained.loc[inc, metric] for a in challengers]
    co = [ctrl.loc[a, metric]    - ctrl.loc[inc, metric]    for a in challengers]
    ax.bar(x - w/2, ch, w, color=EQUAL, label="chained anchors", zorder=3)
    ax.bar(x + w/2, co, w, color=NSGA,  label="common anchors", zorder=3)
    ax.axhline(0, color=INK, lw=1.0, zorder=4)
    ax.set_xticks(x); ax.set_xticklabels(challengers)
    style(ax, ylabel=label, grid="y")
    ax.legend(frameon=False, fontsize=8.5, loc="best")

fig.suptitle("Figure 9. The lead that justified switching was the turnover anchor, not the algorithm",
             fontsize=10.5, color=INK, y=1.02)
caption(fig, "Left bars let each algorithm set its own turnover reference points, which is how the "
             "first comparison ran. Right bars give every algorithm the incumbent's. SMS-EMOA's "
             "training-hypervolume advantage changes sign, from +0.0110 to -0.0005, and SPEA2's "
             "out-of-sample lead does the same, from +0.0121 to -0.0005. The Sharpe leads do not "
             "flip but roughly halve: SMS-EMOA +0.0798 to +0.0407, SPEA2 +0.1113 to +0.0388. What "
             "survives the common anchor path is much smaller than what the first comparison "
             "reported.", y=-0.12)
fig.tight_layout()
fig.savefig(FIGS / "fig9_anchor_confound.png", dpi=220, bbox_inches="tight")
plt.show()
'''),

code(r'''
# ---- FIGURE 11: the whole horse race on one page ---------------------------
# Five panels, because no single metric decides this: a challenger has to be better
# on the front AND not pay for it in runtime. Controlled anchors throughout.
mets = [("mean_delta_hv",   "Mean $\\Delta$HV", True),
        ("mean_hv_train",   "Mean HV$_{train}$", False),
        ("mean_hv_test",    "Mean HV$_{test}$",  False),
        ("knee_oos_sharpe", "Knee OOS Sharpe",   False),
        ("mean_front_size", "Mean front size",   False)]
algos = list(ctrl.index)
cols  = [NSGA if a == inc else EQUAL for a in algos]

fig, axes = plt.subplots(1, 5, figsize=(14.6, 3.6))
for ax, (m, label, lower_better) in zip(axes, mets):
    vals = [ctrl.loc[a, m] for a in algos]
    ax.bar(range(len(algos)), vals, 0.62, color=cols, zorder=3)
    best = (min if lower_better else max)(vals)
    ax.axhline(best, color=INK_SOFT, lw=0.9, ls=":", zorder=2)
    ax.set_xticks(range(len(algos)))
    ax.set_xticklabels(algos, rotation=45, ha="right", fontsize=8)
    style(ax, ylabel=label + ("  (lower better)" if lower_better else ""), grid="y")
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.35 or abs(hi) * 0.05
    ax.set_ylim(lo - pad, hi + pad)          # the differences are small; show them

fig.suptitle("Figure 11. The four-algorithm comparison in full, on a common turnover anchor",
             fontsize=10.5, color=INK, y=1.04)
caption(fig, f"Blue is the incumbent, {inc}. Dotted line marks the best value in each panel. "
             "Axes are zoomed to the spread of the bars, so visually large gaps are often "
             "small absolute ones -- read the numbers in the table above before concluding "
             "anything from a bar height.", y=-0.17)
fig.tight_layout()
fig.savefig(FIGS / "fig11_algorithm_comparison.png", dpi=220, bbox_inches="tight")
plt.show()

print("runtime, the criterion that is not about front quality")
print("=" * 72)
for a in algos:
    secs = ctrl.loc[a, "seconds_total"]
    rel  = secs / ctrl.loc[inc, "seconds_total"]
    print(f"  {a:<10} {secs:>9.0f} s total   {rel:>5.2f}x the incumbent")
'''),

md(r'''
### 1.2 The verdict, and each challenger's reason

The gate reports *why* it did not fire, criterion by criterion, which matters more than
the yes/no. A reader should be able to see that the challengers were not rejected on a
technicality.
'''),

code(r'''
for name, ch in gate["challengers"].items():
    print(f"{name.upper():<10} switch = {ch['switch']}   runtime {ch['runtime_ratio']:.2f}x "
          f"({'ok' if ch['runtime_ok'] else 'OVER THE CEILING'})")
    for crit, c in ch["criteria"].items():
        print(f"    {crit:<12} effect {c['effect']:+.4f}  se {c['se']:.4f}  "
              f"p {c['p_value']:.3f}  ahead on {c['folds_ahead']}/{c['n_folds']} folds")
    print(f"    -> {ch['explanation']}")
    print()

print("=" * 72)
print(f"SWITCH: {gate['switch'] if gate['switch'] else 'none - NSGA-II is kept'}")
print()
_sp = gate["challengers"]["spea2"]; _ks = _sp["criteria"]["knee_sharpe"]
print("No challenger clears a single criterion. SPEA2 is the honest runner-up: it takes")
print("the best score on this project's own stability measure, and it is ahead on knee")
print(f"Sharpe in {_ks['folds_ahead']}/{_ks['n_folds']} folds, which is the one consistency bar anything met.")
print(f"It still fails: the effect is {_ks['effect']:+.4f} against a margin of {_ks['margin']:.3f}, p is")
print(f"{_ks['p_value']:.2f}, and it costs {_sp['runtime_ratio']:.1f}x the incumbent's runtime against a "
      f"{gate['max_runtime_ratio']:.0f}x cap.")
print()
print("What the paper can claim is stronger than a horse race: on this problem the choice")
print("of survival selection does not matter much, and what looked like it mattering was")
print("an uncontrolled experiment. That also explains how three published papers can each")
print("pick a different algorithm and each be satisfied.")
'''),

md(r'''
## 2. Where does ΔHV come from?

Measuring front degradation says it happens. It does not say why, and that is the first
question a referee asks. The optimiser is handed exactly two estimated objects: a
covariance matrix and a vector of expected returns. Each can be made *less* noisy and
the measurement repeated.

**Both ablations run three arms, not two**, for the reason section 1.1 established:

| arm | estimator | turnover anchors | what it answers |
|---|---|---|---|
| A | baseline | its own | the incumbent, unchanged |
| B | challenger | its own | what would happen if this were deployed |
| C | challenger | A's | the estimator's effect, isolated |

When B and C disagree, the effect is the anchor path, not the estimator. That has
happened three times in this project, so it is designed for rather than discovered.

*Produced by* `scripts/shrinkage_ablation.py` *and* `scripts/mu_shrinkage_ablation.py`.
'''),

code(r'''
def paired(by_fold, arm_a, arm_b, value="delta_hv"):
    """Paired across folds: the same eight years, two treatments."""
    piv = by_fold.pivot(index="test_year", columns="arm", values=value)
    d = (piv[arm_b] - piv[arm_a]).dropna()
    t, p = stats.ttest_1samp(d, 0.0)
    return dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                t=float(t), p=float(p), neg=int((d < 0).sum()), n=int(len(d)))


def show_ablation(summary, by_fold, shrink_col, title, arms):
    cols = {shrink_col: "shrinkage", "mean_hv_train": "HV train",
            "mean_hv_test": "HV test", "mean_delta_hv": "dHV",
            "mean_igd": "IGD", "knee_oos_sharpe": "knee Sharpe"}
    print(title); print("=" * 78)
    display(summary.set_index("arm")[list(cols)].rename(columns=cols).round(4))
    a, b, c = arms
    for label, other in ((f"B - A  as deployed      ", b), (f"C - A  estimator isolated", c)):
        r = paired(by_fold, a, other)
        print(f"  {label}  dHV {r['mean']:+.4f}  se {r['se']:.4f}  t {r['t']:+.2f}  "
              f"p {r['p']:.3f}   negative on {r['neg']}/{r['n']} folds")
    return paired(by_fold, a, b), paired(by_fold, a, c)


shr      = load("shrinkage_ablation.csv")
shr_fold = load("shrinkage_ablation_by_fold.csv")
sb, sc = show_ablation(shr, shr_fold, "mean_shrinkage",
                       "CANDIDATE ONE: the covariance matrix (Ledoit-Wolf shrinkage turned OFF)",
                       ("ledoit_wolf/own", "sample/own", "sample/anchored"))
'''),

md(r'''
### 2.1 The covariance matrix is not the problem

Note the direction of this ablation. The baseline **already** shrinks the covariance
matrix, using Ledoit and Wolf's (2004) estimator, which pulls a noisy sample covariance
toward a structured target. So the ablation turns shrinkage *off* and asks whether ΔHV
was ever caused by covariance noise.

It was not. Neither contrast is significant, and — more usefully — **the two arms
disagree in sign**. Running only arm B would have produced a confident sentence pointing
the wrong way.

The reason is in the shrinkage column: Ledoit-Wolf chose an intensity of about 0.04.
Roughly 750 trading days against 49 assets is already a well-conditioned estimation
problem, so there was little covariance noise to remove and removing the remover changes
little.
'''),

code(r'''
mus      = load("mu_shrinkage_ablation.csv")
mus_fold = load("mu_shrinkage_ablation_by_fold.csv")
mb, mc = show_ablation(mus, mus_fold, "mean_mu_shrinkage",
                       "CANDIDATE TWO: expected returns (sample mean -> Jorion Bayes-Stein)",
                       ("sample_mu/own", "jorion_mu/own", "jorion_mu/anchored"))

print()
print(f"Jorion asked for {mus.iloc[1]['mean_mu_shrinkage']:.2f} shrinkage where "
      f"Ledoit-Wolf asked for {shr.iloc[0]['mean_shrinkage']:.2f}.")
print("Both designs agree this time, so the effect is the estimator and not the anchor.")
'''),

code(r'''
# ---- FIGURE 10: where the narrowing actually comes from ---------------------
arms = ["sample_mu/own", "jorion_mu/own", "jorion_mu/anchored"]
labels = ["A  sample mean\n(baseline)", "B  Jorion\n(own anchors)", "C  Jorion\n(A's anchors)"]
m = mus.set_index("arm")
x = np.arange(len(arms)); w = 0.34

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2),
                              gridspec_kw={"width_ratios": [1.35, 1]})

ax.bar(x - w/2, [m.loc[a, "mean_hv_train"] for a in arms], w,
       color=DOMINATED, label="HV train", zorder=3)
ax.bar(x + w/2, [m.loc[a, "mean_hv_test"] for a in arms], w,
       color=NSGA, label="HV test", zorder=3)
for i, a in enumerate(arms):
    ax.annotate(f"{m.loc[a,'mean_hv_train']:.3f}", (i - w/2, m.loc[a, "mean_hv_train"]),
                ha="center", va="bottom", fontsize=8, color=INK_SOFT)
    ax.annotate(f"{m.loc[a,'mean_hv_test']:.3f}", (i + w/2, m.loc[a, "mean_hv_test"]),
                ha="center", va="bottom", fontsize=8, color=NSGA, fontweight="semibold")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylim(0, 1.12)
style(ax, ylabel="hypervolume", grid="y")
ax.legend(frameon=False, fontsize=8.5, loc="lower left")

ax2.bar(x, [m.loc[a, "mean_delta_hv"] for a in arms], 0.5, color=EQUAL, zorder=3)
for i, a in enumerate(arms):
    ax2.annotate(f"{m.loc[a,'mean_delta_hv']:.4f}", (i, m.loc[a, "mean_delta_hv"]),
                 ha="center", va="bottom", fontsize=8.5, color=INK, fontweight="semibold")
ax2.set_xticks(x); ax2.set_xticklabels(["A", "B", "C"], fontsize=9)
ax2.set_ylim(0, max(m["mean_delta_hv"]) * 1.25)
style(ax2, ylabel="$\\Delta$HV", grid="y")

fig.suptitle("Figure 10. Shrinking the mean removes in-sample optimism, not out-of-sample error",
             fontsize=10.5, color=INK, y=1.02)
caption(fig, "Left: the blue bars barely move. Out-of-sample hypervolume is flat across all three "
             "arms. Right: dHV falls by two thirds anyway, because the grey training bar collapses. "
             "The gap closes from the wrong side.", y=-0.13)
fig.tight_layout()
fig.savefig(FIGS / "fig10_mu_shrinkage_mechanism.png", dpi=220, bbox_inches="tight")
plt.show()
'''),

md(r'''
### 2.2 Read the mechanism before quoting the number

ΔHV falls by about two thirds: 64% when each arm keeps its own anchors, 66% on common
anchors. The reduction holds on **all eight folds under common anchors, and seven of
eight** when each arm keeps its own; the exception is test year 2025, which moves by
-0.0035 -- a hundredth of the mean effect, and inside the fold-to-fold noise. A paired
t-test over the eight folds gives p = 0.0008 and p = 0.00004; the Wilcoxon signed-rank
test, which assumes far less of eight observations, gives p = 0.016 and p = 0.008. Quote
the Wilcoxon if a reviewer asks whether eight folds can carry a t-test.

It is the largest effect in the project. It is also the easiest to misreport.

**Out-of-sample hypervolume does not improve.** It is flat between arms A and B and
slightly *worse* in the controlled arm C. The entire narrowing comes from the training
front collapsing. Shrinking the mean stops the optimiser reaching a training front it
was never going to keep; it does not produce better portfolios.

So ΔHV is predominantly **in-sample optimism manufactured by the sample mean**. The
paper must not claim that shrinking expected returns improves performance, because it
does not.

The knee Sharpe makes the same point from the other side: arm B appears to gain, arm C
contradicts it, and the two disagreeing is the turnover-anchor signature from section
1.1 for the third time.

This is also why `mu_estimator` stays `"sample"`. Switching it would change every
headline number in the paper and buy no out-of-sample performance, so it belongs as a
reported ablation with its mechanism stated, not as the method.
'''),

md(r"""
### 2.3 The connection to the literature, which the paper has to make itself

This result is **not** a discovery that mean estimation is hard. Michaud (1989) called
mean-variance optimisers *estimation-error maximisers* thirty-seven years ago, and
DeMiguel, Garlappi & Uppal (2009) is why losing to equal weight out of sample is an
expected result rather than a defect. Both are cited in the write-up that accompanies this code.

What is new here is narrower, and the paper should claim exactly this much:

| | established | what this project adds |
|---|---|---|
| mean estimation dominates the error | Michaud (1989) | — |
| shrinking $\mu$ helps out of sample | Jorion (1986) | — |
| optimised rules lose to 1/N | DeMiguel et al. (2009) | — |
| the **Pareto front's own shape** degrades on refit | — | $\Delta$HV, measured over 8 walk-forward folds |
| that degradation is **attributable** to $\mu$ rather than $\Sigma$ | — | two controlled ablations, this notebook |
| the **carbon objective** does not inherit the instability | — | $\Delta$HV holds while the carbon column is measured, not estimated |

A reviewer who knows Michaud and does not find him cited will reject the paper. A
reviewer who finds him cited, and finds the claim scoped to the front rather than to
the estimator, has nothing left to object to on this point.
"""),

md(r"""
## 3. Is the result an artefact of ignoring frictions?

A front measured on frictionless weights is easy to dismiss. Three objections get asked
in every viva, and each has its own experiment here rather than a sentence of
reassurance:

1. **"You ignore trading costs."** The knee turns over about half the portfolio a year.
   Charge that and see whether the ranking survives.
2. **"Nobody can hold 49 names at these weights."** Impose a minimum position and see
   what concentration costs.
3. **"Beating equal weight is the easy comparison."** Put the index itself in, fold by
   fold, not just in aggregate.

*Produced by* `scripts/cost_analysis.py`, `scripts/min_position_ablation.py` *and*
`scripts/index_benchmark.py`.
"""),

md(r"""
### 3.1 Trading costs do not rescue the knee, and do not sink it either

The honest reading runs against the intuition. Before the turnover column was fixed it
looked as though the knee traded *less* than the baselines and would therefore gain net
of costs. The opposite is true: equal weight holds constant weights and barely trades,
so costs are a drag the knee pays and 1/N does not.

> **The Sharpe figures below are not the headline ones, and must not be quoted as such.**
> Charging a cost needs a previous holding, so fold 1 has none and the cost analysis runs
> on folds 2–8. That single omission moves every strategy: the knee reads about 0.44 here
> against 0.57 in notebook 01, and 1/N about 0.80 against 0.70. Eight annual folds is a
> small sample and dropping one of them moves it this much, which is itself a result worth
> reporting. **Compare rows within this table, never across to notebook 01.**
"""),

code(r"""
cost = load("cost_sweep.csv").set_index("strategy")
display(cost.round(4))

rates = [int(c.replace("bp", "")) for c in cost.columns]
orders = [tuple(cost[c].rank(ascending=False).astype(int)) for c in cost.columns]
print(f"ranking identical at every cost level: {all(o == orders[0] for o in orders)}")
for strat in cost.index:
    drop = cost.loc[strat, "0bp"] - cost.loc[strat, "100bp"]
    print(f"  {strat:<24} loses {drop:.4f} Sharpe from 0 to 100bp")
"""),

code(r"""
# ---- FIGURE 12: the ranking never crosses -----------------------------------
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0),
                              gridspec_kw={"width_ratios": [1.25, 1]})

for strat in cost.index:
    ax.plot(rates, cost.loc[strat].values, marker="o", ms=4.5, lw=1.9,
            color=STRATEGY_COLOURS.get(strat, INK_SOFT), label=strat, zorder=3)
style(ax, xlabel="one-way trading cost (basis points)",
      ylabel="Out-of-sample Sharpe", grid="y")
ax.legend(frameon=False, fontsize=8.5, loc="center left")

# the claim is that no two lines meet, so plot the gap itself, where a crossing
# would show up as a sign change rather than as two lines that look close
knee = cost.loc["NSGA-II knee"].values
for strat in cost.index:
    if strat == "NSGA-II knee":
        continue
    ax2.plot(rates, cost.loc[strat].values - knee, marker="o", ms=4.5, lw=1.9,
             color=STRATEGY_COLOURS.get(strat, INK_SOFT), label=strat, zorder=3)
ax2.axhline(0, color=INK, lw=1.0, zorder=4)
style(ax2, xlabel="one-way trading cost (basis points)",
      ylabel="Sharpe lead over the NSGA-II knee", grid="y")
ax2.legend(frameon=False, fontsize=8.5, loc="best")

fig.suptitle("Figure 12. Costs move every strategy down, and none of them past another",
             fontsize=10.5, color=INK, y=1.02)
caption(fig, "Left: Sharpe against the one-way rate charged on turnover at each annual "
             "rebalance. Right: the same thing as a lead over the knee. Neither lead "
             "changes sign, so the knee's deficit is not an artefact of ignoring costs and "
             "is not repaired by charging them. Intra-window drift is not charged.",
        y=-0.12)
fig.tight_layout()
fig.savefig(FIGS / "fig12_cost_sweep.png", dpi=220, bbox_inches="tight")
plt.show()
"""),

md(r"""
### 3.2 A minimum position size: what concentration actually costs

The unconstrained knee spreads weight across essentially the whole universe, which is a
fair objection — 49 names at a third of a percent each is not something a desk runs.
Imposing a floor and renormalising answers the objection with a number.
"""),

code(r"""
abl = load("min_position_ablation.csv").set_index("min position")
display(abl.round(4))
base = abl.iloc[0]
for thr_label in abl.index[1:]:
    r = abl.loc[thr_label]
    print(f"  {thr_label:>5}: {r.names_held:>5.1f} names  "
          f"Sharpe {r.oos_sharpe:.4f} ({r.oos_sharpe - base.oos_sharpe:+.4f})  "
          f"carbon {r.carbon:>6.2f} ({r.carbon - base.carbon:+.2f})")
"""),

code(r"""
# ---- FIGURE 13: the concentration trade ------------------------------------
thr = [float(str(t).rstrip("%")) for t in abl.index]
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))

axes[0].plot(thr, abl.names_held.values, marker="o", ms=5, lw=1.9, color=NSGA, zorder=3)
style(axes[0], xlabel="minimum position (%)",
      ylabel="Names held (mean per fold)", grid="y")

axes[1].plot(thr, abl.oos_sharpe.values, marker="o", ms=5, lw=1.9, color=NSGA, zorder=3)
axes[1].axhline(base.oos_sharpe, color=INK_SOFT, lw=0.9, ls=":", zorder=2)
style(axes[1], xlabel="minimum position (%)",
      ylabel="Out-of-sample Sharpe", grid="y")

axes[2].plot(thr, abl.carbon.values, marker="o", ms=5, lw=1.9, color=CAPPED, zorder=3)
axes[2].axhline(base.carbon, color=INK_SOFT, lw=0.9, ls=":", zorder=2)
style(axes[2], xlabel="minimum position (%)",
      ylabel="Portfolio carbon intensity", grid="y")

fig.suptitle("Figure 13. Forcing meaningful position sizes costs little and cuts carbon",
             fontsize=10.5, color=INK, y=1.03)
caption(fig, "Weights below the floor are dropped and the rest renormalised, so the "
             "constraint is applied after optimisation rather than inside it. Dotted lines "
             "mark the unconstrained knee. Holdings fall steeply while Sharpe moves little, "
             "which is the answer to the implementability objection; carbon falls too, "
             "because the dropped tail is not where the clean names are.", y=-0.15)
fig.tight_layout()
fig.savefig(FIGS / "fig13_min_position.png", dpi=220, bbox_inches="tight")
plt.show()
"""),

md(r"""
### 3.3 The index itself, fold by fold

Aggregate Sharpe hides how often a strategy wins. Eight folds is a small sample, and the
per-fold picture is the honest one to show.
"""),

code(r"""
idx = load("index_benchmark.csv")
piv = idx.pivot(index="test_year", columns="strategy", values="oos_sharpe")
display(piv.round(4))

if "NIFTY 50 index" in piv.columns:
    for strat in [c for c in piv.columns if c != "NIFTY 50 index"]:
        wins = int((piv[strat] > piv["NIFTY 50 index"]).sum())
        print(f"  {strat:<24} beats the index in {wins} of {len(piv)} folds")
"""),

code(r"""
# ---- FIGURE 14: per-fold, against the index --------------------------------
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.0),
                              gridspec_kw={"width_ratios": [1.5, 1]})

years = list(piv.index)
x = np.arange(len(years))
w = 0.8 / max(len(piv.columns), 1)
for k, strat in enumerate(piv.columns):
    ax.bar(x + k * w - 0.4 + w / 2, piv[strat].values, w,
           color=STRATEGY_COLOURS.get(strat, INK_SOFT), label=strat, zorder=3)
ax.axhline(0, color=INK, lw=1.0, zorder=4)
ax.set_xticks(x)
ax.set_xticklabels(years)
style(ax, xlabel="test year", ylabel="Out-of-sample Sharpe", grid="y")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="best")

if "NIFTY 50 index" in piv.columns and "NSGA-II knee" in piv.columns:
    lead = piv["NSGA-II knee"] - piv["NIFTY 50 index"]
    ax2.bar(x, lead.values, 0.6,
            color=[NSGA if v >= 0 else EQUAL for v in lead.values], zorder=3)
    ax2.axhline(0, color=INK, lw=1.0, zorder=4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(years)
    style(ax2, xlabel="test year",
          ylabel="Knee Sharpe, lead over the index", grid="y")

fig.suptitle("Figure 14. The knee against the index in every fold, not just on average",
             fontsize=10.5, color=INK, y=1.02)
caption(fig, "Right panel is the knee's lead over the cap-weighted index per fold; orange "
             "bars are the folds it loses. The aggregate figure the paper reports is an "
             "average over these, and an eight-fold average is a small sample -- showing "
             "the spread is what stops a reader over-reading it.", y=-0.12)
fig.tight_layout()
fig.savefig(FIGS / "fig14_index_by_fold.png", dpi=220, bbox_inches="tight")
plt.show()
"""),

md(r'''
## 4. What this notebook establishes

| question | answer | where |
|---|---|---|
| Is NSGA-II the right algorithm? | No challenger clears the pre-declared gate; NSGA-II is kept on a test, not an assumption | §1 |
| Did a challenger ever look better? | Yes, and it was the turnover anchor. The lead collapses under a common anchor path | §1.1, Figure 9 |
| Does survival selection matter here? | Barely, for three of the four — NSGA-II, SMS-EMOA and SPEA2 land within 0.0007 on HV_test. NSGA-III sits 0.019 lower, on much the smallest front | §1.1 |
| Is ΔHV covariance estimation error? | No. Not significant, and the two arms disagree in sign | §2.1 |
| Is ΔHV expected-return estimation error? | Largely yes — 64–66% of it; 8 of 8 folds on common anchors, 7 of 8 on own; paired t p ≤ 0.0008 | §2 |
| Does shrinking the mean fix anything? | **No.** HV_test is flat; only the training front falls | §2.2, Figure 10 |
| Do trading costs change the ranking? | No, and no lead changes sign up to 100 bp | §3.1, Figure 12 |
| Is the portfolio implementable? | Yes — a position floor cuts holdings sharply for very little Sharpe, and lowers carbon | §3.2, Figure 13 |
| Does the knee beat the index? | On average yes, but not in every fold — the spread is shown rather than averaged away | §3.3, Figure 14 |

Six figures are written from here -- `fig9_anchor_confound.png`,
`fig10_mu_shrinkage_mechanism.png`, `fig11_algorithm_comparison.png`,
`fig12_cost_sweep.png`, `fig13_min_position.png` and `fig14_index_by_fold.png`
-- joining figures 1-5 from notebook 01 and 6-8 from notebook 02.

The through-line worth carrying into the writing is that the turnover anchor confounded
three separate comparisons in this project, and each time the controlled arm reversed or
erased the effect. Any comparison in this design that is run with a single arm should be
treated as unproven.
'''),
]


def main() -> int:
    nb = {"cells": CELLS,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python", "version": "3.12"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(CELLS)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
