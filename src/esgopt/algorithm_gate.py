"""The rule for replacing NSGA-II with a challenger, in one place.

Declared before it is applied, as everything in this project is, and tightened on
14 Dec 2026 after the previous version fired on a difference it could not resolve.

WHY THE PREVIOUS VERSION FAILED
-------------------------------
The first rule was three point-estimate margins -- delta_HV > 0.02, HV_train > 0.01,
knee Sharpe > 0.05 -- joined by OR, evaluated on a mean over eight folds. On the
2000-generation run it printed "SWITCH to smsemoa" on two of them. Four separate
things were wrong with it, and only the last is about the numbers:

1. No significance requirement. The knee-Sharpe margin fired at +0.0916 with p = 0.087
   on a paired test across the folds -- a point estimate the data cannot resolve.
2. No consistency requirement. That same +0.0916 was carried by two folds, 2024 and
   2025, which VERDICT.md 8a had already put on record as too short to rank in.
3. OR, not AND. A challenger could win one criterion past its margin and lose the
   others badly and still switch. NSGA-III would switch on knee Sharpe alone if it ever
   cleared it, while sitting -0.0146 behind on HV_train.
4. Margins below the measurement's own noise. The HV_train margin was 0.01 against a
   paired standard error of 0.0060, so 1.7 standard errors; the knee-Sharpe margin was
   0.05 against a standard error of 0.0427, so 1.2. A margin inside the noise is not a
   margin.

WHERE THE NUMBERS BELOW COME FROM
---------------------------------
Each margin is set to twice the largest paired per-fold standard error observed across
the three challengers on the controlled run, rounded up to a clean figure:

    criterion      worst paired se    2 x se    margin
    hv_train             0.0060       0.0120     0.015
    delta_hv             0.0100       0.0199     0.025
    knee_sharpe          0.0427       0.0855     0.100

HV_train has a second, independent floor that agrees with the first: perturbing NSGA-II
by changing only the SEED COUNT -- which moves the pooled knee and nothing else, and
cannot make one algorithm better than another -- shifted mean HV_train by 0.0063, within
rounding of the 0.0060 paired standard error. Two unrelated estimates of the same noise
floor landing together is the reason to trust it.

The knee-Sharpe margin of 0.10 is large next to Sharpe levels around 0.50, and that is
correct rather than a defect: on eight folds that criterion genuinely cannot resolve
less. A challenger that beats the incumbent by a fifth of its Sharpe does not need a
delicate test to detect.

THE MARGINS ARE FIXED, NOT RE-DERIVED PER RUN
---------------------------------------------
Twice the paired standard error is how these numbers were CALIBRATED on 14 Dec 2026,
from the declared reference experiment (the controlled run, 8 folds, 3 seeds, 2000
generations). It is not a formula to be re-evaluated on every future run. Re-deriving
the margins from each experiment's own noise would make the rule unfalsifiable: a
challenger could clear it by running more seeds until the standard error fell below its
effect, which is precisely the kind of post-hoc fitting the rest of this project refuses.

The two requirements do different jobs and must not be collapsed:

    p < ALPHA   asks whether the difference is RESOLVABLE  -- a property of the run,
                so it is recomputed every time.
    MARGIN      asks whether the difference is MATERIAL    -- a property of the problem,
                so it is fixed once and declared.

A ΔHV difference of 0.0084 is not worth changing algorithm for whether or not more seeds
could make it significant; 26% of the gate's threshold is 26% of the threshold. This is
the live case: on the reference run SPEA2 is the most stable arm (ΔHV 0.1764 against
NSGA-II's 0.1848), ahead on 6 of 8 folds, but at +0.0084 it reaches a third of the
margin. More seeds would buy it significance and still not the margin. It does not
switch, and that is the rule working rather than failing.

WHAT TIGHTENING CANNOT DO
-------------------------
It cannot change the standing verdict, and that is what makes it legitimate to do after
seeing a result. Every challenger already fails the LOOSER margins on the controlled
run; raising the bar fails them again. A rule change that cannot flip the outcome it was
prompted by is not a rule fitted to an outcome. `verdict_unchanged_by_tightening` in
this module asserts exactly that, so the claim is checked rather than asserted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

# --- the gate, declared ---------------------------------------------------------
# Effect sizes a challenger must exceed. FIXED on 14 Dec 2026, calibrated at twice the
# paired standard error of the declared reference run; never re-derived per experiment
# (see "THE MARGINS ARE FIXED" above). These are materiality thresholds; ALPHA handles
# resolvability.
MARGIN: dict[str, float] = {"delta_hv": 0.025, "hv_train": 0.015, "knee_sharpe": 0.100}
MARGIN_CALIBRATED_ON = "controlled run, 8 folds, 3 seeds, 2000 generations, 14 Dec 2026"

# The criterion must also be resolvable, not merely large.
ALPHA = 0.05              # paired t across folds, two-sided
MIN_FOLDS_AHEAD = 6       # of 8: no single fold may carry the verdict

# A challenger may not pay for its win by regressing elsewhere. Same margins, mirrored.
NO_REGRESSION = True

# SPEA2 was rejected on cost three times by judgement. Make it a rule.
MAX_RUNTIME_RATIO = 2.0

# Higher is better for these; lower is better for the rest.
HIGHER_IS_BETTER = {"hv_train", "hv_test", "knee_sharpe"}


@dataclass
class Criterion:
    """One criterion's paired comparison of a challenger against the incumbent."""
    name: str
    effect: float             # signed, positive = challenger better
    se: float
    p_value: float
    folds_ahead: int
    n_folds: int
    margin: float

    @property
    def beats(self) -> bool:
        """Clears the margin, is resolvable, and is not carried by one fold."""
        return (self.effect > self.margin
                and self.p_value < ALPHA
                and self.folds_ahead >= MIN_FOLDS_AHEAD)

    @property
    def regresses(self) -> bool:
        """Worse than the incumbent by more than the same margin, and resolvably so."""
        return self.effect < -self.margin and self.p_value < ALPHA

    def reason(self) -> str:
        if self.beats:
            return "clears"
        bits = []
        if self.effect <= self.margin:
            bits.append(f"effect {self.effect:+.4f} <= margin {self.margin:.3f}")
        if self.p_value >= ALPHA:
            bits.append(f"p {self.p_value:.3f} >= {ALPHA}")
        if self.folds_ahead < MIN_FOLDS_AHEAD:
            bits.append(f"ahead on {self.folds_ahead}/{self.n_folds} < {MIN_FOLDS_AHEAD}")
        return "; ".join(bits)

    def as_dict(self) -> dict:
        return {"effect": self.effect, "se": self.se, "p_value": self.p_value,
                "folds_ahead": self.folds_ahead, "n_folds": self.n_folds,
                "margin": self.margin, "beats": self.beats, "regresses": self.regresses,
                "reason": self.reason()}


@dataclass
class Verdict:
    """Whether one challenger replaces the incumbent, and why not."""
    challenger: str
    criteria: dict[str, Criterion]
    runtime_ratio: float
    controlled: bool
    notes: list[str] = field(default_factory=list)

    @property
    def runtime_ok(self) -> bool:
        return self.runtime_ratio <= MAX_RUNTIME_RATIO

    @property
    def regressions(self) -> list[str]:
        return [k for k, c in self.criteria.items() if c.regresses]

    @property
    def cleared(self) -> list[str]:
        return [k for k, c in self.criteria.items() if c.beats]

    @property
    def switch(self) -> bool:
        """Replace the incumbent only on a controlled run, with a cleared criterion,
        no resolvable regression anywhere, and affordable runtime."""
        return bool(self.controlled and self.cleared and self.runtime_ok
                    and not (NO_REGRESSION and self.regressions))

    def explain(self) -> str:
        if self.switch:
            return f"SWITCH: clears {', '.join(self.cleared)}"
        if not self.controlled:
            return "no: chained design does not decide (see 9d); reported only"
        if not self.cleared:
            # Closest to clearing means closest RELATIVE to its own margin: the three
            # effects are on unrelated scales, so ranking them raw would call a
            # -0.0053 delta_HV "best" over a +0.0002 HV_train purely by magnitude.
            best = max(self.criteria.values(), key=lambda c: c.effect / c.margin)
            return f"no: nothing clears (closest is {best.name}, {best.reason()})"
        if not self.runtime_ok:
            return f"no: runtime {self.runtime_ratio:.2f}x > {MAX_RUNTIME_RATIO}x"
        return f"no: clears {', '.join(self.cleared)} but regresses on {', '.join(self.regressions)}"

    def as_dict(self) -> dict:
        return {"challenger": self.challenger, "switch": self.switch,
                "explanation": self.explain(), "controlled": self.controlled,
                "runtime_ratio": self.runtime_ratio, "runtime_ok": self.runtime_ok,
                "cleared": self.cleared, "regressions": self.regressions,
                "criteria": {k: c.as_dict() for k, c in self.criteria.items()},
                "notes": self.notes}


def paired(challenger: pd.Series, incumbent: pd.Series, name: str) -> Criterion:
    """Compare two per-fold series, indexed alike, as a paired sample.

    Paired and not two-sample: both arms see the same eight folds, and fold-to-fold
    variation dwarfs the between-algorithm difference -- the 2022 fold is negative for
    every algorithm. Pairing removes exactly that shared component.
    """
    a, b = challenger.align(incumbent, join="inner")
    d = (a - b) if name in HIGHER_IS_BETTER else (b - a)
    d = d.dropna()
    n = len(d)
    if n < 2:
        raise ValueError(f"{name}: need at least two paired folds, got {n}")
    se = float(d.std(ddof=1) / np.sqrt(n))
    t = float(d.mean() / se) if se > 0 else np.inf * np.sign(d.mean())
    p = float(2 * stats.t.sf(abs(t), n - 1)) if se > 0 else 0.0
    return Criterion(name=name, effect=float(d.mean()), se=se, p_value=p,
                     folds_ahead=int((d > 0).sum()), n_folds=n,
                     margin=MARGIN[name])


def evaluate(stability: pd.DataFrame, strategies: pd.DataFrame, *,
             incumbent: str = "nsga2", runtime: dict[str, float] | None = None,
             controlled: bool = False, knee_label: str = "NSGA-II knee",
             ) -> dict[str, Verdict]:
    """Score every challenger in `stability` against the incumbent.

    `stability` needs columns algorithm, test_year, hv_train, delta_hv (seeds are
    averaged within a fold). `strategies` needs algorithm, test_year, strategy,
    oos_sharpe. `runtime` maps algorithm to seconds; omitted, the cost gate passes.
    `controlled` must be True for a verdict to switch -- see this module's docstring
    and VERDICT.md 9d.
    """
    hv = stability.groupby(["algorithm", "test_year"]).hv_train.mean().unstack(0)
    dh = stability.groupby(["algorithm", "test_year"]).delta_hv.mean().unstack(0)
    kn = (strategies[strategies.strategy == knee_label]
          .pivot_table(index="test_year", columns="algorithm", values="oos_sharpe"))
    series = {"hv_train": hv, "delta_hv": dh, "knee_sharpe": kn}

    out = {}
    for ch in [c for c in hv.columns if c != incumbent]:
        crit = {name: paired(frame[ch], frame[incumbent], name)
                for name, frame in series.items()}
        ratio = (runtime[ch] / runtime[incumbent]
                 if runtime and runtime.get(incumbent) else 1.0)
        out[ch] = Verdict(challenger=ch, criteria=crit, runtime_ratio=float(ratio),
                          controlled=controlled)
    return out


def verdict_unchanged_by_tightening(loose: dict[str, float], effects: dict[str, float]) -> bool:
    """True when no challenger that failed the loose margins could pass the tight ones.

    Guards the one way a post-hoc rule change could be illegitimate: tightening is only
    safe to do after seeing a result if it cannot alter that result. `loose` and
    `effects` are criterion -> margin and criterion -> best observed effect.
    """
    return all(effects.get(k, -np.inf) <= min(v, MARGIN.get(k, np.inf))
               for k, v in loose.items())


def render(verdicts: dict[str, Verdict]) -> str:
    """The gate's decision as a readable block, for a log and for the record."""
    lines = [f"switching gate: effect > margin, p < {ALPHA}, ahead on "
             f">= {MIN_FOLDS_AHEAD} folds, no regression, runtime <= {MAX_RUNTIME_RATIO}x",
             f"margins: " + ", ".join(f"{k} {v:.3f}" for k, v in MARGIN.items()), ""]
    for ch, v in verdicts.items():
        lines.append(f"  {ch}")
        for name, c in v.criteria.items():
            flag = "clears" if c.beats else ("REGRESSES" if c.regresses else "-")
            lines.append(f"    {name:12s} {c.effect:+8.4f} +/- {c.se:.4f}  "
                         f"p={c.p_value:5.3f}  {c.folds_ahead}/{c.n_folds} folds  {flag}")
        lines.append(f"    runtime {v.runtime_ratio:.2f}x -> {v.explain()}")
        lines.append("")
    switches = [ch for ch, v in verdicts.items() if v.switch]
    lines.append("VERDICT: " + (f"SWITCH to {switches[0]}" if len(switches) == 1
                                else "KEEP the incumbent" if not switches
                                else f"tie among {switches}"))
    return "\n".join(lines)
