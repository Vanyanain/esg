"""Scoring a front, not a portfolio: hypervolume, IGD, and the box they live in."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD

from .config import Config

REF_POINT = np.array([1.1, 1.1, 1.1])   # normalised space, deliberately beyond the box
MAX_HV = float(REF_POINT.prod())


def objective_box(carbon: pd.Series, cfg: Config):
    """The fixed normalisation box, in raw objective units.

    An earlier version of this project took the box from the training front's own
    ideal and nadir. That is wrong, and wrong in a way that looks like a result:
    a training front spans perhaps 13% to 37% annualised return, so a test year
    returning -4% falls outside the box, clips to the reference point, contributes
    nothing, and HV_test comes out as exactly 0.000 with zero variance across seeds.
    delta_HV then reads 1.000 in every bad year and the metric has no resolution left.

    The box is therefore declared up front, in economic terms, independent of both
    fronts and identical in every fold -- which also makes HV comparable ACROSS folds,
    not just between train and test within one.

        return    +60% (ideal)  ..  -40% (reference)
        variance     0 (ideal)  ..  (60% vol)^2
        carbon       0 (ideal)  ..  the dirtiest single asset in the universe

    A point outside the box contributes nothing, as it should; the box is wide
    enough that this means "genuinely terrible", not merely "worse than training".
    """
    lo = np.array([-cfg.hv_ideal_return, 0.0, 0.0])
    span = np.array([cfg.hv_ideal_return - cfg.hv_ref_return,
                     cfg.hv_ref_vol ** 2,
                     float(carbon.max())])
    return lo, span


def normalise(F: np.ndarray, box) -> np.ndarray:
    lo, span = box
    return np.clip((np.atleast_2d(F) - lo) / span, 0.0, REF_POINT[0])


def hypervolume(F: np.ndarray, box) -> float:
    """Space dominated relative to a deliberately bad reference point. Higher is better."""
    return float(HV(ref_point=REF_POINT)(normalise(F, box)))


def igd(F_test: np.ndarray, F_ref: np.ndarray, box) -> float:
    """Mean distance from a reference front. Lower is better; sensitive to coverage gaps."""
    return float(IGD(normalise(F_ref, box))(normalise(F_test, box)))


def delta_hv(hv_train: float, hv_test: float) -> float:
    """(HV_train - HV_test) / HV_train. The project's headline stability measure."""
    return (hv_train - hv_test) / hv_train if hv_train > 0 else np.nan
