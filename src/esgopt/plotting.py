"""One palette and one set of axes defaults, so every figure reads as one system.

Hues are assigned to entities in a fixed order and never recycled: a series keeps
its colour across every figure in the paper.
"""
from __future__ import annotations

import textwrap

import matplotlib as mpl

INK = "#191919"        # primary text
INK_SOFT = "#666666"   # secondary text, axis labels
GRIDLINE = "#e4e4e4"
RULE = "#d6d6d6"
DOMINATED = "#c9c9c9"

NSGA = "#257de0"       # slot 1 - NSGA-II / the Pareto front
EQUAL = "#f47230"      # slot 2 - equal weight (1/N)
CAPPED = "#00b894"     # slot 3 - max-Sharpe with carbon cap
TRAIN = NSGA           # in-sample
TEST = EQUAL           # out-of-sample

BENCHMARK = "#8a8a8a"  # slot 4 - the market index

STRATEGY_COLOURS = {
    "NSGA-II knee": NSGA,
    "1/N equal weight": EQUAL,
    "max-Sharpe, carbon cap": CAPPED,
    "NIFTY 50 index": BENCHMARK,
}

#: The index is context, not a competitor, so it is drawn subordinate: grey and
#: dashed, behind the strategies. Giving it a fourth hue would read as a fourth
#: strategy and would make the figure's one comparison harder to see, not easier.
STRATEGY_STYLE = {
    "NIFTY 50 index": {"linestyle": (0, (5, 2)), "linewidth": 1.6, "zorder": 1},
}

RC = {
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": INK_SOFT,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.titlecolor": INK,
    "axes.labelsize": 10,
    "axes.labelcolor": INK_SOFT,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "grid.color": GRIDLINE,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2.0,
    "font.size": 10,
}


def use_house_style() -> None:
    mpl.rcParams.update(RC)


def style(ax, *, xlabel="", ylabel="", title="", grid="y"):
    """Recessive grid and axes; the data carries the ink."""
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=12)
    if grid in ("y", "both"):
        ax.yaxis.grid(True, zorder=0)
    if grid in ("x", "both"):
        ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    return ax


def caption(fig, text, y=-0.07, width=None):
    """Put a wrapped caption under a figure.

    Wrapped, because matplotlib's text does not wrap and a two-line caption under a
    wide multi-panel figure was otherwise emitted as one line running the full width
    of the image, which is unreadable once the figure is scaled into a page.

    `width` is in characters and is derived from the figure width when not given: at
    8.5pt a character averages close to 0.062 inch, and 0.94 keeps the text inside
    the canvas rather than flush to its edge.
    """
    if width is None:
        width = max(60, int(fig.get_figwidth() * 0.94 / 0.062))
    wrapped = "\n".join(textwrap.wrap(" ".join(text.split()), width=width))
    fig.text(0.0, y, wrapped, fontsize=8.5, color=INK_SOFT, ha="left", va="top")
