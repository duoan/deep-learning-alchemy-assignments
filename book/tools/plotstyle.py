"""Shared matplotlib style for every figure in the book.

Figures are vector PDF with embedded TrueType fonts, so the book includes
them directly and they stay sharp at any zoom. Colors follow the dataviz reference
palette: a fixed categorical order, a one-hue blue ramp for magnitudes, and a
blue/red diverging pair around a neutral gray.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Categorical slots in fixed order (reference light palette).
PALETTE = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
NEUTRAL = "#9c9c9c"
# Status color for runs that diverged; always paired with an x marker and label.
DIVERGED_COLOR = "#d03b3c"
# Diverging pair: better (blue) vs worse (red) than a reference.
BETTER = "#257de0"
WORSE = "#ec4647"
# One-hue sequential ramp, light (low) to dark (high).
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_ramp",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)
# Learning rates keep the same color in every figure.
LR_COLORS = {
    0.0003: PALETTE[6],
    0.001: PALETTE[1],
    0.003: PALETTE[0],
    0.009: PALETTE[2],
    0.027: PALETTE[4],
}


def lr_color(lr: float) -> str:
    """Color for a learning rate, stable across figures."""
    for key, color in LR_COLORS.items():
        if abs(lr - key) <= 1e-6 * key:
            return color
    return NEUTRAL


def apply_style() -> None:
    plt.rcParams.update(
        {
            # Ubuntu Sans covers the U+2212 minus that tick labels need.
            "font.family": ["Ubuntu Sans", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Ubuntu Sans",
            "mathtext.it": "Ubuntu Sans:italic",
            "mathtext.bf": "Ubuntu Sans:bold",
            "mathtext.cal": "Ubuntu Sans",
            "mathtext.sf": "Ubuntu Sans",
            "font.size": 8.5,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlesize": 9.5,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "axes.edgecolor": "#bdbdbd",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "lines.linewidth": 1.5,
            "lines.markersize": 5,
            "lines.markeredgecolor": "white",
            "lines.markeredgewidth": 1,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "savefig.format": "pdf",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            "figure.dpi": 100,
        }
    )
