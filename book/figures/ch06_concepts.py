"""Chapter 6 concept figure: gradient descent on a one-dimensional quadratic.

On L(w) = S w^2 / 2 a gradient step multiplies w by (1 - eta * S), so the
iterates shrink when eta * S < 2 and oscillate with growing amplitude when
eta * S > 2. Run with ``uv run python -m book.figures.ch06_concepts``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from book.tools.plotstyle import DIVERGED_COLOR, NEUTRAL, PALETTE, apply_style

BOOK_ROOT = Path(__file__).resolve().parents[1]
ETA_S = (0.2, 1.5, 1.95, 2.05)


def quadratic_iterates(eta_s: float, steps: int, w0: float = 1.0) -> np.ndarray:
    """w_t for gradient descent on S w^2 / 2, which only depends on eta * S."""
    return w0 * (1.0 - eta_s) ** np.arange(steps + 1)


def plot_quadratic(out: Path) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.6), width_ratios=[1, 1.25])
    w = np.linspace(-1.6, 1.6, 200)
    ax0.plot(w, 0.5 * w**2, color=NEUTRAL, lw=1)
    for eta_s, color in ((1.5, PALETTE[0]), (2.1, DIVERGED_COLOR)):
        path = quadratic_iterates(eta_s, 6)
        path = path[np.abs(path) < 1.6]
        ax0.plot(
            path,
            0.5 * path**2,
            "-o",
            color=color,
            lw=0.8,
            ms=3.5,
            markeredgecolor=color,
            label=f"$\\eta S$ = {eta_s:g}",
        )
    ax0.set_xlabel("w")
    ax0.set_ylabel("loss")
    ax0.set_title("Iterates on the parabola")
    ax0.legend(loc="upper center")

    steps = 40
    t = np.arange(steps + 1)
    colors = (PALETTE[2], PALETTE[0], PALETTE[1], DIVERGED_COLOR)
    for eta_s, color in zip(ETA_S, colors):
        ax1.plot(
            t,
            np.abs(quadratic_iterates(eta_s, steps)),
            color=color,
            label=f"$\\eta S$ = {eta_s:g}",
        )
    ax1.axhline(1.0, color=NEUTRAL, lw=0.8, ls=":")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-6, 1e2)
    ax1.set_xlabel("step")
    ax1.set_ylabel("|w|")
    ax1.set_title("Distance from the minimum")
    ax1.legend(loc="lower left", ncols=2)
    fig.tight_layout()
    path = out / "quadratic_stability.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_figures(out_dir: Path) -> list[Path]:
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    return [plot_quadratic(out_dir)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch06")
    args = parser.parse_args(argv)
    for path in make_figures(args.out):
        print(path)


if __name__ == "__main__":
    main()
