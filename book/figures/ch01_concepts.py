"""Figures for Chapter 1 (Lecture 01). Run ``uv run python -m book.figures.ch01_concepts``."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from book.figures.ch02_a1 import load_runs, vary
from book.tools.plotstyle import PALETTE, apply_style

BOOK_ROOT = Path(__file__).resolve().parents[1]
# Final validation losses of the default d8 LR sweep, Lecture 01 slide 49.
COURSE_LR_SWEEP = {
    1e-4: 3.483,
    3e-4: 3.148,
    1e-3: 2.977,
    3e-3: 2.928,
    1e-2: 2.951,
    3e-2: 3.027,
}


def plot_lr_sweep_vs_course(rundata: Path, out: Path) -> Path:
    ours = vary(load_runs(rundata), "learning_rate").sort_values("learning_rate")
    ours = ours[~ours["diverged"]]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    lrs = np.array(list(COURSE_LR_SWEEP))
    ax.plot(
        lrs,
        list(COURSE_LR_SWEEP.values()),
        "s--",
        color=PALETTE[1],
        label="Course slide (L01 p. 49)",
    )
    ax.plot(
        ours["learning_rate"],
        ours["final_val_loss"],
        "o-",
        color=PALETTE[0],
        label="Our reproduction on Modal",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Peak learning rate")
    ax.set_ylabel("Final validation loss")
    ax.set_title("Same recipe, two independent learning-rate sweeps")
    ax.legend()
    path = out / "lr_sweep_vs_course.svg"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_figures(rundata: Path, out_dir: Path) -> list[Path]:
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    return [plot_lr_sweep_vs_course(rundata, out_dir)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rundata", type=Path, default=BOOK_ROOT / "rundata" / "a1")
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch01")
    args = parser.parse_args(argv)
    for path in make_figures(args.rundata, args.out):
        print(path)


if __name__ == "__main__":
    main()
