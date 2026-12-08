"""Concept figures for Chapter 0 (the d8 model organism).

Run with ``uv run python -m book.figures.ch00_concepts``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from book.tools.plotstyle import PALETTE, apply_style

BOOK_ROOT = Path(__file__).resolve().parents[1]
FIGURES = [
    "d8_architecture.svg",
    "param_breakdown.svg",
    "lr_schedules.svg",
    "default_loss_curve.svg",
]
VOCAB = 4096
TOTAL_STEPS = 9375


def ladder_parameters(depth: int) -> dict[str, int]:
    """Parameter counts of the course's dX model (hidden = 64 X, MLP = 3.5 hidden)."""
    hidden = 64 * depth
    mlp = int(3.5 * hidden)
    head_dim = 64
    per_block_attn = 4 * hidden * hidden + 2 * head_dim
    per_block_mlp = 3 * hidden * mlp
    return {
        "embedding": VOCAB * hidden,
        "attention": depth * per_block_attn,
        "mlp": depth * per_block_mlp,
        "norm": depth * 2 * hidden + hidden,
        "lm_head": VOCAB * hidden,
    }


def plot_architecture(out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 6.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis("off")

    def box(y: float, text: str, color: str, x: float = 2.0, w: float = 6.0) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                0.9,
                boxstyle="round,pad=0.08",
                facecolor=color,
                edgecolor="#333333",
                linewidth=0.8,
            )
        )
        ax.text(x + w / 2, y + 0.45, text, ha="center", va="center", fontsize=8.5)

    def arrow(y0: float, y1: float) -> None:
        ax.add_patch(
            FancyArrowPatch((5, y0), (5, y1), arrowstyle="-|>", mutation_scale=10)
        )

    box(0.2, "Input: 1024 token IDs (vocabulary 4096)", "#f2f2f2")
    arrow(1.1, 1.6)
    box(1.6, "Embedding: each ID → 512-dim vector", "#dbe9f6")
    arrow(2.5, 3.0)
    ax.add_patch(
        FancyBboxPatch(
            (1.4, 3.0),
            7.2,
            5.6,
            boxstyle="round,pad=0.1",
            facecolor="none",
            edgecolor=PALETTE[0],
            linewidth=1.4,
            linestyle="--",
        )
    )
    ax.text(
        8.75, 5.8, "× 8 layers", color=PALETTE[0], fontsize=11, rotation=90, va="center"
    )
    box(3.3, "RMSNorm (rescale to unit RMS)", "#fff2cc")
    box(4.4, "Causal attention: 8 heads, RoPE, QK-norm", "#fde2cf")
    ax.text(5, 5.55, "⊕ residual: h = h + Attention(Norm(h))", ha="center", fontsize=8)
    box(6.0, "RMSNorm", "#fff2cc")
    box(7.1, "SwiGLU MLP: 512 → 1792 → 512", "#d9ead3")
    ax.text(5, 8.25, "⊕ residual: h = h + MLP(Norm(h))", ha="center", fontsize=8)
    arrow(8.7, 9.2)
    box(9.2, "Final RMSNorm", "#fff2cc")
    arrow(10.1, 10.6)
    box(10.6, "LM head: 512 dims → 4096 logits", "#dbe9f6")
    arrow(11.5, 12.0)
    box(
        12.0,
        "softmax → next-token probabilities; loss = −log p(correct token)",
        "#f2f2f2",
    )
    path = out / "d8_architecture.svg"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_param_breakdown(out: Path) -> Path:
    depths = list(range(4, 13))
    parts = ["embedding", "attention", "mlp", "lm_head", "norm"]
    labels = {
        "embedding": "Embeddings",
        "attention": "Attention",
        "mlp": "MLP",
        "lm_head": "LM head",
        "norm": "RMSNorm",
    }
    counts = {d: ladder_parameters(d) for d in depths}
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    bottom = np.zeros(len(depths))
    for color, part in zip(PALETTE, parts):
        values = np.array([counts[d][part] for d in depths]) / 1e6
        ax.bar(
            [f"d{d}" for d in depths],
            values,
            bottom=bottom,
            color=color,
            label=labels[part],
        )
        bottom += values
    for i, total in enumerate(bottom):
        ax.text(i, total, f"{total:.0f}M", ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("Parameters (millions)")
    ax.set_title("The dX ladder: width grows with depth")
    ax.legend(ncols=2)
    path = out / "param_breakdown.svg"
    fig.savefig(path)
    plt.close(fig)
    return path


def schedule(kind: str, steps: np.ndarray, warmup: float = 0.01) -> np.ndarray:
    """Learning-rate multiplier of the course's schedules (peak = 1)."""
    warm = int(TOTAL_STEPS * warmup)
    progress = np.clip((steps - warm) / (TOTAL_STEPS - warm), 0, 1)
    if kind == "linear":
        after = 1 - progress
    elif kind == "cos":
        after = 0.5 * (1 + np.cos(np.pi * progress))
    elif kind == "constant":
        after = np.ones_like(progress)
    elif kind == "wsd0.2":
        after = np.clip((1 - progress) / 0.2, 0, 1)
    else:
        raise ValueError(kind)
    return np.where(steps < warm, steps / max(warm, 1), after)


def plot_lr_schedules(out: Path) -> Path:
    steps = np.arange(TOTAL_STEPS)
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    names = {
        "linear": "Linear decay (default)",
        "cos": "Cosine",
        "constant": "Constant",
        "wsd0.2": "WSD: flat, decay in last 20%",
    }
    for color, (kind, label) in zip(PALETTE, names.items()):
        ax.plot(steps, 0.003 * schedule(kind, steps), color=color, label=label)
    ax.axvspan(0, int(TOTAL_STEPS * 0.01), color="#efefef", lw=0)
    ax.annotate(
        "Warmup: first 1% (93 steps),\nlinear from 0 to peak",
        xy=(93, 0.0015),
        xytext=(1300, 0.0011),
        arrowprops={"arrowstyle": "->"},
        fontsize=7.5,
    )
    ax.set_xlabel("Optimizer step (9375 total)")
    ax.set_ylabel("Learning rate")
    ax.set_title("Four schedules at peak learning rate 0.003")
    ax.legend(loc="lower left")
    path = out / "lr_schedules.svg"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_default_curve(rundata: Path, out: Path) -> Path:
    runs = pd.read_csv(rundata / "runs.csv")
    default = runs[runs["run_name"] == "model-d8-lr0.003-tok614M"].iloc[0]
    curve = pd.read_csv(rundata / "curves" / f"{default['run_id']}.csv")
    train = curve.dropna(subset=["train_loss"])
    val = curve.dropna(subset=["val_loss"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, xscale in ((left, "linear"), (right, "log")):
        ax.plot(
            train["step"] + 1,
            train["train_loss"],
            color=PALETTE[5],
            lw=0.6,
            label="Train loss (one batch)",
        )
        ax.plot(
            val["step"] + 1,
            val["val_loss"],
            "o-",
            color=PALETTE[0],
            ms=2,
            label="Validation loss",
        )
        ax.axhline(np.log(VOCAB), color="grey", ls=":", lw=1)
        ax.set_xscale(xscale)
        ax.set_xlabel("Optimizer step" + (" (log scale)" if xscale == "log" else ""))
        ax.set_ylabel("Loss (nats / token)")
    left.text(
        5500,
        np.log(VOCAB) - 0.35,
        "ln 4096 ≈ 8.32: uniform guessing",
        fontsize=7,
        color="grey",
    )
    left.set_title("Linear axis: the first few hundred steps")
    right.set_title("Log axis: the slow late decline")
    final = float(val["val_loss"].iloc[-1])
    right.annotate(
        f"Final validation loss {final:.3f}",
        xy=(val["step"].iloc[-1], final),
        xytext=(30, 6.0),
        arrowprops={"arrowstyle": "->"},
        fontsize=7.5,
    )
    left.legend()
    path = out / "default_loss_curve.svg"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_figures(rundata: Path, out_dir: Path) -> list[Path]:
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_architecture(out_dir),
        plot_param_breakdown(out_dir),
        plot_lr_schedules(out_dir),
        plot_default_curve(rundata, out_dir),
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rundata", type=Path, default=BOOK_ROOT / "rundata" / "a1")
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch00")
    args = parser.parse_args(argv)
    for path in make_figures(args.rundata, args.out):
        print(path)


if __name__ == "__main__":
    main()
