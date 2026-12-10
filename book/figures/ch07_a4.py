"""Chapter 7 figures for A4 P1 and P3: signal propagation across depth.

Reads ``book/rundata/a4`` (our Modal runs, compacted by
``experiments.a4_stability.book_rundata``); run with
``uv run python -m book.figures.ch07_a4``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from book.tools.plotstyle import (
    BLUE_RAMP,
    NEUTRAL,
    PALETTE,
    TEXT_SECONDARY,
    apply_style,
)

BOOK_ROOT = Path(__file__).resolve().parents[1]
BASELINE = "a4-d8-lr0.003"

P1_LABELS = {
    "d8": "baseline d8",
    "d8-no-qknorm": "no QK norm",
    "d8-no-rope": "no RoPE",
    "d8-no-final-norm": "no final norm",
    "d8-gated-attention": "gated attention",
    "d8-gated-norm": "gated norm",
    "d8-gated-residual": "gated residual",
    "d8-no-prenorm": "no pre-norm",
    "d8-postnorm": "post-norm",
    "d8-no-residual": "no residual",
}
# P3 depth-mixing rules, shared by both families ("d8-..." and "rnn-...").
P3_RULES = {
    "": "baseline (sum)",
    "-learned": "learned weights (ours)",
    "-uniform": "uniform average",
    "-attention": "attention residual",
    "-block2": "attention, blocks of 2",
    "-block4": "attention, blocks of 4",
    "-blockskip": "one skip per block",
    "-half": "half-and-half",
    "-ema01": "EMA, keep 0.1",
    "-ema09": "EMA, keep 0.9",
}
STAGE_COLORS = {"init": NEUTRAL, "early": PALETTE[1], "final": PALETTE[0]}
STAGE_LABELS = {"init": "initialization", "early": "step 100", "final": "trained"}


def load(rundata: Path) -> dict[str, pd.DataFrame]:
    folder = rundata / "a4"
    return {path.stem: pd.read_csv(path) for path in folder.glob("*.csv")}


def run_label(row: pd.Series, labels: dict[str, str]) -> str:
    label = labels[row["variant"]]
    return f"{label}, LR {row['learning_rate']:g}"


def sublayer_ticks(ax: plt.Axes, count: int = 16) -> None:
    """Index 0 is the embedding; odd indices attention, even indices MLP."""
    ax.set_xticks(range(0, count + 1, 2))
    ax.set_xlabel("Sublayer (0 = embedding)")


def plot_opening(data: dict[str, pd.DataFrame], out: Path) -> Path:
    curves = data["curves"]
    runs = data["runs"].set_index("run")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    shown = [
        (BASELINE, PALETTE[0], "x + F(N(x))  (baseline)"),
        ("a4-d8-no-residual-lr0.003", PALETTE[7], "F(N(x))  (no residual)"),
    ]
    for run, color, label in shown:
        curve = curves[curves["run"] == run]
        ax.plot(curve["step"], curve["val_loss"], color=color, label=label)
        final = runs.loc[run, "final_val_loss"]
        ax.annotate(
            f"{final:.2f}",
            (curve["step"].iloc[-1], final),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=color,
        )
    ax.set_ylim(2.5, 9)
    ax.set_xlabel("Update")
    ax.set_ylabel("Validation loss")
    ax.set_title("Same d8 model, with and without the residual addition")
    ax.legend(loc="upper right")
    path = out / "opening_curves.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_depth_profile(data: dict[str, pd.DataFrame], out: Path) -> Path:
    depth = data["depth"]
    depth = depth[(depth["run"] == BASELINE) & (depth["objective"] == "full")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))
    fields = [
        ("activation_rms", "Stream RMS", "Residual stream size", False),
        ("gradient_rms", "Gradient RMS", "Gradient at the stream", True),
        (
            "raw_branch_input_ratio",
            "RMS(branch output) / RMS(stream)",
            "Relative size of each update",
            False,
        ),
    ]
    for ax, (field, ylabel, title, log) in zip(axes, fields):
        for stage, color in STAGE_COLORS.items():
            rows = depth[depth["stage"] == stage]
            x = rows["index"]
            if field == "raw_branch_input_ratio":
                # Row i holds branch i + 1 relative to the stream it reads.
                rows = rows[rows["index"].between(2, 15)]
                x = rows["index"] + 1
            ax.plot(
                x,
                rows[field],
                "o-",
                color=color,
                markersize=3.5,
                label=STAGE_LABELS[stage],
            )
        if log:
            ax.set_yscale("log")
        sublayer_ticks(ax)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    axes[0].legend()
    axes[2].set_ylim(0, 1)
    axes[2].set_xlim(-0.5, 16.5)
    axes[2].text(
        0,
        0.97,
        "sublayers 1-2: ratio > 1\n(the embedding is tiny)",
        va="top",
        color=TEXT_SECONDARY,
        fontsize=7,
    )
    path = out / "p1_depth_profile.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def _bars(
    ax: plt.Axes,
    table: pd.DataFrame,
    labels: dict[str, str],
    baseline: float,
    clip: float,
    *,
    reference: str = "d8",
    left: float = 2.8,
) -> None:
    table = table.sort_values("final_val_loss", ascending=False)
    names = [run_label(row, labels) for _, row in table.iterrows()]
    values = table["final_val_loss"].to_numpy(float)
    colors = [PALETTE[0] if v == reference else NEUTRAL for v in table["variant"]]
    shown = np.minimum(values, clip)
    ax.barh(names, shown - left, left=left, color=colors, height=0.65)
    for y, (value, bar) in enumerate(zip(values, shown)):
        text = f"{value:.3f}" if value < clip else f"{value:.2f} (bar clipped)"
        ax.text(bar + 0.005, y, " " + text, va="center", color=TEXT_SECONDARY)
    ax.axvline(baseline, color=PALETTE[0], linewidth=0.8, linestyle="--")
    ax.set_xlim(left, clip + 0.12)
    ax.set_xlabel("Final validation loss (lower is better)")
    ax.grid(axis="y", visible=False)


def plot_p1_variants(data: dict[str, pd.DataFrame], out: Path) -> Path:
    runs = data["runs"]
    table = runs[runs["variant"].isin(P1_LABELS)]
    baseline = runs.set_index("run").loc[BASELINE, "final_val_loss"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    _bars(ax, table, P1_LABELS, baseline, clip=3.3)
    ax.set_title("A4 P1: one change to the d8 transformer at a time")
    path = out / "p1_variants.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_block_norms(data: dict[str, pd.DataFrame], out: Path) -> Path:
    """Quiz Q1: block-output RMS and gradient RMS of three trained variants."""
    depth = data["depth"]
    runs = data["runs"].set_index("run")
    shown = [
        ("a4-d8-no-prenorm-lr0.001", PALETTE[1], "no pre-norm  x + F(x)"),
        ("a4-d8-postnorm-lr0.001", PALETTE[2], "post-norm  N(x + F(x))"),
        ("a4-d8-no-residual-lr0.003", PALETTE[7], "no residual  F(N(x))"),
        (BASELINE, NEUTRAL, "baseline  x + F(N(x))"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3))
    for run, color, label in shown:
        if run not in runs.index:
            continue
        rows = depth[
            (depth["run"] == run)
            & (depth["stage"] == "final")
            & (depth["objective"] == "full")
        ]
        blocks = rows[rows["index"].isin(range(2, 17, 2))]
        style = "--" if run == BASELINE else "-"
        for ax, field in zip(axes, ("activation_rms", "gradient_rms")):
            ax.plot(
                blocks["index"] // 2,
                blocks[field],
                "o" + style,
                color=color,
                markersize=4,
                label=label,
            )
    for ax, title in zip(
        axes, ("(a) Block-output RMS", "(b) Gradient RMS at the block output")
    ):
        ax.set_yscale("log")
        ax.set_xlabel("Block")
        ax.set_xticks(range(1, 9))
        ax.set_title(title)
    axes[0].set_ylabel("RMS")
    axes[1].legend(fontsize=7)
    path = out / "q1_block_norms.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_attention_sink(data: dict[str, pd.DataFrame], out: Path) -> Path:
    """First-token attention mass per layer, averaged over heads and late queries."""
    heads = data["attention_head"]
    fig, axes = plt.subplots(
        1, 2, figsize=(9.0, 3.1), width_ratios=[1, 1.25], layout="constrained"
    )
    shown = [
        (BASELINE, "init", NEUTRAL, "baseline, initialization"),
        (BASELINE, "final", PALETTE[0], "baseline, trained"),
        ("a4-d8-gated-attention-lr0.003", "final", PALETTE[1], "gated attention"),
    ]
    for run, stage, color, label in shown:
        rows = heads[(heads["run"] == run) & (heads["stage"] == stage)]
        if rows.empty:
            continue
        mean = rows.groupby("layer")["first_mass"].mean()
        axes[0].plot(mean.index, mean, "o-", color=color, markersize=4, label=label)
    uniform = heads[heads["run"] == BASELINE]["uniform"].mean()
    axes[0].axhline(uniform, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
    axes[0].text(
        8, uniform, "uniform attention", ha="right", va="bottom", color=TEXT_SECONDARY
    )
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Attention on token 0")
    axes[0].set_ylim(0, 0.5)
    axes[0].set_title("(a) Mean over heads")
    axes[0].legend(loc="upper left", fontsize=7)
    final = heads[(heads["run"] == BASELINE) & (heads["stage"] == "final")]
    grid = final.pivot(index="head", columns="layer", values="first_mass")
    image = axes[1].imshow(grid, cmap=BLUE_RAMP, vmin=0, vmax=1, aspect="auto")
    axes[1].set_xticks(range(grid.shape[1]), grid.columns)
    axes[1].set_yticks(range(grid.shape[0]), grid.index)
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Head")
    axes[1].grid(False)
    axes[1].set_title("(b) Trained baseline, every head")
    fig.colorbar(image, ax=axes[1], label="Attention on token 0")
    path = out / "p1_attention_sink.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_p3_variants(data: dict[str, pd.DataFrame], out: Path) -> Path:
    # P3 compares mixing rules at the course LR centers; drop the tanh RNN
    # retrained at the P4 rate so each variant has exactly one run.
    runs = data["runs"]
    runs = runs[runs["run"] != "a4-rnn-lr0.002"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), layout="constrained")
    for ax, family, left, clip in (
        (axes[0], "d8", 2.8, 3.2),
        (axes[1], "rnn", 3.4, 3.8),
    ):
        labels = {family + rule: label for rule, label in P3_RULES.items()}
        table = runs[runs["variant"].isin(labels)]
        baseline = table.set_index("variant").loc[family, "final_val_loss"]
        _bars(ax, table, labels, baseline, clip, reference=family, left=left)
    axes[0].set_title("(a) d8 transformer")
    axes[1].set_title("(b) Modern tanh RNN")
    path = out / "p3_variants.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def routing_matrix(rows: pd.DataFrame) -> np.ndarray:
    """Router-by-source matrix; sources a router cannot read are NaN."""
    size = int(rows["router"].max()) + 1
    matrix = np.full((size, size), np.nan)
    matrix[rows["router"].to_numpy(int), rows["source"].to_numpy(int)] = rows["weight"]
    return matrix


def _matrix_panel(ax: plt.Axes, matrix: np.ndarray, title: str, vmax: float):
    image = ax.imshow(matrix, cmap=BLUE_RAMP, vmin=0, vmax=vmax, aspect="auto")
    size = matrix.shape[0]
    ax.set_xticks(range(0, size, 2))
    ax.set_yticks(range(0, size, 2))
    ax.set_xlabel("Source (0 = embedding, odd attention, even MLP)")
    ax.set_ylabel("Reader (16 = final read)")
    ax.grid(False)
    ax.set_title(title)
    return image


def plot_routing(data: dict[str, pd.DataFrame], out: Path) -> Path:
    routing = data["routing"]
    run = "a4-d8-attention-lr0.006"
    rows = routing[(routing["run"] == run) & (routing["stage"] == "final")]
    matrix = routing_matrix(rows)
    fig = plt.figure(figsize=(9.0, 5.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[3.2, 1.5])
    left, right = top.subplots(1, 2)
    image = _matrix_panel(left, matrix, "(a) Attention residual, LR 0.006", 0.6)
    learned = data["mix_weights"]
    learned = learned[
        (learned["run"] == "a4-d8-learned-lr0.003") & (learned["stage"] == "final")
    ]
    if not learned.empty:
        weights = routing_matrix(learned)
        limit = np.nanmax(np.abs(weights))
        shown = right.imshow(
            weights, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto"
        )
        right.set_xticks(range(0, weights.shape[0], 2))
        right.set_yticks(range(0, weights.shape[0], 2))
        right.set_xlabel("Source (0 = embedding, odd attention, even MLP)")
        right.grid(False)
        right.set_title("(b) Learned weights (ours); init = all ones")
        top.colorbar(shown, ax=right, label="Weight")
    top.colorbar(image, ax=left, label="Routing weight")
    strip = bottom.subplots()
    final = matrix[-1]
    kinds = [PALETTE[1]] + [PALETTE[0] if i % 2 else PALETTE[6] for i in range(1, 17)]
    strip.bar(range(len(final)), 100 * final, color=kinds, width=0.7)
    for source, value in enumerate(final):
        strip.text(
            source,
            100 * value,
            f"{100 * value:.1f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    strip.set_xticks(range(len(final)))
    strip.set_ylabel("Weight (%)")
    strip.set_ylim(0, 100 * final.max() * 1.25)
    strip.grid(axis="x", visible=False)
    strip.set_xlabel("Source (orange embedding, blue attention, violet MLP)")
    strip.set_title("(c) Final read of (a), before the output norm (quiz Q5b)")
    path = out / "p3_routing.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_figures(rundata: Path, out_dir: Path) -> list[Path]:
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load(rundata)
    return [
        plot_opening(data, out_dir),
        plot_depth_profile(data, out_dir),
        plot_p1_variants(data, out_dir),
        plot_block_norms(data, out_dir),
        plot_attention_sink(data, out_dir),
        plot_p3_variants(data, out_dir),
        plot_routing(data, out_dir),
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rundata", type=Path, default=BOOK_ROOT / "rundata")
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch07")
    args = parser.parse_args(argv)
    for path in make_figures(args.rundata, args.out):
        print(path)


if __name__ == "__main__":
    main()
