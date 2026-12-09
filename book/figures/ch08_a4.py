"""Chapter 8 figures for A4 P2 and P4: signal propagation across time.

Reads ``book/rundata/a4`` (our Modal runs, compacted by
``experiments.a4_stability.book_rundata``); run with
``uv run python -m book.figures.ch08_a4``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from book.figures.ch07_a4 import BASELINE, load
from book.tools.plotstyle import (
    NEUTRAL,
    PALETTE,
    TEXT_SECONDARY,
    apply_style,
)

BOOK_ROOT = Path(__file__).resolve().parents[1]
MODERN = "a4-rnn-lr0.001"
# The tanh baseline at the best rate of the quiz Q6 grid, used only in P4.
P4_TANH = "a4-rnn-lr0.002"
PLAIN = "a4-rnn4-lr0.001"
GRU = "a4-gru-lr0.004"
# The three models compared throughout the chapter, in a fixed color order.
FAMILY = [
    (BASELINE, PALETTE[0], "transformer d8"),
    (GRU, PALETTE[2], "GRU"),
    (MODERN, PALETTE[1], "modern tanh RNN"),
    (PLAIN, NEUTRAL, "plain 4-layer RNN"),
]

P2_LABELS = {
    "rnn1": "plain 1-layer RNN",
    "rnn4": "plain 4-layer RNN",
    "rnn": "modern tanh RNN",
    "rnn-no-residual": "no depth residual",
    "rnn-no-prenorm": "no pre-norm",
    "rnn-rope": "add RoPE",
    "rnn-final-norm": "add final norm",
    "rnn-postnorm": "post-norm",
    "rnn-gated-residual": "gated residual",
    "rnn-gated-output": "gated recurrent output",
    "rnn-gated-norm": "gated norm",
}
P4_LABELS = {
    "rnn": "tanh  h = c",
    "rnn-time-residual": "time residual  h = h + c",
    "rnn-norm-time-residual": "normalized time residual",
    "gru": "GRU",
    "gru-fixed025": "GRU, fixed write gate 0.25",
    "gru-keep": "GRU, write bias -1 (ours)",
}
# (component, transformer without, transformer with, RNN without, RNN with)
COMPONENTS = [
    ("depth residual", "d8-no-residual", "d8", "rnn-no-residual", "rnn"),
    ("pre-norm", "d8-no-prenorm", "d8", "rnn-no-prenorm", "rnn"),
    ("pre-norm, not post-norm", "d8-postnorm", "d8", "rnn-postnorm", "rnn"),
    ("RoPE", "d8-no-rope", "d8", "rnn", "rnn-rope"),
    ("final norm", "d8-no-final-norm", "d8", "rnn", "rnn-final-norm"),
    ("gated residual", "d8", "d8-gated-residual", "rnn", "rnn-gated-residual"),
    ("gated norm", "d8", "d8-gated-norm", "rnn", "rnn-gated-norm"),
    ("gated output", "d8", "d8-gated-attention", "rnn", "rnn-gated-output"),
]


def depth_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """P1/P2 runs: drop the tanh RNN retrained at P4's learning rate."""
    return runs[runs["run"] != P4_TANH]


def best_by_variant(runs: pd.DataFrame) -> pd.Series:
    """Lowest final validation loss per variant over the learning rates we ran."""
    return runs.groupby("variant")["final_val_loss"].min()


def component_gains(best: pd.Series) -> pd.DataFrame:
    """Loss improvement from adding each component, per family; NaN if missing."""
    rows = []
    for name, t_without, t_with, r_without, r_with in COMPONENTS:
        rows.append(
            dict(
                component=name,
                transformer=best.get(t_without, np.nan) - best.get(t_with, np.nan),
                rnn=best.get(r_without, np.nan) - best.get(r_with, np.nan),
            )
        )
    return pd.DataFrame(rows)


def plot_opening(data: dict[str, pd.DataFrame], out: Path) -> Path:
    curves = data["curves"]
    runs = data["runs"].set_index("run")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for run, color, label in FAMILY:
        if run not in runs.index:
            continue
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
    ax.set_ylim(2.7, 5.5)
    ax.set_xlabel("Update")
    ax.set_ylabel("Validation loss")
    ax.set_title("Same recipe; only the sequence-mixing rule differs")
    ax.legend(loc="upper right")
    path = out / "opening_curves.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def _bars(ax: plt.Axes, table: pd.DataFrame, labels: dict[str, str], ref: str):
    table = table.sort_values("final_val_loss", ascending=False)
    names = [
        f"{labels[row['variant']]}, LR {row['learning_rate']:g}"
        for _, row in table.iterrows()
    ]
    values = table["final_val_loss"].to_numpy(float)
    colors = [PALETTE[1] if v == ref else NEUTRAL for v in table["variant"]]
    low = np.floor(10 * np.nanmin(values) - 1) / 10
    ax.barh(names, values - low, left=low, color=colors, height=0.65)
    for y, value in enumerate(values):
        ax.text(value, y, f" {value:.3f}", va="center", color=TEXT_SECONDARY)
    best = table.set_index("variant")["final_val_loss"]
    ax.axvline(best.loc[ref], color=PALETTE[1], linewidth=0.8, linestyle="--")
    ax.set_xlim(low, np.nanmax(values) + 0.12)
    ax.set_xlabel("Final validation loss (lower is better)")
    ax.grid(axis="y", visible=False)


def plot_p2_variants(data: dict[str, pd.DataFrame], out: Path) -> Path:
    runs = depth_runs(data["runs"])
    table = runs[runs["variant"].isin(P2_LABELS)]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    _bars(ax, table, P2_LABELS, "rnn")
    ax.set_title("A4 P2: plain RNNs and one change to the modern RNN at a time")
    path = out / "p2_variants.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_component_gains(data: dict[str, pd.DataFrame], out: Path) -> Path:
    gains = component_gains(best_by_variant(depth_runs(data["runs"])))
    gains.to_csv(out / "component_gains.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(len(gains))
    for offset, column, color, label in (
        (-0.2, "transformer", PALETTE[0], "transformer d8"),
        (0.2, "rnn", PALETTE[1], "modern tanh RNN"),
    ):
        values = gains[column].to_numpy(float)
        shown = np.clip(values, -0.3, 0.3)
        ax.barh(y + offset, shown, height=0.38, color=color, label=label)
        for yy, value, bar in zip(y + offset, values, shown):
            if np.isnan(value):
                continue
            ax.text(
                bar,
                yy,
                f" {value:+.3f} " if abs(value) < 0.3 else f" {value:+.2f} ",
                va="center",
                ha="left" if bar >= 0 else "right",
                color=TEXT_SECONDARY,
                fontsize=7,
            )
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.set_yticks(y, gains["component"])
    ax.invert_yaxis()
    ax.set_xlim(-0.45, 0.45)
    ax.set_xlabel("Loss without - loss with (positive: the component helps)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("What each component is worth in each family (bars clipped at 0.3)")
    path = out / "component_gains.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_stream_growth(data: dict[str, pd.DataFrame], out: Path) -> Path:
    """Quiz Q2(a): block-output RMS relative to block 1, both families."""
    depth = data["depth"]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for run, color, label in FAMILY[:3] + [FAMILY[3]]:
        rows = depth[
            (depth["run"] == run)
            & (depth["stage"] == "final")
            & (depth["objective"] == "full")
        ]
        if rows.empty:
            continue
        blocks = rows[(rows["index"] >= 2) & (rows["index"] % 2 == 0)]
        if run == PLAIN:
            # The plain RNN has one row per layer and no MLP branches.
            blocks = rows[rows["index"] >= 1]
        values = blocks["activation_rms"].to_numpy(float)
        ax.plot(
            np.arange(1, len(values) + 1),
            values / values[0],
            "o-",
            color=color,
            markersize=4,
            label=f"{label}: R(4/1) = {values[min(3, len(values) - 1)] / values[0]:.1f}",
        )
    ax.set_yscale("log")
    plain = FuncFormatter(lambda value, _: f"{value:g}")
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(plain)
    ax.set_xlabel("Block")
    ax.set_ylabel("RMS(block output) / RMS(block 1)")
    ax.set_title("Stream growth across depth (trained models)")
    ax.legend(fontsize=7)
    path = out / "stream_growth.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_temporal(data: dict[str, pd.DataFrame], out: Path) -> Path:
    """Quiz Q3(b): hidden-state gradients and saturation across time, layer 1."""
    temporal = data["temporal"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))
    for run, color, label in FAMILY[1:]:
        rows = temporal[
            (temporal["run"] == run)
            & (temporal["stage"] == "final")
            & (temporal["layer"] == 1)
        ]
        if rows.empty:
            continue
        for ax, objective in zip(axes[:2], ("last", "full")):
            part = rows[rows["objective"] == objective]
            ax.plot(part["t"], part["gradient_rms"], color=color, label=label)
        part = rows[rows["objective"] == "full"]
        axes[2].plot(part["t"], part["saturated"], color=color, label=label)
    for ax, title in zip(
        axes,
        (
            "(a) Last-token loss: RMS dL_T/dh_t",
            "(b) Full loss: RMS dL/dh_t",
            "(c) Fraction |h_t| > 0.95",
        ),
    ):
        ax.set_xlabel("Position t")
        ax.set_title(title)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[0].set_ylabel("Gradient RMS, layer 1")
    axes[2].set_ylim(0, 1)
    axes[0].legend(fontsize=7)
    path = out / "temporal_gradients.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_embedding_reach(data: dict[str, pd.DataFrame], out: Path) -> Path:
    """Last-token gradient at each input embedding, shared by both families."""
    grads = data["embedding_gradient"]
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for run, color, label in FAMILY:
        rows = grads[
            (grads["run"] == run)
            & (grads["stage"] == "final")
            & (grads["objective"] == "last")
        ]
        if rows.empty:
            continue
        distance = 1023 - rows["t"]
        ax.plot(distance + 1, rows["gradient_rms"], color=color, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Distance from the predicted token + 1")
    ax.set_ylabel("RMS dL_T / d(embedding)")
    ax.set_title("How far back the last prediction's gradient reaches")
    ax.legend(fontsize=7)
    path = out / "embedding_reach.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_context(data: dict[str, pd.DataFrame], out: Path) -> Path:
    """Quiz Q3(a): loss increase when only the last K inputs are kept."""
    context = data["context"]
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for run, color, label in FAMILY:
        rows = context[context["run"] == run].sort_values("keep")
        if rows.empty:
            continue
        ax.errorbar(
            rows["keep"],
            rows["increase"],
            yerr=rows["sem"],
            fmt="o-",
            color=color,
            markersize=4,
            capsize=2,
            label=label,
        )
    ax.set_xscale("log")
    # Symlog keeps the small late-K gaps visible next to the large K=1 gap.
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_ylim(-0.005, 10)
    ax.set_xlabel("Inputs kept, K (plus the BOS token)")
    ax.set_ylabel("Loss increase vs all 1,023 inputs")
    ax.set_title("Useful context: removing older inputs (128 targets)")
    ax.legend()
    path = out / "context.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_similarity(data: dict[str, pd.DataFrame], out: Path) -> Path:
    """P2(e): adjacent-depth cosine and cosine between positions at fixed lags."""
    depth = data["depth"]
    cosine = data["temporal_cosine"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.1))
    for run, color, label in FAMILY[:3]:
        rows = depth[
            (depth["run"] == run)
            & (depth["stage"] == "final")
            & (depth["objective"] == "full")
            & (depth["index"] >= 1)
        ]
        x = rows["index"] / rows["index"].max()
        axes[0].plot(x, rows["adjacent_cosine"], "o-", color=color, ms=3, label=label)
        lags = cosine[(cosine["run"] == run) & (cosine["stage"] == "final")]
        if lags.empty:
            continue
        # Layer 0 holds the readout input, measured the same way in both families.
        last = lags[lags["layer"] == 0]
        axes[1].plot(last["lag"], last["cosine"], "o-", color=color, ms=4, label=label)
    axes[0].set_xlabel("Relative depth (sublayer / number of sublayers)")
    axes[0].set_ylabel("cos(x_l, x_(l-1))")
    axes[0].set_title("(a) Adjacent sublayers")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Lag between positions")
    axes[1].set_ylabel("cos(x_t, x_(t-lag)) at the readout")
    axes[1].set_title("(b) Positions at a fixed lag")
    axes[0].legend(fontsize=7)
    path = out / "similarity.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_p4_variants(data: dict[str, pd.DataFrame], out: Path) -> Path:
    runs = data["runs"]
    table = runs[runs["variant"].isin(P4_LABELS) & (runs["run"] != MODERN)]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    _bars(ax, table, P4_LABELS, "rnn")
    ax.set_title("A4 P4: changing only the update across time")
    path = out / "p4_variants.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_gates(data: dict[str, pd.DataFrame], out: Path) -> Path:
    """Quiz Q6(b): distribution of the learned GRU write gate per layer."""
    gates = data["gates"]
    rows = gates[(gates["run"] == GRU) & (gates["stage"] == "final")]
    bins = [c for c in rows.columns if c.startswith("bin")]
    centers = (np.arange(len(bins)) + 0.5) / len(bins)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.1), sharey=True)
    for ax, kind in zip(axes, ("update", "reset")):
        part = rows[rows["gate"].str.startswith(kind)].sort_values("gate")
        for index, (_, row) in enumerate(part.iterrows()):
            ax.plot(
                centers,
                row[bins].to_numpy(float),
                "o-",
                ms=3,
                color=PALETTE[index],
                label=(
                    f"layer {row['gate'][len(kind) :]}: mean {row['mean']:.2f}, "
                    f"{100 * row['outside_01_09']:.0f}% outside [0.1, 0.9]"
                ),
            )
        ax.axvspan(0.1, 0.9, color="#f3f3f3", zorder=0)
        ax.set_xlabel("Gate value")
        ax.legend(fontsize=6.5, loc="upper center")
    axes[0].set_ylabel("Fraction of (token, channel) pairs")
    axes[0].set_title("(a) Write gate z")
    axes[1].set_title("(b) Reset gate r")
    path = out / "gru_gates.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_p4_temporal(data: dict[str, pd.DataFrame], out: Path) -> Path:
    """State size and last-token gradient across time for the P4 updates."""
    temporal = data["temporal"]
    shown = [
        (P4_TANH, PALETTE[1], "tanh"),
        ("a4-rnn-time-residual-lr0.001", PALETTE[7], "time residual"),
        ("a4-rnn-norm-time-residual-lr0.002", PALETTE[6], "normalized time residual"),
        (GRU, PALETTE[2], "GRU"),
        ("a4-gru-keep-lr0.004", PALETTE[5], "GRU, write bias -1"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), layout="constrained")
    for run, color, label in shown:
        rows = temporal[
            (temporal["run"] == run)
            & (temporal["stage"] == "final")
            & (temporal["layer"] == 1)
        ]
        if rows.empty:
            continue
        full = rows[rows["objective"] == "full"]
        last = rows[rows["objective"] == "last"]
        axes[0].plot(full["t"], full["hidden_rms"], color=color, label=label)
        axes[1].plot(last["t"], last["gradient_rms"], color=color, label=label)
        axes[2].plot(full["t"], full["gradient_rms"], color=color, label=label)
    titles = (
        "(a) State size RMS(h_t)",
        "(b) Last-token loss: RMS dL_T/dh_t",
        "(c) Full loss: RMS dL/dh_t",
    )
    for ax, title in zip(axes, titles):
        ax.set_xlabel("Position t")
        ax.set_title(title)
        ax.set_yscale("log")
    axes[0].legend(fontsize=7)
    path = out / "p4_temporal.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_figures(rundata: Path, out_dir: Path) -> list[Path]:
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load(rundata)
    return [
        plot_opening(data, out_dir),
        plot_p2_variants(data, out_dir),
        plot_component_gains(data, out_dir),
        plot_stream_growth(data, out_dir),
        plot_temporal(data, out_dir),
        plot_embedding_reach(data, out_dir),
        plot_context(data, out_dir),
        plot_similarity(data, out_dir),
        plot_p4_variants(data, out_dir),
        plot_p4_temporal(data, out_dir),
        plot_gates(data, out_dir),
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rundata", type=Path, default=BOOK_ROOT / "rundata")
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch08")
    args = parser.parse_args(argv)
    for path in make_figures(args.rundata, args.out):
        print(path)


if __name__ == "__main__":
    main()
