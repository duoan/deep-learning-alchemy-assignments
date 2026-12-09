"""Chapter 6 figures for A3 P3 (edge of stability) and P4 (inside the Hessian).

Reads ``book/rundata/a3`` (written by ``experiments.a3_optimization.book_data``);
run with ``uv run python -m book.figures.ch06_a3``.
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
    TEXT,
    TEXT_SECONDARY,
    apply_style,
)
from experiments.a3_optimization.book_data import symlog

BOOK_ROOT = Path(__file__).resolve().parents[1]
CONTEXT = 1024
FAMILY_COLORS = {
    "embedding": PALETTE[0],
    "attention": PALETTE[1],
    "qk_norm": PALETTE[3],
    "mlp": PALETTE[2],
    "norm": PALETTE[4],
    "head": PALETTE[6],
}


def _threshold(ax, value: float, label: str) -> None:
    ax.axhline(value, color=TEXT_SECONDARY, lw=0.9, ls="--")
    ax.text(
        ax.get_xlim()[1],
        value,
        f" {label}",
        va="bottom",
        ha="right",
        fontsize=6.5,
        color=TEXT_SECONDARY,
    )


def _runs(frame: pd.DataFrame, run: str) -> pd.DataFrame:
    return frame[frame["run"] == run].sort_values("step")


# ---------- P3 ----------


def plot_p3_clean(sharp: pd.DataFrame, losses: pd.DataFrame, out: Path) -> Path:
    s = _runs(sharp, "clean")
    loss = _runs(losses, "clean")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    axes[0].plot(loss["step"], loss["train_loss"], color=PALETTE[0], lw=0.8)
    axes[0].set_ylabel("training loss")
    axes[0].set_title("Training loss (full batch)")
    axes[0].set_xlabel("update")
    axes[1].plot(s["step"], s["eta_lambda"], "-o", ms=2.5, color=PALETTE[1])
    axes[1].set_yscale("log")
    axes[1].set_xlabel("update")
    axes[1].set_title("η·λmax against update")
    axes[2].plot(s["train_loss"], s["eta_lambda"], "-o", ms=2.5, color=PALETTE[1])
    axes[2].set_yscale("log")
    axes[2].invert_xaxis()
    axes[2].set_xlabel("training loss (decreasing →)")
    axes[2].set_title("η·λmax against loss")
    for ax in axes[1:]:
        ax.set_ylim(0.05, 8)
        _threshold(ax, 2.0, "2")
    fig.tight_layout()
    path = out / "p3_clean.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_p3_lrchange(sharp: pd.DataFrame, losses: pd.DataFrame, out: Path) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    runs = {
        "clean": ("η = 0.01 throughout", NEUTRAL),
        "halve": ("halved at update 750", PALETTE[0]),
        "double": ("doubled at update 750", PALETTE[1]),
    }
    for run, (label, color) in runs.items():
        s = _runs(sharp, run)
        loss = _runs(losses, run)
        if s.empty:
            continue
        ax0.plot(s["step"], s["lambda_max"], "-o", ms=2.2, color=color, label=label)
        ax1.plot(loss["step"], loss["train_loss"], color=color, lw=0.8, label=label)
    ax0.axhline(200, color=TEXT_SECONDARY, lw=0.8, ls="--")
    ax0.axhline(100, color=TEXT_SECONDARY, lw=0.8, ls=":")
    ax0.text(10, 200, "2/0.01 = 200", va="bottom", fontsize=6.5, color=TEXT_SECONDARY)
    ax0.text(10, 100, "2/0.02 = 100", va="bottom", fontsize=6.5, color=TEXT_SECONDARY)
    ax0.axhline(400, color=TEXT_SECONDARY, lw=0.8, ls="-.")
    ax0.text(10, 400, "2/0.005 = 400", va="bottom", fontsize=6.5, color=TEXT_SECONDARY)
    ax0.set_yscale("log")
    ax0.set_xlabel("update")
    ax0.set_ylabel("λmax")
    ax0.set_yticks([25, 50, 100, 200, 400], ["25", "50", "100", "200", "400"])
    ax0.set_title("Sharpness")
    ax0.axvline(750, color=NEUTRAL, lw=0.6)
    ax1.set_yscale("log")
    ax1.set_xlabel("update")
    ax1.set_ylabel("training loss")
    ax1.set_title("Training loss")
    ax1.axvline(750, color=NEUTRAL, lw=0.6)
    ax0.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    path = out / "p3_lrchange.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_p3_quiz(sharp: pd.DataFrame, losses: pd.DataFrame, out: Path) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    s = _runs(sharp, "n256_lr0.2")
    loss = _runs(losses, "n256_lr0.2")
    if not s.empty:
        below = loss[loss["train_loss"] < 1.0]["step"]
        ax0.plot(s["step"], s["eta_lambda"], "-o", ms=2.2, color=PALETTE[0])
        if not below.empty:
            first = below.iloc[0]
            ax0.axvline(first, color=NEUTRAL, lw=0.8, ls=":")
            ax0.text(first + 15, 9.3, "loss < 1", fontsize=6.5, color=TEXT_SECONDARY)
        ax0.axhspan(3, 6, color="#eeeeee", zorder=0)
    ax0.set_ylim(0, 10)
    ax0.text(250, 6.2, "option 3: [3, 6)", fontsize=6.5, color=TEXT_SECONDARY)
    ax0.set_xlabel("update")
    ax0.set_ylabel("η·λmax")
    ax0.set_title("Q5(a): N = 256, η = 0.2")
    _threshold(ax0, 2.0, "2")
    for run, label, color in (
        ("depth4", "depth 4", PALETTE[2]),
        ("clean", "depth 8", PALETTE[1]),
        ("depth16", "depth 16", PALETTE[6]),
    ):
        d = _runs(sharp, run)
        if d.empty:
            continue
        ax1.plot(d["step"], d["eta_lambda"], "-", color=color, label=label)
    ax1.set_ylim(0, 3.2)
    ax1.set_xlabel("update")
    ax1.set_ylabel("η·λmax")
    ax1.set_title("Q5(b): N = 32, η = 0.01, width 512")
    _threshold(ax1, 2.0, "2")
    ax1.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    path = out / "p3_quiz.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


MINIBATCH = {
    "minibatch": ("batch 64, LR .003", 64, PALETTE[0]),
    "minibatch_bs256": ("batch 256, LR .003", 256, PALETTE[1]),
    "minibatch_lr0.001": ("batch 64, LR .001", 64, PALETTE[2]),
}


def plot_p3_minibatch(sharp: pd.DataFrame, out: Path) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for run, (label, batch, color) in MINIBATCH.items():
        s = _runs(sharp, run).dropna(subset=["eta_lambda_pre"])
        if s.empty:
            continue
        tokens = s["step"] * batch * CONTEXT / 1e6
        keep = tokens > 7  # leave out warmup (about 6.2M tokens)
        ax0.plot(
            tokens[keep],
            s["eta_lambda_pre"][keep],
            "-o",
            ms=2.2,
            color=color,
            label=label,
        )
        ax1.plot(
            tokens[keep],
            s["lambda_max_pre"][keep],
            "-o",
            ms=2.2,
            color=color,
            label=label,
        )
    ax0.set_yscale("log")
    ax0.set_yticks([20, 30, 40, 60], ["20", "30", "40", "60"])
    ax0.minorticks_off()
    ax0.set_xlabel("training tokens (M)")
    ax0.set_ylabel("η·λmax(pre)")
    ax0.set_title("Preconditioned sharpness × LR")
    _threshold(ax0, 38.0, "38")
    ax1.set_yscale("log")
    ticks = [8e3, 1e4, 2e4, 4e4]
    ax1.set_yticks(ticks, [f"{t / 1e3:g}k" for t in ticks])
    ax1.minorticks_off()
    ax1.set_xlabel("training tokens (M)")
    ax1.set_ylabel("λmax(pre)")
    ax1.set_title("Preconditioned sharpness")
    ax0.legend(fontsize=6.5)
    fig.tight_layout()
    path = out / "p3_minibatch.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------- P4 ----------


def plot_p4_families(look: pd.DataFrame, out: Path) -> Path:
    look = look.sort_values("step")
    tokens = look["tokens"].clip(lower=1e5) / 1e6
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax0.plot(
        tokens,
        look["lambda_max"],
        "-o",
        color=TEXT,
        ms=3,
        markeredgecolor=TEXT,
        label="whole Hessian",
    )
    for family, color in FAMILY_COLORS.items():
        column = f"family_{family}"
        if column in look:
            ax0.plot(tokens, look[column], "-o", ms=2.5, color=color, label=family)
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xlabel("training tokens (M); step 0 drawn at 0.1M")
    ax0.set_ylabel("top eigenvalue")
    ax0.set_title("λmax of each family's block")
    ax0.legend(fontsize=6, ncols=2)
    ax1.plot(tokens, look["trH2_per_param_family"], "-o", color=PALETTE[0], ms=3)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("training tokens (M)")
    ax1.set_ylabel("tr(H²)/d")
    ax1.set_title("Mean squared eigenvalue")
    fig.tight_layout()
    path = out / "p4_families.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


SYMLOG_TICKS = {
    -6: "−100",
    -4: "−1",
    -2: "−0.01",
    0: "0",
    2: "0.01",
    4: "1",
    6: "100",
}


def plot_p4_density(density: pd.DataFrame, look: pd.DataFrame, out: Path) -> Path:
    """One panel per measured step; eigenvalues on the symlog axis of book_data.symlog."""
    grid = density.dropna(subset=["symlog_eigenvalue"])
    steps = sorted(grid["step"].unique())
    tokens = dict(zip(look["step"], look["tokens"]))
    fig, axes = plt.subplots(
        len(steps), 1, figsize=(7.2, 1.05 * len(steps) + 0.6), sharex=True
    )
    for i, (ax, step) in enumerate(zip(np.atleast_1d(axes), steps)):
        g = grid[grid["step"] == step]
        color = BLUE_RAMP(0.35 + 0.65 * i / max(1, len(steps) - 1))
        ax.fill_between(g["symlog_eigenvalue"], 1e-5, g["density"], color=color, lw=0)
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 30)
        ax.set_yticks([1e-3, 1e-1, 10])
        ax.text(
            0.01,
            0.85,
            f"{tokens.get(step, 0) / 1e6:.0f}M tokens (step {step})",
            transform=ax.transAxes,
            fontsize=7,
            va="top",
        )
        ax.axvline(0, color=NEUTRAL, lw=0.6)
        # Lanczos gives outliers tiny weight, so mark the measured extremes directly.
        row = look[look["step"] == step]
        if not row.empty:
            extremes = [row[f"top{k}"].iloc[0] for k in range(1, 6)]
            extremes.append(row["lambda_min"].iloc[0])
            ax.plot(
                symlog(np.asarray(extremes), linthresh=1e-3),
                np.full(len(extremes), 3e-4),
                "|",
                ms=8,
                mew=1.2,
                mec=TEXT,
                color=TEXT,
            )
    np.atleast_1d(axes)[0].plot(
        [],
        [],
        "|",
        color=TEXT,
        mec=TEXT,
        ms=8,
        mew=1.2,
        label="top 5 and bottom eigenvalue",
    )
    np.atleast_1d(axes)[0].legend(fontsize=6.5, loc="upper center")
    last = np.atleast_1d(axes)[-1]
    last.set_xticks(list(SYMLOG_TICKS), list(SYMLOG_TICKS.values()))
    last.set_xlim(-7.5, 7.5)
    last.set_xlabel("eigenvalue (symmetric log axis; linear within ±0.001)")
    fig.supylabel("density", fontsize=8)
    fig.tight_layout()
    path = out / "p4_density.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_p4_blocks(look: pd.DataFrame, layers: pd.DataFrame, out: Path) -> Path:
    look = look.sort_values("step")
    tokens = look["tokens"].clip(lower=1e5) / 1e6
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax0.plot(
        tokens,
        look["within_family"],
        "-o",
        ms=3,
        color=PALETTE[0],
        label="by family (6 blocks)",
    )
    ax0.plot(
        tokens,
        look["random_family"],
        ":",
        color=PALETTE[0],
        label="random, family sizes",
    )
    ax0.plot(
        tokens,
        look["within_layer"],
        "-o",
        ms=3,
        color=PALETTE[1],
        label="by layer (11 blocks)",
    )
    ax0.plot(
        tokens, look["random_layer"], ":", color=PALETTE[1], label="random, layer sizes"
    )
    ax0.set_xscale("log")
    ax0.set_ylim(0, 1.05)
    ax0.set_xlabel("training tokens (M); step 0 drawn at 0.1M")
    ax0.set_ylabel("share of ||H||²_F inside blocks")
    ax0.set_title("How block-diagonal is H?")
    ax0.legend(fontsize=6.5)
    order = ["embedding", *[f"L{i}" for i in range(8)], "final_norm", "head"]
    steps = sorted(layers["step"].unique())
    for i, step in enumerate(steps):
        g = layers[layers["step"] == step].set_index("block").reindex(order)
        per_param = g["row_energy"] / g["size"]
        color = BLUE_RAMP(0.3 + 0.7 * i / max(1, len(steps) - 1))
        ax1.plot(
            range(len(order)),
            per_param,
            "-o",
            ms=2.5,
            color=color,
            label=f"step {step}",
        )
    ax1.set_xticks(range(len(order)), ["E", *[str(i) for i in range(8)], "N", "H"])
    ax1.set_yscale("log")
    ax1.set_xlabel("block: E embedding, 0–7 layers, N final norm, H head")
    ax1.set_ylabel("||H rows of block||²_F / size")
    ax1.set_title("Curvature by depth")
    ax1.legend(fontsize=6, ncols=2)
    fig.tight_layout()
    path = out / "p4_blocks.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


ARMS = {
    "full": ("full update", NEUTRAL),
    "top": ("top-10 component only", PALETTE[1]),
    "removed": ("top-10 component removed", PALETTE[0]),
}


def plot_p4_subspace(sub: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for arm, (label, color) in ARMS.items():
        s = sub[(sub["arm"] == arm) & (sub["kind"] == "step")]
        r = sub[(sub["arm"] == arm) & (sub["kind"] == "refresh")]
        if s.empty:
            continue
        v = s.dropna(subset=["val_loss"])
        axes[0].plot(v["step"], v["val_loss"], "-o", ms=2.5, color=color, label=label)
        frac = s.set_index("step")["top_fraction"].rolling(10, min_periods=1).mean()
        axes[1].plot(frac.index, frac, color=color, label=label)
        axes[2].plot(r["step"], r["lambda_max"], "-o", ms=2.5, color=color, label=label)
        if arm == "full":
            axes[2].plot(
                r["step"],
                r["heavy_ball_threshold"],
                "--",
                color=TEXT_SECONDARY,
                label="2(1+β)/η",
            )
    axes[0].set_title("Validation loss")
    axes[1].set_title("Gradient share in top-10")
    axes[1].set_yscale("log")
    axes[2].set_title("λmax")
    axes[2].set_ylim(0, 5)
    for ax in axes:
        ax.set_xlabel("update")
    axes[0].legend(fontsize=6)
    axes[2].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    path = out / "p4_subspace.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_q7(sub: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.2, 2.5))
    s = sub[(sub["arm"] == "adamw-top") & (sub["kind"] == "step")].dropna(
        subset=["val_loss"]
    )
    start = sub[(sub["arm"] == "adamw-top") & (sub["kind"] == "start")]
    if not s.empty:
        steps = list(s["step"])
        values = list(s["val_loss"])
        if not start.empty:
            steps = [int(start["step"].iloc[0]), *steps]
            values = [float(start["val_loss"].iloc[0]), *values]
        ax.plot(steps, values, "-o", ms=3, color=PALETTE[1], label="AdamW, top-10 only")
    ax.set_xlabel("update")
    ax.set_ylabel("validation loss (64 rows)")
    ax.set_title("Q7: AdamW fed only the top subspace")
    fig.tight_layout()
    path = out / "q7_adam_top.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def sharp_columns(a3: Path) -> list[str]:
    path = a3 / "p3_sharpness.csv"
    return list(pd.read_csv(path, nrows=0).columns) if path.exists() else []


def make_figures(rundata: Path, out_dir: Path) -> list[Path]:
    apply_style()
    # Small markers on dense curves read better without the white edge.
    plt.rcParams["lines.markeredgewidth"] = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    a3 = rundata / "a3"
    paths = []
    if (a3 / "p3_sharpness.csv").exists():
        sharp = pd.read_csv(a3 / "p3_sharpness.csv")
        losses = pd.read_csv(a3 / "p3_losses.csv")
        paths += [
            plot_p3_clean(sharp, losses, out_dir),
            plot_p3_lrchange(sharp, losses, out_dir),
            plot_p3_quiz(sharp, losses, out_dir),
        ]
    if "eta_lambda_pre" in sharp_columns(a3):
        paths.append(plot_p3_minibatch(pd.read_csv(a3 / "p3_sharpness.csv"), out_dir))
    if (a3 / "p4_look.csv").exists():
        look = pd.read_csv(a3 / "p4_look.csv")
        paths += [
            plot_p4_families(look, out_dir),
            plot_p4_density(pd.read_csv(a3 / "p4_density.csv"), look, out_dir),
            plot_p4_blocks(look, pd.read_csv(a3 / "p4_layers.csv"), out_dir),
        ]
    if (a3 / "p4_subspace.csv").exists():
        sub = pd.read_csv(a3 / "p4_subspace.csv")
        paths += [plot_p4_subspace(sub, out_dir), plot_q7(sub, out_dir)]
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rundata", type=Path, default=BOOK_ROOT / "rundata")
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch06")
    args = parser.parse_args(argv)
    for path in make_figures(args.rundata, args.out):
        print(path)


if __name__ == "__main__":
    main()
