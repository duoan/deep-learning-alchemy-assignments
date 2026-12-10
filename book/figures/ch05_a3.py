"""Chapter 5 figures for A3 P1 (mode connectivity) and P2 (river valley).

Reads ``book/rundata/a3`` (written by ``experiments.a3_optimization.book_data``);
run with ``uv run python -m book.figures.ch05_a3``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.image import AxesImage
from matplotlib.patches import Rectangle

from book.tools.plotstyle import (
    BETTER,
    NEUTRAL,
    PALETTE,
    TEXT,
    TEXT_SECONDARY,
    WORSE,
    apply_style,
)

BOOK_ROOT = Path(__file__).resolve().parents[1]
DIVERGING = LinearSegmentedColormap.from_list(
    "better_worse", [BETTER, "#f4f4f4", WORSE]
)
SCHEDULES = {
    "constant": ("constant", PALETTE[0]),
    "linear": ("linear", PALETTE[1]),
    "cosine": ("cosine", PALETTE[2]),
    "wsd0.2": ("WSD 20%", PALETTE[6]),
}
EVAL_TOKENS_PER_UPDATE = 64 * 1024


def load(rundata: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(rundata / "a3" / name)


# ---------- P1 ----------


def _grid(cells: pd.DataFrame, column: str) -> tuple[np.ndarray, list[int], list[int]]:
    xs = sorted(cells["x"].unique())
    ys = sorted(cells["y"].unique())
    table = cells.pivot(index="y", columns="x", values=column).reindex(
        index=ys, columns=xs
    )
    return table.to_numpy(float), xs, ys


def _heatmap(
    ax, values, xs, ys, *, cmap, norm=None, fmt="{:.2f}", mark=None
) -> AxesImage:
    image = ax.imshow(values, cmap=cmap, norm=norm, origin="lower", aspect="auto")
    ax.set_xticks(range(len(xs)), [str(x) for x in xs])
    ax.set_yticks(range(len(ys)), [str(y) for y in ys])
    ax.set_xlabel("shared prefix x (updates)")
    ax.set_ylabel("branch length y (updates)")
    ax.grid(False)
    for i in range(len(ys)):
        for j in range(len(xs)):
            v = values[i, j]
            if np.isnan(v):
                continue
            r, g, b, _ = image.cmap(image.norm(v))
            dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.5
            ax.text(
                j,
                i,
                fmt.format(v),
                ha="center",
                va="center",
                fontsize=6.3,
                color="white" if dark else TEXT,
            )
            if mark is not None and mark[i, j]:
                ax.add_patch(
                    Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.6, ec=TEXT)
                )
    return image


def plot_p1_grid(cells: pd.DataFrame, out: Path) -> Path:
    cells = cells[np.isclose(cells["learning_rate"], 0.003)].copy()
    cells["end_mean"] = (cells["loss_a"] + cells["loss_b"]) / 2
    cells["ens_gap"] = cells["ensemble"] - cells["best"]
    cells["avg_gap"] = cells["average"] - cells["best"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    end, xs, ys = _grid(cells, "end_mean")
    image = _heatmap(axes[0, 0], end, xs, ys, cmap="Blues")
    fig.colorbar(image, ax=axes[0, 0], shrink=0.85)
    axes[0, 0].set_title("Mean endpoint loss")
    norm = SymLogNorm(linthresh=0.01, vmin=-3, vmax=3, base=10)
    for ax, column, title in (
        (axes[0, 1], "ens_gap", "Ensemble minus best endpoint"),
        (axes[1, 0], "avg_gap", "Weight average minus best endpoint"),
        (axes[1, 1], "barrier", "Barrier B (boxed: B <= 0.01)"),
    ):
        values, _, _ = _grid(cells, column)
        mark = values <= 0.01 if column == "barrier" else None
        image = _heatmap(
            ax, values, xs, ys, cmap=DIVERGING, norm=norm, fmt="{:+.2f}", mark=mark
        )
        ax.set_title(title)
        bar = fig.colorbar(image, ax=ax, shrink=0.85)
        bar.set_ticks([-1, -0.1, -0.01, 0, 0.01, 0.1, 1])
        bar.set_ticklabels(["-1", "-0.1", "-0.01", "0", "0.01", "0.1", "1"])
    fig.tight_layout()
    path = out / "p1_grid.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


P1_CELLS = ((0, 25), (0, 500), (100, 50), (100, 500), (1000, 500))


def plot_p1_interp(cells: pd.DataFrame, out: Path) -> Path:
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    cols = [f"interp_{a:g}" for a in alphas]
    fig, axes = plt.subplots(1, len(P1_CELLS), figsize=(7.2, 2.2))
    for ax, (x, y) in zip(axes, P1_CELLS):
        for lr, color, marker in ((0.003, PALETTE[0], "o"), (0.01, PALETTE[1], "s")):
            row = cells[
                np.isclose(cells["learning_rate"], lr)
                & (cells["x"] == x)
                & (cells["y"] == y)
            ]
            if row.empty:
                continue
            r = row.iloc[0]
            ax.plot(
                alphas,
                r[cols].to_numpy(float),
                "-",
                marker=marker,
                color=color,
                ms=3.5,
                label=f"LR {lr:g}",
            )
            ax.plot(
                [0.5],
                [r["ensemble"]],
                marker="*",
                ms=8,
                color=color,
                ls="none",
                markeredgecolor=color,
                label=f"ensemble, LR {lr:g}",
            )
        ax.set_title(f"x = {x}, y = {y}", fontsize=8)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel("α")
    axes[0].set_ylabel("validation loss")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncols=4, bbox_to_anchor=(0.5, -0.08)
    )
    fig.tight_layout()
    path = out / "p1_interp.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_p1_lr(cells: pd.DataFrame, out: Path) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for lr, color in ((0.003, PALETTE[0]), (0.01, PALETTE[1])):
        for x, style in ((100, "-"), (250, "--")):
            sub = cells[
                np.isclose(cells["learning_rate"], lr) & (cells["x"] == x)
            ].sort_values("y")
            if sub.empty:
                continue
            label = f"LR {lr:g}, x = {x}"
            ax0.plot(
                sub["y"],
                sub["average"] - sub["best"],
                style,
                marker="o",
                ms=3,
                color=color,
                label=label,
            )
            ax1.plot(
                sub["y"],
                sub["ensemble"] - sub["best"],
                style,
                marker="o",
                ms=3,
                color=color,
                label=label,
            )
    for ax in (ax0, ax1):
        ax.axhline(0, color=NEUTRAL, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([25, 50, 100, 250, 500], ["25", "50", "100", "250", "500"])
        ax.set_xlabel("branch length y (updates)")
    ax0.axhspan(-0.01, 0.01, color="#eeeeee", zorder=0)
    ax0.set_yscale("symlog", linthresh=0.01)
    ax0.set_ylabel("weight average minus best")
    ax0.set_title("Weight average")
    ax1.set_ylabel("ensemble minus best")
    ax1.set_title("Ensemble")
    ax0.legend(fontsize=6.5)
    fig.tight_layout()
    path = out / "p1_lr.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------- P2 ----------


def _evals(curves: pd.DataFrame, run: str) -> pd.DataFrame:
    sub = curves[(curves["run"] == run) & (curves["kind"] == "eval")]
    return sub.set_index("update").sort_index()


def _train(curves: pd.DataFrame, run: str) -> pd.DataFrame:
    sub = curves[(curves["run"] == run) & (curves["kind"] == "train")]
    return sub.set_index("update").sort_index()


def plot_p2_schedules(curves: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for run, (label, color) in SCHEDULES.items():
        train = _train(curves, run)
        evals = _evals(curves, run)
        if evals.empty:
            continue
        axes[0].plot(
            train.index, train["learning_rate"] * 1e3, color=color, label=label
        )
        axes[1].plot(train.index, train["train_loss"], color=color, lw=0.9, label=label)
        axes[2].plot(evals.index, evals["val_loss"], color=color, label=label)
    axes[0].set_ylabel("learning rate (×10⁻³)")
    axes[0].set_title("Learning rate")
    axes[1].set_ylim(2.85, 3.6)
    axes[1].set_title("Training loss (25-update means)")
    axes[2].set_ylim(2.9, 3.4)
    axes[2].set_title("Validation loss")
    for ax in axes:
        ax.set_xlabel("update")
    axes[0].legend()
    fig.tight_layout()
    path = out / "p2_schedules.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_p2_ema(curves: pd.DataFrame, reference: str, out: Path) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ref = _evals(curves, reference)["val_loss"]
    for run, (label, color) in SCHEDULES.items():
        evals = _evals(curves, run)
        if evals.empty:
            continue
        ax0.plot(
            evals.index, evals["val_loss"], color=color, lw=1, label=f"{label}, raw"
        )
        ax0.plot(
            evals.index,
            evals["val_ema0.999_loss"],
            color=color,
            lw=1.4,
            ls="--",
            label=f"{label}, EMA .999",
        )
        raw = evals["val_loss"] - ref.reindex(evals.index)
        ema = evals["val_ema0.999_loss"] - ref.reindex(evals.index)
        ax1.plot(evals.index, raw, color=color, lw=1)
        ax1.plot(evals.index, ema, color=color, lw=1.4, ls="--")
    ax0.set_ylim(2.9, 3.35)
    ax0.set_title("Raw (solid) and EMA .999 (dashed)")
    ax0.set_ylabel("validation loss")
    ax1.axhline(0, color=NEUTRAL, lw=0.8)
    ax1.set_ylim(-0.12, 0.25)
    ax1.set_title(f"Regret against the raw {SCHEDULES[reference][0]} run")
    ax1.set_ylabel("loss minus reference")
    for ax in (ax0, ax1):
        ax.set_xlabel("update")
        ax.set_xlim(500, 9400)
    ax0.legend(fontsize=6, ncols=2, loc="upper right")
    fig.tight_layout()
    path = out / "p2_ema.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


DIPS = {
    "dip_deep": ("deep, short dip (40–50%, floor 0.1×)", PALETTE[0]),
    "dip_shallow": ("shallow, long dip (35–55%, floor 0.55×)", PALETTE[1]),
}


def plot_p2_dips(curves: pd.DataFrame, out: Path) -> Path:
    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(7.2, 3.9), height_ratios=[1, 1.8], sharex=True
    )
    control = _evals(curves, "wsd0.2")["val_loss"]
    ctrl_train = _train(curves, "wsd0.2")
    ax0.plot(
        ctrl_train.index,
        ctrl_train["learning_rate"] * 1e3,
        color=NEUTRAL,
        label="control (WSD 20%)",
    )
    for run, (label, color) in DIPS.items():
        train = _train(curves, run)
        evals = _evals(curves, run)
        if evals.empty:
            continue
        ax0.plot(train.index, train["learning_rate"] * 1e3, color=color, label=label)
        r = evals["val_loss"] - control.reindex(evals.index)
        ax1.plot(r.index, r, color=color, label=label)
    ax0.set_ylabel("LR (×10⁻³)")
    ax0.legend(fontsize=6.5, loc="lower left")
    ax1.axhline(0, color=NEUTRAL, lw=0.8)
    ax1.axvspan(7500, 9375, color="#f0f0f0", zorder=0)
    ax1.text(
        8440, -0.1, "final cooldown", ha="center", fontsize=7, color=TEXT_SECONDARY
    )
    ax1.set_ylabel("regret vs control")
    ax1.set_xlabel("update")
    fig.tight_layout()
    path = out / "p2_dips.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


HORIZON = {
    "invsqrt": ("inverse square root", PALETTE[2]),
    "sgdr": ("SGDR, 2,000-update cycles", PALETTE[4]),
    "constant": ("constant", PALETTE[0]),
}
BUDGETS = {"linear_25pct": 2343, "linear_50pct": 4687, "linear": 9375}


def budget_table(curves: pd.DataFrame) -> pd.DataFrame:
    """Validation loss of each horizon-free run at the three budgets vs the tuned linear run."""
    rows = []
    for tuned, updates in BUDGETS.items():
        best = _evals(curves, tuned)["val_loss"]
        if best.empty:
            continue
        ref = float(best.iloc[-1])
        for run in HORIZON:
            evals = _evals(curves, run)["val_loss"]
            if evals.empty:
                continue
            value = float(
                np.interp(updates, evals.index.to_numpy(float), evals.to_numpy(float))
            )
            rows.append(
                {
                    "budget": updates,
                    "run": run,
                    "loss": value,
                    "tuned": ref,
                    "regret": value - ref,
                }
            )
    return pd.DataFrame(rows)


def plot_p2_horizon(curves: pd.DataFrame, out: Path) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.8), width_ratios=[1.4, 1])
    for run, (label, color) in HORIZON.items():
        evals = _evals(curves, run)
        train = _train(curves, run)
        if evals.empty:
            continue
        ax0.plot(evals.index, evals["val_loss"], color=color, label=label)
        ax1.plot(train.index, train["learning_rate"] * 1e3, color=color, label=label)
    for tuned, updates in BUDGETS.items():
        evals = _evals(curves, tuned)
        if evals.empty:
            continue
        ax0.plot(evals.index, evals["val_loss"], color=TEXT_SECONDARY, lw=0.8, ls=":")
        ax0.plot(
            [updates],
            [evals["val_loss"].iloc[-1]],
            "o",
            color=TEXT,
            ms=4,
            markeredgecolor=TEXT,
        )
    ax0.plot(
        [],
        [],
        "o:",
        color=TEXT,
        ms=4,
        markeredgecolor=TEXT,
        lw=0.8,
        label="linear decay tuned to 25/50/100% budget",
    )
    ax0.set_ylim(2.9, 3.4)
    ax0.set_xlabel("update")
    ax0.set_ylabel("validation loss")
    ax0.set_title("Validation loss")
    ax0.legend(fontsize=6.5)
    ax1.set_xlabel("update")
    ax1.set_ylabel("LR (×10⁻³)")
    ax1.set_title("Learning rate")
    fig.tight_layout()
    path = out / "p2_horizon.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_q3(curves: pd.DataFrame, finals: pd.DataFrame, out: Path) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    lrs = {"constant_lr0.0015": 0.0015, "constant": 0.003, "constant_lr0.006": 0.006}
    rows = finals.set_index("run")
    present = [r for r in lrs if r in rows.index]
    x = [lrs[r] for r in present]
    ax0.plot(
        x,
        rows.loc[present, "final_val_loss"],
        "o--",
        color=NEUTRAL,
        markeredgecolor=NEUTRAL,
        label="raw weights",
    )
    ax0.plot(
        x,
        rows.loc[present, "final_val_ema0.999_loss"],
        "o-",
        color=PALETTE[0],
        label="EMA .999",
    )
    ax0.set_xscale("log")
    ax0.set_xticks(x, [f"{v:g}" for v in x])
    ax0.minorticks_off()
    ax0.set_xlabel("peak LR (constant after warmup)")
    ax0.set_ylabel("final validation loss")
    ax0.set_title("Q3(a): constant LR plus EMA")
    ax0.legend()
    evals = _evals(curves, "wsd0.5")
    if not evals.empty:
        delta = evals["val_ema0.999_loss"] - evals["val_loss"]
        ax1.plot(delta.index, delta, color=PALETTE[0])
        ax1.axhline(0, color=NEUTRAL, lw=0.8)
        ax1.axvspan(4688, 9375, color="#f0f0f0", zorder=0)
        ax1.text(4800, 0.02, "cooldown", fontsize=7, color=TEXT_SECONDARY)
        ax1.set_ylim(-0.12, 0.03)
        ax1.set_xlabel("update")
        ax1.set_ylabel("EMA minus raw")
        ax1.set_title("Q3(b): WSD 50%, EMA .999")
    fig.tight_layout()
    path = out / "q3_ema.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_figures(rundata: Path, out_dir: Path) -> list[Path]:
    apply_style()
    # Small markers on dense curves read better without the white edge.
    plt.rcParams["lines.markeredgewidth"] = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    cells_path = rundata / "a3" / "p1_cells.csv"
    if cells_path.exists():
        cells = pd.read_csv(cells_path)
        paths += [
            plot_p1_grid(cells, out_dir),
            plot_p1_interp(cells, out_dir),
            plot_p1_lr(cells, out_dir),
        ]
    curves_path = rundata / "a3" / "p2_curves.csv"
    if curves_path.exists():
        curves = pd.read_csv(curves_path)
        finals = load(rundata, "p2_finals.csv")
        paths += [
            plot_p2_schedules(curves, out_dir),
            plot_p2_ema(curves, "linear", out_dir),
            plot_p2_dips(curves, out_dir),
            plot_p2_horizon(curves, out_dir),
            plot_q3(curves, finals, out_dir),
        ]
        budget_table(curves).round(4).to_csv(out_dir / "p2_budgets.csv", index=False)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rundata", type=Path, default=BOOK_ROOT / "rundata")
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch05")
    args = parser.parse_args(argv)
    for path in make_figures(args.rundata, args.out):
        print(path)


if __name__ == "__main__":
    main()
