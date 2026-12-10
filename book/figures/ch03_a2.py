"""Chapter 3 figures for A2 P1-P3: LR transfer across budgets, LR x WD, batch size.

Reads ``book/rundata/a2`` (course-supplied sweeps and NQM simulations) and
``book/rundata/a1/runs.csv`` (our Modal runs); run with
``uv run python -m book.figures.ch03_a2``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axis import Axis
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    LogLocator,
    NullFormatter,
    NullLocator,
)

from book.figures.ch02_a1 import load_runs, vary
from book.tools.plotstyle import (
    BETTER,
    NEUTRAL,
    PALETTE,
    TEXT_SECONDARY,
    WORSE,
    apply_style,
)
from experiments.a2_hparam_scaling.p3_nqm import fit_power_law

BOOK_ROOT = Path(__file__).resolve().parents[1]
FIGURES = [
    "p1_lr_vs_budget.pdf",
    "p2_contours.pdf",
    "p2_product.pdf",
    "nqm_lr_vs_batch.pdf",
    "nqm_sigma.pdf",
    "nqm_momentum.pdf",
    "norm_equilibrium.pdf",
    "lm_batch.pdf",
]
SOURCE_BUDGETS = (153_600_000, 307_200_000, 614_400_000)
OPTIMIZER_LABELS = {"sgd": "SGD", "rmsprop": "RMSProp", "adam": "Adam"}
# Steps in a default 614.4M-token run at batch 64.
DEFAULT_STEPS = 9375


def _plain_log_axis(axis: Axis) -> None:
    """Label a log axis with plain numbers at 1-2-5 steps."""
    axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_formatter(NullFormatter())


BUDGETS = (
    153_600_000,
    307_200_000,
    614_400_000,
    1_228_800_000,
    1_843_200_000,
    2_457_600_000,
)


def _token_axis(axis: Axis) -> None:
    """Label a log token axis at the course budgets, in billions."""
    axis.set_major_locator(FixedLocator(BUDGETS))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1e9:.2f}B"))
    axis.set_minor_locator(NullLocator())


def fit_surface(lr: np.ndarray, wd: np.ndarray, loss: np.ndarray) -> np.ndarray:
    """Least-squares a + bx + cy + dx^2 + exy + fy^2 with x = log lr, y = log wd."""
    x, y = np.log(np.asarray(lr, float)), np.log(np.asarray(wd, float))
    design = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    coefs, *_ = np.linalg.lstsq(design, np.asarray(loss, float), rcond=None)
    return coefs


def surface_value(coefs: np.ndarray, lr: np.ndarray, wd: np.ndarray) -> np.ndarray:
    a, b, c, d, e, f = coefs
    x, y = np.log(lr), np.log(wd)
    return a + b * x + c * y + d * x * x + e * x * y + f * y * y


def surface_optimum(coefs: np.ndarray) -> tuple[float, float]:
    """Stationary point of the fitted surface, as (lr, wd)."""
    _, b, c, d, e, f = coefs
    x, y = np.linalg.solve(np.array([[2 * d, e], [e, 2 * f]]), -np.array([b, c]))
    return float(np.exp(x)), float(np.exp(y))


def _parabola_vertex(lrs: np.ndarray, losses: np.ndarray) -> tuple[float, float]:
    """Vertex of a parabola in log LR through the grid minimum and its neighbors."""
    i = int(np.clip(np.argmin(losses), 1, len(lrs) - 2))
    x = np.log(lrs[i - 1 : i + 2])
    a, b, c = np.polyfit(x, losses[i - 1 : i + 2], 2)
    if a <= 0:
        j = int(np.argmin(losses))
        return float(lrs[j]), float(losses[j])
    vertex = -b / (2 * a)
    return float(np.exp(vertex)), float(c - b * b / (4 * a))


def optimum_by_budget(points: pd.DataFrame) -> pd.DataFrame:
    """Best LR and loss per token budget from a parabola in log LR."""
    rows = []
    for tokens, group in points.groupby("tokens"):
        group = group.sort_values("learning_rate")
        lr, loss = _parabola_vertex(
            group["learning_rate"].to_numpy(float),
            group["final_val_loss"].to_numpy(float),
        )
        rows.append({"tokens": tokens, "best_lr": lr, "best_loss": loss})
    return pd.DataFrame(rows)


def load_course(rundata: Path) -> pd.DataFrame:
    return pd.read_csv(rundata / "a2" / "course" / "provided_sweeps.csv")


def _our_runs(rundata: Path) -> pd.DataFrame:
    runs = pd.read_csv(rundata / "a1" / "runs.csv")
    return runs[runs["finished"].astype(bool)].copy()


def plot_lr_vs_budget(course: pd.DataFrame, ours: pd.DataFrame, out: Path) -> Path:
    adamw = course[
        (course["optimizer"] == "adamw")
        & (course["lr_schedule"] == "linear")
        & np.isclose(course["weight_decay"], 0.1)
    ]
    series = {
        "AdamW": optimum_by_budget(adamw),
        "Hyperball": optimum_by_budget(course[course["optimizer"] == "adamh"]),
    }
    rows = []
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    grid = np.geomspace(1.2e8, 3.0e9, 50)
    for color, (name, optima) in zip(PALETTE, series.items()):
        source = optima[optima["tokens"].isin(SOURCE_BUDGETS)]
        c, p = fit_power_law(source["tokens"].to_numpy(), source["best_lr"].to_numpy())
        ax.plot(grid, c * grid**p, "--", color=color, linewidth=1.2)
        ax.plot(optima["tokens"], optima["best_lr"], "o", color=color, label=name)
        rows += [
            {"optimizer": name, "tokens": t, "best_lr": lr, "fit_lr": c * t**p}
            for t, lr in zip(optima["tokens"], optima["best_lr"])
        ]
    hyperball = ours[ours["run_name"].str.contains("hyperball", na=False)]
    if len(hyperball) >= 3:
        tokens = float(hyperball["train_tokens"].iloc[0])
        lr, _ = _parabola_vertex(
            hyperball.sort_values("learning_rate")["learning_rate"].to_numpy(float),
            hyperball.sort_values("learning_rate")["final_val_loss"].to_numpy(float),
        )
        ax.plot(
            tokens, lr, "*", markersize=12, color=PALETTE[1], label="Hyperball (ours)"
        )
        rows.append({"optimizer": "Hyperball (ours)", "tokens": tokens, "best_lr": lr})
    ax.axvspan(1.2e8, 7e8, color="#efefef", zorder=0)
    ax.set_xscale("log")
    _token_axis(ax.xaxis)
    ax.set_yscale("log")
    _plain_log_axis(ax.yaxis)
    ax.text(
        1.35e8,
        ax.get_ylim()[0],
        " fit range",
        va="bottom",
        color=TEXT_SECONDARY,
        fontsize=8,
    )
    ax.set_xlabel("Training tokens")
    ax.set_ylabel("Best learning rate")
    ax.set_title("Best LR vs budget, fitted on the shaded budgets")
    ax.legend(fontsize=8)
    pd.DataFrame(rows).to_csv(out / "p1_optima.csv", index=False)
    path = out / "p1_lr_vs_budget.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def _p2_grid(course: pd.DataFrame) -> pd.DataFrame:
    grid = course[
        course["parts"].str.contains("P2a")
        & (course["optimizer"] == "adamw")
        & (course["lr_schedule"] == "linear")
    ]
    return grid


def p2_optima(course: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tokens, group in _p2_grid(course).groupby("tokens"):
        coefs = fit_surface(
            group["learning_rate"].to_numpy(),
            group["weight_decay"].to_numpy(),
            group["final_val_loss"].to_numpy(),
        )
        lr, wd = surface_optimum(coefs)
        rows.append(
            {"tokens": tokens, "best_lr": lr, "best_wd": wd, "product": lr * wd}
        )
    return pd.DataFrame(rows)


def plot_p2_contours(course: pd.DataFrame, out: Path) -> Path:
    grid = _p2_grid(course)
    budgets = sorted(grid["tokens"].unique())
    fig, axes = plt.subplots(1, len(budgets), figsize=(10.5, 3.0))
    for ax, tokens in zip(axes, budgets):
        group = grid[grid["tokens"] == tokens]
        coefs = fit_surface(
            group["learning_rate"].to_numpy(),
            group["weight_decay"].to_numpy(),
            group["final_val_loss"].to_numpy(),
        )
        lr_axis = np.geomspace(
            group["learning_rate"].min(), group["learning_rate"].max(), 60
        )
        wd_axis = np.geomspace(
            group["weight_decay"].min(), group["weight_decay"].max(), 60
        )
        mesh_lr, mesh_wd = np.meshgrid(lr_axis, wd_axis)
        surface = surface_value(coefs, mesh_lr, mesh_wd)
        floor = float(surface.min())
        levels = floor + np.array([0.002, 0.005, 0.01, 0.02, 0.04, 0.08])
        contours = ax.contour(
            mesh_lr, mesh_wd, surface, levels=levels, colors=PALETTE[0], linewidths=0.8
        )
        ax.clabel(contours, fmt=lambda v: f"+{v - floor:.3f}", fontsize=6)
        ax.plot(group["learning_rate"], group["weight_decay"], ".", color=NEUTRAL)
        lr, wd = surface_optimum(coefs)
        ax.plot(lr, wd, "*", markersize=11, color=PALETTE[1])
        ax.plot(lr_axis, lr * wd / lr_axis, ":", color=PALETTE[1], linewidth=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _plain_log_axis(ax.xaxis)
        _plain_log_axis(ax.yaxis)
        ax.set_xlim(lr_axis[0], lr_axis[-1])
        ax.set_ylim(wd_axis[0], wd_axis[-1])
        ax.set_title(f"{tokens / 1e9:.3g}B tokens")
        ax.set_xlabel("Learning rate")
    axes[0].set_ylabel("Weight decay")
    path = out / "p2_contours.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_p2_product(course: pd.DataFrame, ours: pd.DataFrame, out: Path) -> Path:
    optima = p2_optima(course)
    tokens = optima["tokens"].to_numpy(float)
    rows = []
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.4), width_ratios=[1.2, 1])
    grid = np.geomspace(1.2e8, 3.0e9, 50)
    for color, column, label in [
        (PALETTE[0], "best_lr", "Best LR"),
        (PALETTE[2], "best_wd", "Best WD"),
        (PALETTE[1], "product", "Best LR × WD"),
    ]:
        values = optima[column].to_numpy(float)
        scale = 1 / values[0]
        c, p = fit_power_law(tokens, values)
        log_fit = np.log(c * tokens**p)
        residual = np.log(values) - log_fit
        r2 = 1 - residual.var() / np.log(values).var()
        left.plot(
            tokens, values * scale, "o", color=color, label=f"{label} (R² {r2:.2f})"
        )
        left.plot(grid, c * grid**p * scale, "--", color=color, linewidth=1)
        rows.append(
            {
                "quantity": column,
                "c": c,
                "p": p,
                "r2": r2,
                "pred_2.4576B": c * 2.4576e9**p,
            }
        )
    left.set_xscale("log")
    _token_axis(left.xaxis)
    left.set_yscale("log")
    _plain_log_axis(left.yaxis)
    left.set_xlabel("Training tokens")
    left.set_ylabel("Relative to the 153.6M optimum")
    left.set_title("Optima of the fitted LR × WD surfaces")
    left.legend(fontsize=7)
    pd.DataFrame(rows).to_csv(out / "p2_fits.csv", index=False)

    test = ours[np.isclose(ours["train_tokens"], 2_457_600_000)]
    test = test[~test["run_name"].str.contains("hyperball", na=False)]
    labels = {
        (0.003, 0.0927): "Predicted WD 0.093\n(LR 0.003)",
        (0.0015, 1.6): "Best 153.6M pair\n(LR 0.0015, WD 1.6)",
        (0.003, 0.2): "Best 614.4M pair\n(LR 0.003, WD 0.2)",
    }
    bars = []
    for (lr, wd), label in labels.items():
        match = test[
            np.isclose(test["learning_rate"], lr) & np.isclose(test["weight_decay"], wd)
        ]
        if len(match):
            bars.append((label, float(match["final_val_loss"].mean())))
    if bars:
        best = min(loss for _, loss in bars)
        names = [name for name, _ in bars]
        gaps = [loss - best for _, loss in bars]
        right.barh(names, gaps, color=[BETTER if g == 0 else WORSE for g in gaps])
        for y, (gap, (_, loss)) in enumerate(zip(gaps, bars)):
            note = f"{loss:.4f}" + (" (best)" if gap == 0 else "")
            right.annotate(
                note,
                (gap, y),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=7,
            )
        right.invert_yaxis()
        right.set_xlabel("Loss above the best of the three")
        right.set_title("Our runs at 2.4576B tokens")
    else:
        right.set_axis_off()
    path = out / "p2_product.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_nqm_lr_vs_batch(nqm: Path, out: Path) -> Path:
    sweeps = pd.read_csv(nqm / "batch_sweeps.csv")
    sweeps = sweeps[(sweeps["problem"] == "2d") & (sweeps["sigma"] == 1.0)]
    fits = pd.read_csv(nqm / "power_law_fits.csv")
    fits = fits[(fits["problem"] == "2d") & (fits["sigma"] == 1.0)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.4))
    grid = np.geomspace(1, 512, 50)
    for color, (name, label) in zip(PALETTE, OPTIMIZER_LABELS.items()):
        rows = sweeps[sweeps["optimizer"] == name]
        fit = fits[fits["optimizer"] == name].iloc[0]
        left.plot(
            rows["batch"],
            rows["best_lr"],
            "o-",
            color=color,
            label=f"{label} (p = {fit['p']:.2f})",
        )
        left.plot(grid, fit["c"] * grid ** fit["p"], "--", color=color, linewidth=1)
        right.plot(rows["batch"], rows["best_loss"], "o-", color=color, label=label)
    left.axvspan(1, 64, color="#efefef", zorder=0)
    left.axhline(0.2, color=NEUTRAL, linewidth=0.8, linestyle=":")
    left.text(
        1.1,
        0.2,
        "SGD stability limit 2/h_max",
        va="bottom",
        fontsize=7,
        color=TEXT_SECONDARY,
    )
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Batch size B")
    left.set_ylabel("Best learning rate")
    left.set_title("Best LR (fit on shaded B ≤ 64)")
    right.set_ylabel("Final loss after tuning LR")
    right.set_title("Best loss at a fixed 8192 examples")
    left.legend(fontsize=7)
    path = out / "nqm_lr_vs_batch.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_nqm_sigma(nqm: Path, out: Path) -> Path:
    fits = pd.read_csv(nqm / "power_law_fits.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2), sharey=True)
    for ax, (problem, title) in zip(
        axes, [("2d", "H = diag(1, 10)"), ("scalar", "Scalar, h = 1")]
    ):
        for color, (name, label) in zip(PALETTE, OPTIMIZER_LABELS.items()):
            rows = fits[
                (fits["problem"] == problem) & (fits["optimizer"] == name)
            ].sort_values("sigma")
            ax.plot(rows["sigma"], rows["p"], "o-", color=color, label=label)
        ax.axhline(1.0, color=NEUTRAL, linewidth=0.8, linestyle=":")
        ax.axhline(0.5, color=NEUTRAL, linewidth=0.8, linestyle=":")
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 300], labels=["1", "10", "100", "300"])
        ax.minorticks_off()
        ax.set_xlabel("Gradient noise scale σ")
        ax.set_title(title)
    axes[0].set_ylabel("Fitted exponent p in LR ∝ B^p")
    axes[0].legend(fontsize=7)
    path = out / "nqm_sigma.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_nqm_momentum(nqm: Path, out: Path) -> Path:
    table = pd.read_csv(nqm / "momentum.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2), sharey=True)
    for ax, batch in zip(axes, (16, 256)):
        rows = table[table["batch"] == batch]
        adam = rows[rows["optimizer"] == "adam"].sort_values("beta")
        base = float(adam.loc[adam["beta"] == 0.0, "best_loss"].item())
        ax.plot(
            adam["beta"],
            adam["best_loss"] / base,
            "o-",
            color=PALETTE[2],
            label="Adam, β₁",
        )
        sgd = rows[rows["optimizer"] == "sgd"].sort_values("beta")
        sgd_base = float(sgd.loc[sgd["beta"] == 0.0, "best_loss"].item())
        ax.plot(
            sgd["beta"],
            sgd["best_loss"] / sgd_base,
            "s--",
            color=PALETTE[0],
            label="SGD, momentum μ",
        )
        ax.axhline(1.0, color=NEUTRAL, linewidth=0.8)
        ax.set_yscale("log")
        _plain_log_axis(ax.yaxis)
        ax.set_xlabel("Momentum coefficient")
        ax.set_title(f"B = {batch}")
    axes[0].set_ylabel("Best loss ÷ best loss without momentum")
    axes[0].legend(fontsize=7)
    path = out / "nqm_momentum.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def _matrix_norm_curve(rundata: Path, run_id: str) -> pd.Series:
    rms = pd.read_csv(rundata / "a1" / "rms" / f"{run_id}.csv")
    matrices = rms[
        (rms["kind"] == "parameter") & rms["module"].str.contains("o_proj|down_proj")
    ]
    return matrices.groupby("step")["rms"].mean()


def plot_norm_equilibrium(rundata: Path, out: Path) -> Path:
    runs = vary(load_runs(rundata / "a1"), "learning_rate", "weight_decay")
    runs = runs[
        runs["learning_rate"].isin([0.001, 0.003, 0.009])
        & (runs["weight_decay"] > 0)
        & np.isclose(runs["train_tokens"], 614_400_000, rtol=1e-3)
    ]
    rows = []
    for _, run in runs.iterrows():
        curve = _matrix_norm_curve(rundata, str(run["run_id"]))
        lr, wd = float(run["learning_rate"]), float(run["weight_decay"])
        rows.append(
            {
                "learning_rate": lr,
                "weight_decay": wd,
                "sqrt_lr_over_wd": math.sqrt(lr / wd),
                # The squared norm relaxes toward equilibrium at rate 2*eta*lambda.
                "relaxation": 2 * lr * wd * DEFAULT_STEPS,
                "peak_rms": float(curve.max()),
                "peak_step": int(curve.index[int(np.argmax(curve.to_numpy()))]),
                "final_val_loss": float(run["final_val_loss"]),
                "run_id": run["run_id"],
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(out / "norm_equilibrium.csv", index=False)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.4))
    pairs = [(0.009, 0.3), (0.003, 0.1), (0.001, 0.03)]
    for color, (lr, wd) in zip(PALETTE, pairs):
        match = table[
            np.isclose(table["learning_rate"], lr)
            & np.isclose(table["weight_decay"], wd)
        ]
        if match.empty:
            continue
        curve = _matrix_norm_curve(rundata, str(match["run_id"].iloc[0]))
        left.plot(
            curve.index,
            curve.to_numpy(),
            color=color,
            label=f"LR {lr:g}, WD {wd:g} (2ηλT = {2 * lr * wd * DEFAULT_STEPS:.1f})",
        )
    left.set_xlabel("Step")
    left.set_ylabel("Weight RMS (o_proj, down_proj)")
    left.set_title("Same η/λ ≈ 0.03, different ηλ")
    left.legend(fontsize=7)
    shrinking = table["peak_step"] == 0
    settled = (table["relaxation"] >= 3) & ~shrinking
    growing = ~settled & ~shrinking
    slope = float(
        (table.loc[settled, "peak_rms"] * table.loc[settled, "sqrt_lr_over_wd"]).sum()
        / (table.loc[settled, "sqrt_lr_over_wd"] ** 2).sum()
    )
    x = np.linspace(0, table["sqrt_lr_over_wd"].max() * 1.05, 20)
    right.plot(x, slope * x, ":", color=NEUTRAL, linewidth=1)
    for mask, style, label in [
        (settled, {"color": PALETTE[0]}, "2ηλT ≥ 3: settled"),
        (
            growing,
            {
                "color": PALETTE[0],
                "markerfacecolor": "white",
                "markeredgecolor": PALETTE[0],
            },
            "2ηλT < 3: still growing",
        ),
        (
            shrinking,
            {"color": NEUTRAL, "marker": "x", "markeredgecolor": NEUTRAL},
            "Never above its initial norm",
        ),
    ]:
        right.plot(
            table.loc[mask, "sqrt_lr_over_wd"],
            table.loc[mask, "peak_rms"],
            **{"marker": "o", "linestyle": "none", **style},
            label=label,
        )
    right.set_xlabel("√(η / λ)")
    right.set_ylabel("Peak weight RMS")
    right.set_title("Peak norm tracks √(η/λ) once it settles")
    right.legend(fontsize=7)
    path = out / "norm_equilibrium.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


SOURCE_BATCHES = (8, 16, 32, 64)


def lm_batch_optima(runs: pd.DataFrame) -> pd.DataFrame:
    """Best LR (WD 0.1) and best WD (LR 0.003) per batch size at 614.4M tokens.

    A sweep whose optimum is not inside its grid (two points only, or a parabola
    vertex outside the sampled range) gets ``best_<free>`` NaN and
    ``bound_<free>`` set to the grid point with the lowest loss.
    """
    grid = vary(runs, "batch_size", "learning_rate", "weight_decay")
    grid = grid[np.isclose(grid["train_tokens"], 614_400_000, rtol=1e-3)]
    rows = []
    for batch, group in grid.groupby("batch_size"):
        row: dict[str, float] = {"batch": float(batch)}
        for free, fixed, value in [
            ("learning_rate", "weight_decay", 0.1),
            ("weight_decay", "learning_rate", 0.003),
        ]:
            sweep = group[np.isclose(group[fixed], value) & (group[free] > 0)]
            sweep = sweep.dropna(subset=["final_val_loss"]).sort_values(free)
            if len(sweep) < 2:
                continue
            values = sweep[free].to_numpy(float)
            losses = sweep["final_val_loss"].to_numpy(float)
            row[f"n_{free}"] = len(sweep)
            if len(sweep) >= 3:
                best, loss = _parabola_vertex(values, losses)
                if values[0] < best < values[-1]:
                    row[f"best_{free}"] = best
                    row[f"best_loss_{free}"] = loss
                    continue
            lowest = int(np.argmin(losses))
            row[f"best_{free}"] = np.nan
            row[f"bound_{free}"] = float(values[lowest])
            row[f"best_loss_{free}"] = float(losses[lowest])
        rows.append(row)
    return pd.DataFrame(rows)


def plot_lm_batch(runs: pd.DataFrame, out: Path) -> Path:
    optima = lm_batch_optima(runs)
    optima.to_csv(out / "lm_batch_optima.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    grid = np.geomspace(6, 300, 50)
    fits = []
    for ax, column, label, color in [
        (axes[0], "best_learning_rate", "Best LR (WD 0.1)", PALETTE[0]),
        (axes[1], "best_weight_decay", "Best WD (LR 0.003)", PALETTE[2]),
    ]:
        if column not in optima:
            ax.set_axis_off()
            continue
        known = optima.dropna(subset=[column])
        source = known[known["batch"].isin(SOURCE_BATCHES)]
        held_out = known[~known["batch"].isin(SOURCE_BATCHES)]
        if len(source) >= 2:
            c, p = fit_power_law(source["batch"].to_numpy(), source[column].to_numpy())
            ax.plot(
                grid,
                c * grid**p,
                "--",
                color=color,
                linewidth=1,
                label=f"Fit on B ≤ 64: ∝ B^{p:.2f}",
            )
            fits.append(
                {
                    "quantity": column,
                    "c": c,
                    "p": p,
                    **{f"pred_{int(b)}": c * b**p for b in (128, 256)},
                }
            )
        ax.plot(
            source["batch"], source[column], "o", color=color, label="Fitted batches"
        )
        if len(held_out):
            ax.plot(
                held_out["batch"],
                held_out[column],
                "o",
                markerfacecolor="white",
                markeredgecolor=color,
                color=color,
                label="Held-out batches",
            )
        bound_column = column.replace("best_", "bound_")
        if bound_column in optima:
            bounds = optima.dropna(subset=[bound_column])
            ax.plot(
                bounds["batch"],
                bounds[bound_column],
                "^",
                markerfacecolor="white",
                markeredgecolor=color,
                color=color,
                label="Best at grid edge (lower bound)",
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        _plain_log_axis(ax.yaxis)
        ax.set_xlabel("Batch size (sequences)")
        ax.set_title(label)
        ax.legend(fontsize=7)
    pd.DataFrame(fits).to_csv(out / "lm_batch_fits.csv", index=False)
    path = out / "lm_batch.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_figures(rundata: Path, out_dir: Path) -> list[Path]:
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    course = load_course(rundata)
    ours = _our_runs(rundata)
    nqm = rundata / "a2" / "nqm"
    return [
        plot_lr_vs_budget(course, ours, out_dir),
        plot_p2_contours(course, out_dir),
        plot_p2_product(course, ours, out_dir),
        plot_nqm_lr_vs_batch(nqm, out_dir),
        plot_nqm_sigma(nqm, out_dir),
        plot_nqm_momentum(nqm, out_dir),
        plot_norm_equilibrium(rundata, out_dir),
        plot_lm_batch(load_runs(rundata / "a1"), out_dir),
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rundata", type=Path, default=BOOK_ROOT / "rundata")
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch03")
    args = parser.parse_args(argv)
    for path in make_figures(args.rundata, args.out):
        print(path)


if __name__ == "__main__":
    main()
