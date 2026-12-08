"""Chapter 2 figures for A1 P2-P4: scaling ladders, seed variation, one-token edits.

Reads only ``book/rundata/a1``; run with
``uv run python -m book.figures.ch02_variation``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from book.tools.plotstyle import NEUTRAL, PALETTE, TEXT_SECONDARY, apply_style

BOOK_ROOT = Path(__file__).resolve().parents[1]
FIGURES = ["scaling_law.svg", "seed_variation.svg", "amplification.svg"]

# Recipe defaults that every P2-P4 run keeps unless its recipe changes them.
_FIXED = {
    "batch_size": 64,
    "weight_decay": 0.1,
    "warmup_percent": 0.01,
    "beta1": 0.9,
    "beta2": 0.95,
    "grad_norm": 1.0,
}
DEFAULT_SEED = 42
RECIPES = {
    "base": (0.003, "linear", 0.0),
    "constant": (0.003, "constant", 0.0),
    "dropout0.2": (0.003, "linear", 0.2),
    "lr0.03": (0.03, "linear", 0.0),
}
RECIPE_LABELS = {
    "base": "Baseline",
    "constant": "Constant LR",
    "dropout0.2": "dropout 0.2",
    "lr0.03": "LR 0.03",
}
# Measured d16 losses from the Quiz 1 answer slides (s.41); base is derived.
COURSE_D16 = {
    "base": 2.72783,
    "constant": 2.97011,
    "dropout0.2": 2.79431,
    "lr0.03": 2.86156,
}
SEED_GROUPS = {
    "init": "Init seed only",
    "data": "Data seed only",
    "hardware": "Hardware only",
    "all": "All sources",
    "control": "Deterministic control",
}


def ladder_params(depth: int) -> float:
    """Total parameters of the dX ladder (embeddings included, norms omitted).

    Non-embedding weights are 14.5 * depth * width**2 with width = 64 * depth;
    the untied input and output embeddings add 2 * 4096 * width.
    """
    width = 64 * depth
    return 14.5 * depth * width**2 + 2 * 4096 * width


def _power_law(n_millions: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a * n_millions**-b + c


def fit_scaling_law(params: np.ndarray, loss: np.ndarray) -> tuple[float, float, float]:
    """Fit loss = a * (N / 1e6) ** -b + c, the form used on the answer slides."""
    popt, _ = curve_fit(
        _power_law,
        np.asarray(params, dtype=float) / 1e6,
        np.asarray(loss, dtype=float),
        p0=(1.0, 0.3, 2.0),
        maxfev=20000,
        xtol=1e-14,
        ftol=1e-14,
    )
    a, b, c = (float(v) for v in popt)
    return a, b, c


def _keeps_fixed(row: pd.Series) -> bool:
    for key, value in _FIXED.items():
        cell = row[key]
        if key == "grad_norm" and (cell is None or pd.isna(cell)):
            return False
        if not math.isclose(float(cell), value):
            return False
    return True


def _seeds(row: pd.Series) -> tuple[int, int]:
    """Model and data seeds; a missing seed means the default."""

    def seed(key: str) -> int:
        value = row.get(key)
        return DEFAULT_SEED if value is None or pd.isna(value) else int(value)

    return seed("model_seed"), seed("data_seed")


def _flag(row: pd.Series, key: str) -> bool:
    value = row.get(key)
    return bool(value) and not pd.isna(value) and str(value) != "False"


def _no_extra(row: pd.Series) -> bool:
    """True when the run name carries no suffix beyond the parsed config."""
    value = row.get("extra")
    return value is None or pd.isna(value) or str(value) == ""


def _is_base_d8(row: pd.Series) -> bool:
    return (
        int(row["depth"]) == 8
        and math.isclose(float(row["learning_rate"]), 0.003)
        and row["lr_schedule"] == "linear"
        and math.isclose(float(row["dropout"]), 0.0)
    )


def recipe_of(row: pd.Series) -> str | None:
    """Which P2 recipe a run belongs to, or None for any other run."""
    if not _keeps_fixed(row) or _seeds(row) != (DEFAULT_SEED, DEFAULT_SEED):
        return None
    if not _no_extra(row):
        return None
    if _flag(row, "deterministic") or _flag(row, "perturb_one_token"):
        return None
    for name, (lr, schedule, dropout) in RECIPES.items():
        if (
            math.isclose(float(row["learning_rate"]), lr)
            and row["lr_schedule"] == schedule
            and math.isclose(float(row["dropout"]), dropout)
        ):
            return name
    return None


def seed_group(row: pd.Series) -> str | None:
    """Which P3 source-of-randomness group a run belongs to, or None."""
    name = str(row["run_name"])
    deterministic = _flag(row, "deterministic")
    if _flag(row, "perturb_one_token") or not _keeps_fixed(row):
        return None
    if not _is_base_d8(row):
        return None
    model_seed, data_seed = _seeds(row)
    if "deterministic-reference" in name:
        return "control"
    if "nondet-rep" in name:
        return "hardware"
    if not _no_extra(row):
        return None
    if deterministic and model_seed != DEFAULT_SEED and data_seed == DEFAULT_SEED:
        return "init"
    if deterministic and data_seed != DEFAULT_SEED and model_seed == DEFAULT_SEED:
        return "data"
    if not deterministic and model_seed == data_seed != DEFAULT_SEED:
        return "all"
    return None


def load_finished(rundata: Path) -> pd.DataFrame:
    runs = pd.read_csv(rundata / "runs.csv")
    finished = runs["finished"].astype(bool) & ~runs["diverged"].astype(bool)
    return runs[finished].copy()


def plot_scaling_law(runs: pd.DataFrame, out: Path) -> Path:
    ladder = runs.assign(recipe=runs.apply(recipe_of, axis=1)).dropna(subset=["recipe"])
    ladder = ladder[ladder["depth"].between(4, 9)]
    ladder = ladder.groupby(["recipe", "depth"], as_index=False)[
        "final_val_loss"
    ].mean()
    ladder["params"] = ladder["depth"].map(ladder_params)
    rows = []
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    grid = np.geomspace(ladder_params(4), ladder_params(16), 100)
    base = ladder[ladder["recipe"] == "base"].set_index("depth")["final_val_loss"]
    for color, name in zip(PALETTE, RECIPES):
        points = ladder[ladder["recipe"] == name].sort_values("depth")
        if len(points) < 4:
            continue
        a, b, c = fit_scaling_law(points["params"].to_numpy(), points["final_val_loss"])
        predicted = float(_power_law(np.array(ladder_params(16) / 1e6), a, b, c))
        rows.append(
            {
                "recipe": name,
                "a": a,
                "b": b,
                "c": c,
                "pred_d16": predicted,
                "course_d16": COURSE_D16[name],
            }
        )
        label = RECIPE_LABELS[name]
        left.plot(points["params"] / 1e6, points["final_val_loss"], "o", color=color)
        left.plot(
            grid / 1e6, _power_law(grid / 1e6, a, b, c), "--", color=color, label=label
        )
        left.plot(
            ladder_params(16) / 1e6,
            COURSE_D16[name],
            "*",
            markersize=11,
            color=color,
            markeredgecolor="black",
        )
        if name != "base":
            gap = points.set_index("depth")["final_val_loss"] - base
            right.plot(gap.index, gap.to_numpy(), "o-", color=color, label=label)
    pd.DataFrame(rows).to_csv(out / "scaling_fits.csv", index=False)
    left.set_xscale("log")
    left.set_xticks(
        [5, 10, 20, 50, 100, 250], labels=["5", "10", "20", "50", "100", "250"]
    )
    left.minorticks_off()
    left.set_xlabel("Parameters (millions)")
    left.set_ylabel("Final validation loss")
    left.set_title("d4–d9 fits extrapolated to d16 (★ = course d16)")
    left.legend(fontsize=7)
    right.axhline(0, color=NEUTRAL, lw=1)
    right.annotate(
        "Baseline",
        (9, 0),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        color=TEXT_SECONDARY,
        fontsize=8,
    )
    right.set_xlabel("Depth (dX)")
    right.set_ylabel("Loss minus baseline at same depth")
    right.set_title("Gap to baseline")
    right.legend(fontsize=7)
    path = out / "scaling_law.svg"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_seed_variation(runs: pd.DataFrame, out: Path) -> Path:
    grouped = runs.assign(group=runs.apply(seed_group, axis=1)).dropna(subset=["group"])
    stats = (
        grouped.groupby("group")["final_val_loss"]
        .agg(["count", "mean", "std"])
        .reindex(list(SEED_GROUPS))
        .dropna(subset=["count"])
    )
    stats.to_csv(out / "seed_stats.csv")
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    labels = []
    for row, key in enumerate(stats.index):
        values = grouped.loc[grouped["group"] == key, "final_val_loss"]
        color = PALETTE[list(SEED_GROUPS).index(key)]
        ax.plot(values, np.full(len(values), row), "o", color=color, markersize=7)
        sd = stats.loc[key, "std"]
        n = int(stats.loc[key, "count"])
        labels.append(f"{SEED_GROUPS[key]}\nn={n}, SD {sd:.4f}")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Final validation loss")
    ax.set_title("Run-to-run spread of the default d8 recipe")
    path = out / "seed_variation.svg"
    fig.savefig(path)
    plt.close(fig)
    return path


def _pair_curves(
    runs: pd.DataFrame, rundata: Path, reference: str, other: str
) -> pd.DataFrame:
    def curve(run_name: str) -> pd.DataFrame:
        run_id = runs.loc[runs["run_name"] == run_name, "run_id"].iloc[0]
        frame = pd.read_csv(rundata / "curves" / f"{run_id}.csv")
        return frame.dropna(subset=["train_loss"]).set_index("step")["train_loss"]

    joined = pd.concat([curve(reference), curve(other)], axis=1, join="inner")
    return (joined.iloc[:, 1] - joined.iloc[:, 0]).abs().rename("gap").reset_index()


def plot_amplification(runs: pd.DataFrame, rundata: Path, out: Path) -> Path:
    names = set(runs["run_name"])
    reference = next(n for n in names if n.endswith("tok614M-deterministic"))
    perturbed = next(n for n in names if n.endswith("deterministic-perturb1tok"))
    rerun = next(n for n in names if n.endswith("deterministic-rerun"))
    final = runs.set_index("run_name")["final_val_loss"]
    summary = pd.DataFrame(
        {
            "pair": ["one_token", "rerun"],
            "final_val_gap": [
                abs(final[perturbed] - final[reference]),
                abs(final[rerun] - final[reference]),
            ],
        }
    )
    summary.to_csv(out / "amplification_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    token_gap = _pair_curves(runs, rundata, reference, perturbed)
    rerun_gap = _pair_curves(runs, rundata, reference, rerun)
    positive = token_gap[token_gap["gap"] > 0]
    ax.plot(
        positive["step"],
        positive["gap"],
        color=PALETTE[0],
        lw=0.6,
        alpha=0.35,
        label="One token edited (every 10th step)",
    )
    median = positive["gap"].rolling(25, center=True, min_periods=5).median()
    ax.plot(positive["step"], median, color=PALETTE[0], label="Rolling median")
    rerun_zero = bool((rerun_gap["gap"] == 0).all())
    note = "Identical rerun: gap is exactly 0 at every step" if rerun_zero else ""
    ax.text(0.99, 0.04, note, transform=ax.transAxes, ha="right", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("|Δ train loss| vs reference")
    ax.set_title("Deterministic d8: one edited token out of 614M")
    ax.legend(loc="upper right")
    path = out / "amplification.svg"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_figures(rundata: Path, out_dir: Path) -> list[Path]:
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_finished(rundata)
    return [
        plot_scaling_law(runs, out_dir),
        plot_seed_variation(runs, out_dir),
        plot_amplification(runs, rundata, out_dir),
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rundata", type=Path, default=BOOK_ROOT / "rundata" / "a1")
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch02")
    args = parser.parse_args(argv)
    for path in make_figures(args.rundata, args.out):
        print(path)


if __name__ == "__main__":
    main()
