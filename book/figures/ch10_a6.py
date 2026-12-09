"""Chapter 10 figures for A6 P1(a), P2 and P4: regularization and fine-tuning.

Reads ``book/rundata/a6`` (course references summarized by
``experiments.a6_generalization.book_data`` and our own runs); run with
``uv run python -m book.figures.ch10_a6``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axis import Axis
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from book.tools.plotstyle import (
    BETTER,
    NEUTRAL,
    PALETTE,
    TEXT_SECONDARY,
    WORSE,
    apply_style,
)
from experiments.a6_generalization.analysis import (
    effective_samples,
    power_law,
    predict,
)
from experiments.a6_generalization.quadratic_fit import fit_quadratic

BOOK_ROOT = Path(__file__).resolve().parents[1]
INIT_LABELS = {
    "related": "Related DNA",
    "dclm": "DCLM text",
    "noise": "Nucleotide noise",
    "random": "Scratch",
}
INIT_COLORS = {
    "related": PALETTE[0],
    "dclm": PALETTE[1],
    "noise": PALETTE[2],
    "random": PALETTE[6],
}


def _plain_log_axis(axis: Axis, subs: tuple[float, ...] = (1.0, 2.0, 5.0)) -> None:
    axis.set_major_locator(LogLocator(subs=subs))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_formatter(NullFormatter())


def _save(fig: plt.Figure, out: Path, name: str) -> Path:
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_overfitting(data: Path, out: Path) -> Path:
    """WD 0.1 vs 3.2 over 32 epochs, and the best loss per epoch budget."""
    hist = pd.read_csv(data / "ref_wd_tuning_history.csv")
    epochs = pd.read_csv(data / "ref_epoch_scaling.csv").sort_values("epochs")
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.3))
    for wd, color in ((0.1, WORSE), (3.2, BETTER)):
        rows = hist[np.isclose(hist["wd"], wd)]
        left.plot(
            rows["epoch"], rows["validation_nll"], "o-", color=color, label=f"WD {wd:g}"
        )
    left.set_xlabel("Epochs over the 30k-sequence pool")
    left.set_ylabel("Validation NLL")
    left.set_title("Same LR 0.003, 32 epochs: only WD differs")
    left.legend()
    right.plot(
        epochs["epochs"], epochs["validation_nll"], "o-", color=PALETTE[0], zorder=3
    )
    for _, row in epochs.iterrows():
        right.annotate(
            f"WD {row['wd']:g}",
            (row["epochs"], row["validation_nll"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=7,
            color=TEXT_SECONDARY,
        )
    right.set_xscale("log", base=2)
    right.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    right.set_xticks(epochs["epochs"])
    right.set_ylim(1.261, 1.2705)
    right.set_xlabel("Training epochs (tuned LR and WD)")
    right.set_ylabel("Final validation NLL")
    right.set_title("Best loss for each training length (LR 0.003)")
    fig.tight_layout()
    return _save(fig, out, "overfitting.pdf")


def plot_parameter_scaling(data: Path, out: Path) -> Path:
    runs = pd.read_csv(data / "ref_parameter_scaling.csv").sort_values("parameters")
    fits = json.loads((data / "ref_parameter_fit.json").read_text())
    x = runs["parameters"].to_numpy(float)
    grid = np.geomspace(3e6, 2e8, 200)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.4), width_ratios=[1.3, 1])
    for key, fit in fits.items():
        if key == "all" or fit is None:
            continue
        left.plot(grid, predict(fit, grid), color=NEUTRAL, linewidth=0.6, alpha=0.6)
    main = fits["all"]
    left.plot(
        grid,
        predict(main, grid),
        "--",
        color=PALETTE[6],
        label=(
            f"fit: {main['offset']:.4f} + {main['amplitude']:.0f}"
            f"·N^-{main['exponent']:.2f}"
        ),
    )
    left.plot(x, runs["validation_nll"], "o", color=PALETTE[6], zorder=3)
    for _, row in runs.iterrows():
        left.annotate(
            f"d{int(row['depth'])}",
            (row["parameters"], row["validation_nll"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7,
            color=TEXT_SECONDARY,
        )
    left.axhline(main["offset"], color=PALETTE[6], linewidth=0.8, linestyle=":")
    left.plot([], [], color=NEUTRAL, linewidth=0.6, label="leave one size out")
    left.set_xscale("log")
    left.set_ylim(1.2535, 1.2715)
    left.set_xlabel("Parameters N")
    left.set_ylabel("Validation NLL")
    left.set_title("Tuned d4–d10 on the same 30k sequences")
    left.legend(loc="upper right")
    right.bar(
        [f"d{d}" for d in runs["depth"]],
        runs["epochs"],
        color=[PALETTE[0] if e == 32 else PALETTE[1] for e in runs["epochs"]],
    )
    for i, (_, row) in enumerate(runs.iterrows()):
        right.text(
            i,
            row["epochs"] + 0.6,
            f"WD {row['wd']:g}",
            ha="center",
            fontsize=7,
            color=TEXT_SECONDARY,
        )
    right.set_ylabel("Selected epochs")
    right.set_title("Selected epochs (labels: selected WD)")
    fig.tight_layout()
    return _save(fig, out, "param_scaling.pdf")


def plot_lr_wd(data: Path, out: Path) -> Path:
    grid = pd.read_csv(data / "ref_lr_wd_grid.csv")
    positive = grid[grid["wd"] > 0]
    fit = fit_quadratic(positive["lr"], positive["wd"], positive["validation_nll"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.4))
    lrs = np.sort(positive["lr"].unique())
    wds = np.sort(positive["wd"].unique())
    table = positive.pivot(index="wd", columns="lr", values="validation_nll")
    table = table.loc[wds, lrs].to_numpy()
    image = left.imshow(
        table, origin="lower", cmap="viridis_r", vmax=1.30, aspect="auto"
    )
    for i in range(len(wds)):
        for j in range(len(lrs)):
            value = table[i, j]
            left.text(
                j,
                i,
                f"{value:.4f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > 1.285 else "#191919",
            )
    best = np.unravel_index(np.argmin(table), table.shape)
    left.add_patch(
        plt.Rectangle(
            (best[1] - 0.5, best[0] - 0.5), 1, 1, fill=False, color=WORSE, linewidth=1.5
        )
    )
    fig.colorbar(image, ax=left, label="validation NLL")
    left.set_xticks(range(len(lrs)), [f"{v:g}" for v in lrs])
    left.set_yticks(range(len(wds)), [f"{v:g}" for v in wds])
    left.grid(False)
    left.set_xlabel("Peak LR η")
    left.set_ylabel("Weight decay λ")
    left.set_title(f"16-epoch grid (quadratic-fit RMSE {fit.rmse:.4f})", loc="left")
    for i, value in enumerate(sorted(positive["lr"].unique())):
        rows = positive[positive["lr"] == value].sort_values("wd")
        right.plot(
            rows["lr"] * rows["wd"],
            rows["validation_nll"],
            "o-",
            color=PALETTE[i],
            label=f"LR {value:g}",
        )
    zero = grid[grid["wd"] == 0]
    for i, (_, row) in enumerate(zero.sort_values("lr").iterrows()):
        right.axhline(
            row["validation_nll"], color=PALETTE[i], linewidth=0.7, linestyle=":"
        )
    right.set_xscale("log")
    right.set_ylim(1.255, 1.35)
    right.set_xlabel("LR × WD")
    right.set_ylabel("Validation NLL (16 epochs)")
    right.set_title("Loss against the product (dotted: WD 0)")
    right.legend()
    fig.tight_layout()
    return _save(fig, out, "lr_wd.pdf")


def plot_ensemble(data: Path, out: Path) -> Path:
    ens = json.loads((data / "ref_ensemble_fit.json").read_text())
    k = np.array(ens["k"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.3))
    left.plot(k, ens["mean"], "o", color=PALETTE[0], zorder=3, label="measured")
    grid = np.linspace(1, 12, 100)
    for name, style in (("K1-5", "--"), ("K2-5", ":")):
        fit = ens["fits"][name]
        left.plot(
            grid,
            predict(fit, grid),
            style,
            color=PALETTE[0] if name == "K1-5" else NEUTRAL,
            linewidth=1.1,
            label=(
                f"fit {name}: {fit['offset']:.4f} + {fit['amplitude']:.4f}"
                f"·K^-{fit['exponent']:.2f}"
            ),
        )
    left.axhline(
        ens["fits"]["K1-5"]["offset"], color=PALETTE[0], linewidth=0.6, linestyle=":"
    )
    left.set_xlabel("Ensemble members K")
    left.set_ylabel("Validation NLL")
    left.set_title("No-dropout d8 ensembles, seeds 42–46")
    left.legend(fontsize=6.8)
    path = data / "ensemble_dropout.csv"
    if path.is_file():
        rows = pd.read_csv(path)
        for (method, part), color in zip(rows.groupby("method"), (PALETTE[1], BETTER)):
            right.plot(
                part["k"], part["validation_nll"], "o-", color=color, label=method
            )
        right.set_xticks([1, 2, 3])
        right.legend()
    right.set_xlabel("Ensemble members K (seeds 42–44)")
    right.set_ylabel("Validation NLL")
    right.set_title("Dropout and ensembling together")
    fig.tight_layout()
    return _save(fig, out, "ensemble.pdf")


def _runs(data: Path) -> pd.DataFrame:
    return pd.read_csv(data / "runs.csv")


def plot_hyperball_dropout(data: Path, out: Path) -> Path:
    runs = _runs(data)
    wd = pd.read_csv(data / "ref_wd_tuning_history.csv")
    finals = wd.sort_values("epoch").groupby("wd")["validation_nll"].last()
    ens = json.loads((data / "ref_ensemble_fit.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.3))
    hb = runs[runs["optimizer"] == "hyperball"].sort_values("lr")
    left.plot(hb["lr"], hb["validation_nll"], "o-", color=PALETTE[1], label="Hyperball")
    for wd_value, color in ((0.1, WORSE), (3.2, BETTER)):
        left.axhline(
            finals[wd_value],
            color=color,
            linestyle="--",
            linewidth=1,
            label=f"AdamW LR 0.003, WD {wd_value:g}",
        )
    left.set_xscale("log")
    _plain_log_axis(left.xaxis)
    left.set_ylim(1.255, 1.30)
    left.set_xlabel("Hyperball LR (WD 0)")
    left.set_ylabel("Validation NLL")
    left.set_title("Hyperball vs AdamW, 32 epochs")
    left.legend()
    drop = runs[(runs["attention_dropout"] > 0) & (runs["seed"] == 42)]
    drop = drop.sort_values("attention_dropout")
    members = ens["mean"][0]
    seeds = runs[(runs["attention_dropout"] == 0.05)]
    right.axhline(members, color=NEUTRAL, linestyle="--", linewidth=1)
    right.text(
        0.255,
        members,
        "no dropout, mean of 5 seeds",
        ha="right",
        va="bottom",
        fontsize=7,
        color=TEXT_SECONDARY,
    )
    right.plot(
        [0.0, *drop["attention_dropout"]],
        [1.2627138, *drop["validation_nll"]],
        "o-",
        color=PALETTE[0],
        label="seed 42",
    )
    right.plot(
        seeds["attention_dropout"],
        seeds["validation_nll"],
        "x",
        color=PALETTE[0],
        markeredgecolor=PALETTE[0],
        label="p = 0.05, seeds 42–44",
    )
    right.set_xlabel("Attention dropout probability")
    right.set_ylabel("Validation NLL")
    right.set_title("Attention dropout, single model")
    right.legend()
    fig.tight_layout()
    return _save(fig, out, "hyperball_dropout.pdf")


def _ft(data: Path) -> pd.DataFrame:
    runs = _runs(data)
    return runs[runs["name"].str.startswith("ft-")].copy()


def finetune_best(data: Path) -> pd.DataFrame:
    """Best LR per (start, samples) at 16 passes with full fine-tuning."""
    ft = _ft(data)
    ft = ft[(ft["epochs"] == 16) & (ft["adaptation"] == "full") & (ft["wd"] == 3.2)]
    idx = ft.groupby(["initialization", "ntrain"])["validation_nll"].idxmin()
    return ft.loc[idx].sort_values(["initialization", "ntrain"])


def plot_finetune_scaling(data: Path, out: Path) -> Path:
    best = finetune_best(data)
    probes = json.loads((data / "probes.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.5))
    scratch = best[(best["initialization"] == "random") & (best["ntrain"] >= 1000)]
    fit = power_law(scratch["ntrain"], scratch["validation_nll"])
    grid = np.geomspace(20, 1e5, 200)
    left.plot(
        grid,
        predict(fit, grid),
        "--",
        color=INIT_COLORS["random"],
        linewidth=1,
        label=(
            f"scratch fit: {fit['offset']:.3f} + {fit['amplitude']:.2f}"
            f"·n^-{fit['exponent']:.2f}"
        ),
    )
    for init, label in INIT_LABELS.items():
        rows = best[best["initialization"] == init]
        left.plot(
            rows["ntrain"],
            rows["validation_nll"],
            "o-",
            color=INIT_COLORS[init],
            label=label,
        )
    for init in ("related", "noise"):
        value = probes[f"zero_shot_{init}"]
        left.axhline(value, color=INIT_COLORS[init], linestyle=":", linewidth=0.8)
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_ylim(1.24, 2.6)
    _plain_log_axis(left.yaxis, subs=(1.0, 1.25, 1.5, 2.0))
    left.set_xlabel("Fine-tuning sequences n (16 passes)")
    left.set_ylabel("Validation NLL")
    left.set_title("Loss vs target data (dotted: before fine-tuning)")
    left.legend(fontsize=6.8)
    for init in ("related", "noise", "dclm"):
        rows = best[(best["initialization"] == init) & (best["ntrain"] >= 1000)]
        eff = effective_samples(fit, rows["validation_nll"].to_numpy())
        finite = np.isfinite(eff)
        right.plot(
            rows["ntrain"][finite],
            eff[finite],
            "o-",
            color=INIT_COLORS[init],
            label=INIT_LABELS[init],
        )
        for n, e in zip(rows["ntrain"], eff):
            if not np.isfinite(e):
                right.annotate(
                    "∞",
                    (n, 3e5),
                    ha="center",
                    color=INIT_COLORS[init],
                    fontsize=9,
                )
    right.plot([1e3, 3e4], [1e3, 3e4], ":", color=NEUTRAL, linewidth=0.8)
    right.text(3e4, 3e4, " no transfer", fontsize=7, color=TEXT_SECONDARY)
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xlabel("Fine-tuning sequences n")
    right.set_ylabel("Scratch sequences for the same loss")
    right.set_title("Effective data from pretraining")
    right.legend()
    fig.tight_layout()
    return _save(fig, out, "ft_scaling.pdf")


def plot_finetune_passes(data: Path, out: Path) -> Path:
    ft = _ft(data)
    full = ft[(ft["ntrain"] == 30000) & (ft["adaptation"] == "full")]
    idx = full.groupby(["initialization", "epochs"])["validation_nll"].idxmin()
    best = full.loc[idx]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for init, label in INIT_LABELS.items():
        rows = best[best["initialization"] == init].sort_values("epochs")
        ax.plot(
            rows["epochs"],
            rows["validation_nll"],
            "o-",
            color=INIT_COLORS[init],
            label=label,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Passes over the 30k target sequences")
    ax.set_ylabel("Validation NLL")
    ax.set_title("Full fine-tuning on all 30k sequences")
    ax.legend()
    fig.tight_layout()
    return _save(fig, out, "ft_passes.pdf")


def plot_finetune_adapt(data: Path, out: Path) -> Path:
    ft = _ft(data)
    rel = ft[(ft["initialization"] == "related") & (ft["ntrain"] == 3000)]
    rel = rel[rel["epochs"] == 16]
    labels = {
        "full": "full, WD 3.2",
        "full-wd0": "full, WD 0",
        "toward_initialization": "decay toward init",
        "frozen_head": "frozen head",
        "frozen_body": "frozen body",
    }
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for i, (key, label) in enumerate(labels.items()):
        if key == "full-wd0":
            rows = rel[(rel["adaptation"] == "full") & (rel["wd"] == 0)]
        elif key == "full":
            rows = rel[(rel["adaptation"] == "full") & (rel["wd"] == 3.2)]
        else:
            rows = rel[rel["adaptation"] == key]
        for _, row in rows.sort_values("lr").iterrows():
            ax.plot(
                i,
                row["validation_nll"],
                "o",
                color=PALETTE[0] if row["lr"] <= 1e-5 else PALETTE[1],
            )
            ax.annotate(
                f"{row['lr']:g}",
                (i, row["validation_nll"]),
                textcoords="offset points",
                xytext=(6, -2),
                fontsize=6.5,
                color=TEXT_SECONDARY,
            )
    probes = json.loads((data / "probes.json").read_text())
    ax.axhline(probes["zero_shot_related"], color=NEUTRAL, linestyle=":")
    ax.text(
        len(labels) - 0.5,
        probes["zero_shot_related"],
        "before fine-tuning",
        ha="right",
        va="bottom",
        fontsize=7,
        color=TEXT_SECONDARY,
    )
    ax.set_xticks(range(len(labels)), list(labels.values()))
    ax.set_xlim(-0.5, len(labels) - 0.3)
    ax.set_ylabel("Validation NLL")
    ax.set_title("Related-DNA start, 3k sequences × 16 passes (labels: LR)")
    fig.tight_layout()
    return _save(fig, out, "ft_adapt.pdf")


def make_figures(data: Path, out: Path) -> list[Path]:
    apply_style()
    out.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_overfitting(data, out),
        plot_parameter_scaling(data, out),
        plot_lr_wd(data, out),
        plot_ensemble(data, out),
    ]
    if (data / "runs.csv").is_file():
        paths += [
            plot_hyperball_dropout(data, out),
            plot_finetune_scaling(data, out),
            plot_finetune_passes(data, out),
            plot_finetune_adapt(data, out),
        ]
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rundata", type=Path, default=BOOK_ROOT / "rundata" / "a6")
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch10")
    args = parser.parse_args(argv)
    for path in make_figures(args.rundata, args.out):
        print(path)


if __name__ == "__main__":
    main()
