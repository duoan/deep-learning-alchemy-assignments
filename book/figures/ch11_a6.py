"""Chapter 11 figures for A6 P1(b-d) and P3: architecture and sharpness.

Reads ``book/rundata/a6`` (course references summarized by
``experiments.a6_generalization.book_data`` and our own runs); run with
``uv run python -m book.figures.ch11_a6``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from book.tools.plotstyle import BETTER, NEUTRAL, PALETTE, WORSE, apply_style

BOOK_ROOT = Path(__file__).resolve().parents[1]
BASELINE_NLL = 1.262714


def _save(fig: plt.Figure, out: Path, name: str) -> Path:
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_schedules(data: Path, out: Path) -> Path:
    """Constant vs linear-decay LR across horizons, finals and histories."""
    finals = pd.read_csv(data / "ref_schedules.csv")
    hist = pd.read_csv(data / "ref_schedules_history.csv")
    colors = {"constant": PALETTE[1], "linear": PALETTE[0]}
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for schedule, color in colors.items():
        rows = finals[finals["schedule"] == schedule].sort_values("epochs")
        label = f"{schedule} LR"
        if schedule == "constant":
            label += f" (all {rows['lr'].iloc[0]:.2g})"
        left.plot(
            rows["epochs"], rows["validation_nll"], "o-", color=color, label=label
        )
        if schedule != "linear":
            continue
        for _, row in rows.iterrows():
            left.annotate(
                f"{row['lr']:.2g}",
                (row["epochs"], row["validation_nll"]),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=6.5,
                color=color,
            )
    left.set_xscale("log", base=2)
    left.set_xticks([16, 32, 64, 128, 256])
    left.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    left.set_ylim(1.258, 1.271)
    left.set_xlabel("Training horizon (epochs)")
    left.set_ylabel("Final validation NLL")
    left.set_title("Best run per horizon (labels: selected peak LR)")
    left.legend()
    lin = hist[hist["schedule"] == "linear"]
    for i, (epochs, rows) in enumerate(lin.groupby("epochs")):
        right.plot(
            rows["epoch"],
            rows["validation_nll"],
            color=plt.get_cmap("Blues")(0.35 + 0.15 * i),
            linewidth=1.2,
            label=f"linear, {epochs} ep",
        )
    const = hist[(hist["schedule"] == "constant") & (hist["epochs"] == 256)]
    right.plot(
        const["epoch"],
        const["validation_nll"],
        color=colors["constant"],
        linewidth=1.4,
        label="constant (one run)",
    )
    right.set_xscale("log", base=2)
    right.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    right.set_ylim(1.255, 1.31)
    right.set_xlabel("Epochs trained")
    right.set_ylabel("Validation NLL")
    right.set_title("Validation curves")
    right.legend(fontsize=6.8, ncol=2)
    fig.tight_layout()
    return _save(fig, out, "schedules.pdf")


def plot_batch(data: Path, out: Path) -> Path:
    """Loss and directional sharpness against batch size."""
    ref = pd.read_csv(data / "ref_batch_scaling.csv").sort_values("batch")
    probes_path = data / "probes.json"
    if probes_path.is_file():
        probes = json.loads(probes_path.read_text())
        base = ref["batch"] == 64
        ref.loc[base, "sharpness_0.05"] = probes["baseline_sharpness"][
            "max_loss_increase"
        ]
    hist = pd.read_csv(data / "ref_batch_history.csv")
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=(9.6, 3.2))
    cmap = plt.get_cmap("viridis")
    for i, (batch, rows) in enumerate(hist.groupby("batch")):
        left.plot(
            rows["epoch"],
            rows["validation_nll"],
            color=cmap(i / 4.5),
            label=f"B = {batch}",
        )
    left.set_ylim(1.255, 1.45)
    left.set_xlabel("Epochs")
    left.set_ylabel("Validation NLL")
    left.set_title("32 epochs, LR and WD ∝ √B")
    left.legend(fontsize=6.8)
    mid.plot(ref["batch"], ref["validation_nll"], "o-", color=PALETTE[0])
    mid.set_xscale("log", base=2)
    mid.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    mid.set_xticks(ref["batch"])
    mid.set_xlabel("Batch size B (sequences)")
    mid.set_ylabel("Final validation NLL")
    mid.set_title("Loss")
    for col, color, label in (
        ("sharpness_0.05", PALETTE[1], "radius 0.05"),
        ("sharpness_0.1", PALETTE[2], "radius 0.1"),
    ):
        rows = ref.dropna(subset=[col])
        right.plot(rows["batch"], rows[col], "o-", color=color, label=label)
    right.set_xscale("log", base=2)
    right.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    right.set_xticks(ref["batch"])
    right.set_xlabel("Batch size B (sequences)")
    right.set_ylabel("Loss increase along gradient")
    right.set_title("Directional sharpness")
    right.legend()
    fig.tight_layout()
    return _save(fig, out, "batch.pdf")


def _runs(data: Path) -> pd.DataFrame:
    return pd.read_csv(data / "runs.csv")


def plot_architecture(data: Path, out: Path) -> Path:
    """MoE and looped d8 against the dense baseline: curves and final loss."""
    runs = _runs(data)
    hist = pd.read_csv(data / "runs_history.csv")
    dense = pd.read_csv(data / "ref_wd_tuning_history.csv")
    dense = dense[np.isclose(dense["wd"], 3.2)]
    # Stored parameter counts from building each model with the A6 code.
    styles = {
        "moe": (PALETTE[1], "MoE", "4 experts top-1, 96.5M"),
        "loop": (PALETTE[2], "Loop", "1 core x 6, 11.4M"),
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.3))
    left.plot(
        dense["epoch"],
        dense["validation_nll"],
        "o-",
        color=NEUTRAL,
        label="Dense d8, 30.4M",
    )
    bars = [("Dense d8, LR 0.003", BASELINE_NLL, NEUTRAL)]
    for arch, (color, name, detail) in styles.items():
        rows = runs[runs["architecture"] == arch]
        if rows.empty:
            continue
        best = rows.loc[rows["validation_nll"].idxmin()]
        curve = hist[hist["name"] == best["name"]]
        left.plot(
            curve["epoch"],
            curve["validation_nll"],
            "s-",
            markersize=3,
            color=color,
            label=f"{name}, {detail}",
        )
        bars.append((f"{name}, LR {best['lr']:g}", best["validation_nll"], color))
    left.set_xlabel("Epochs")
    left.set_ylabel("Validation NLL")
    left.set_title("32 epochs on the 30k pool (WD 3.2)")
    left.legend()
    values = [b[1] for b in bars]
    right.barh([b[0] for b in bars], values, color=[b[2] for b in bars])
    for i, value in enumerate(values):
        right.text(value + 0.0005, i, f"{value:.4f}", va="center", fontsize=7)
    right.set_xlim(np.floor(min(values) * 100) / 100 - 0.01, max(values) + 0.01)
    right.invert_yaxis()
    right.set_xlabel("Final validation NLL")
    right.set_title("Final loss")
    fig.tight_layout()
    return _save(fig, out, "architecture.pdf")


def plot_sam(data: Path, out: Path) -> Path:
    """SAM against AdamW, then sharpness against loss for every 32-epoch model."""
    runs = _runs(data)
    probes = json.loads((data / "probes.json").read_text())
    base = probes["baseline_sharpness"]
    sam = runs[runs["optimizer"] == "sam"].iloc[0]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9.0, 3.4), gridspec_kw={"width_ratios": [1, 1.6]}
    )
    names = ["AdamW", "SAM ρ=0.05"]
    values = [base["max_loss_increase"], sam["sharpness_0p05"]]
    losses = [BASELINE_NLL, sam["validation_nll"]]
    left.bar(names, values, color=[BETTER, WORSE], width=0.6)
    for i, (value, loss) in enumerate(zip(values, losses, strict=True)):
        left.text(
            i, value + 0.002, f"{value:.3f}\nval {loss:.4f}", ha="center", fontsize=7
        )
    left.set_ylim(0, 0.13)
    left.set_ylabel("Loss increase, radius 0.05")
    left.set_title("Sharpness of the final d8")

    # Every 32-epoch model on the 30k pool whose sharpness we have.
    points = [("AdamW B64", base["max_loss_increase"], BASELINE_NLL, BETTER)]
    batch = pd.read_csv(data / "ref_batch_scaling.csv").dropna(
        subset=["sharpness_0.05"]
    )
    for _, row in batch.iterrows():
        points.append(
            (
                f"B{row['batch']:g}",
                row["sharpness_0.05"],
                row["validation_nll"],
                NEUTRAL,
            )
        )
    ours = runs[runs["initialization"].eq("random") & runs["ntrain"].eq(30000)]
    ours = ours[ours["epochs"].eq(32) & ours["sharpness_0p05"].notna()]
    labels = {
        "sam": ("SAM", WORSE),
        "hyperball": ("Hyperball LR {lr:g}", PALETTE[1]),
    }
    for _, row in ours.iterrows():
        if row["architecture"] != "dense":
            label, color = row["architecture"].replace("moe", "MoE"), PALETTE[2]
            label = label.replace("loop", "Loop")
        elif row["attention_dropout"] > 0:
            label, color = f"dropout {row['attention_dropout']:g}", PALETTE[3]
        elif row["optimizer"] in labels:
            label, color = labels[row["optimizer"]]
            label = label.format(lr=row["lr"])
        else:
            continue
        points.append((label, row["sharpness_0p05"], row["validation_nll"], color))
    top = 1.30
    # Label offsets (points) that keep the clustered labels apart.
    offsets = {
        "B16": (5, 2),
        "dropout 0.05": (6, -7),
        "AdamW B64": (-50, -3),
        "Loop": (4, 2),
    }
    for label, x, y, color in points:
        if y > top:
            # Off-scale models: a triangle on the top edge with the value.
            right.plot(x, top, "^", color=color, markeredgecolor=color, clip_on=False)
            right.annotate(
                f"{label}: {y:.3f}",
                (x, top),
                textcoords="offset points",
                xytext=(0, -12),
                ha="center",
                fontsize=7,
            )
            continue
        right.plot(x, y, "o", color=color, markeredgecolor=color)
        right.annotate(
            label,
            (x, y),
            textcoords="offset points",
            xytext=offsets.get(label, (4, 3)),
            fontsize=7,
        )
    right.set_ylim(1.255, top)
    right.set_xlim(0, 0.33)
    right.set_xlabel("Loss increase, radius 0.05")
    right.set_ylabel("Validation NLL")
    right.set_title("Sharpness vs. loss, all 32-epoch models")
    fig.tight_layout()
    return _save(fig, out, "sam.pdf")


def make_figures(data: Path, out: Path) -> list[Path]:
    apply_style()
    out.mkdir(parents=True, exist_ok=True)
    paths = [plot_schedules(data, out), plot_batch(data, out)]
    runs = data / "runs.csv"
    if runs.is_file():
        frame = _runs(data)
        if frame["architecture"].isin(["moe", "loop"]).any():
            paths.append(plot_architecture(data, out))
        if (frame["optimizer"] == "sam").any():
            paths.append(plot_sam(data, out))
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rundata", type=Path, default=BOOK_ROOT / "rundata" / "a6")
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch11")
    args = parser.parse_args(argv)
    for path in make_figures(args.rundata, args.out):
        print(path)


if __name__ == "__main__":
    main()
