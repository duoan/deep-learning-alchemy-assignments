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

BOOK_ROOT = Path(__file__).resolve().parents[1]
BASELINE_NLL = 1.262714


def _plain_log_axis(axis: Axis, subs: tuple[float, ...] = (1.0, 2.0, 5.0)) -> None:
    axis.set_major_locator(LogLocator(subs=subs))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_formatter(NullFormatter())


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
    """MoE and looped d8 against the dense baseline, across three LRs."""
    runs = _runs(data)
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    styles = {
        "moe": (PALETTE[1], "MoE (4 experts, top-1)"),
        "loop": (PALETTE[2], "Loop"),
    }
    for arch, (color, label) in styles.items():
        rows = runs[runs["architecture"] == arch].sort_values("lr")
        if rows.empty:
            continue
        ax.plot(rows["lr"], rows["validation_nll"], "o-", color=color, label=label)
    ax.axhline(BASELINE_NLL, color=NEUTRAL, linestyle="--", linewidth=1)
    ax.text(
        0.0105,
        BASELINE_NLL,
        "dense d8, LR 0.003",
        ha="right",
        va="bottom",
        fontsize=7,
        color=TEXT_SECONDARY,
    )
    ax.set_xscale("log")
    _plain_log_axis(ax.xaxis, subs=(1.0, 3.0))
    ax.set_xlabel("Peak LR (WD 3.2, 32 epochs)")
    ax.set_ylabel("Validation NLL")
    ax.set_title("Architecture changes in the repeated-data regime")
    ax.legend()
    fig.tight_layout()
    return _save(fig, out, "architecture.pdf")


def plot_sam(data: Path, out: Path) -> Path:
    """SAM and Hyperball runs against the AdamW baseline: loss and sharpness."""
    runs = _runs(data)
    probes = json.loads((data / "probes.json").read_text())
    sharp = probes["baseline_sharpness"]["max_loss_increase"]
    rows = [("AdamW", BASELINE_NLL, sharp, BETTER)]
    sam = runs[runs["optimizer"] == "sam"]
    for _, row in sam.iterrows():
        rows.append(("SAM ρ=0.05", row["validation_nll"], row["sharpness_0p05"], WORSE))
    hb = runs[runs["optimizer"] == "hyperball"]
    if not hb.empty:
        best = hb.loc[hb["validation_nll"].idxmin()]
        rows.append(
            (
                f"Hyperball LR {best['lr']:g}",
                best["validation_nll"],
                best["sharpness_0p05"],
                PALETTE[1],
            )
        )
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.0, 3.0))
    names = [r[0] for r in rows]
    colors = [r[3] for r in rows]
    left.bar(names, [r[1] for r in rows], color=colors)
    for i, r in enumerate(rows):
        left.text(i, r[1] + 0.0003, f"{r[1]:.4f}", ha="center", fontsize=7)
    low = min(r[1] for r in rows)
    left.set_ylim(np.floor(low * 200) / 200 - 0.005, max(r[1] for r in rows) + 0.003)
    left.set_ylabel("Validation NLL")
    left.set_title("Loss (d8, 32 epochs)")
    right.bar(names, [r[2] for r in rows], color=colors)
    right.set_ylabel("Loss increase, radius 0.05")
    right.set_title("Directional sharpness")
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
