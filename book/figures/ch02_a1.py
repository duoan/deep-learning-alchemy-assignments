"""Figures for Chapter 2 (Lecture 02, Assignment 1) from our d8 runs.

Reads only ``book/rundata/a1``; run with ``uv run python -m book.figures.ch02_a1``.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from book.tools.plotstyle import DIVERGED_COLOR, PALETTE, apply_style

BOOK_ROOT = Path(__file__).resolve().parents[1]
FIGURES = [
    "lr_sweep.png",
    "lr_bs_heatmap.png",
    "wd_sweep.png",
    "warmup_sweep.png",
    "betas_clip.png",
    "curve_anatomy.png",
    "rms_depth.png",
    "lr_wd_product.png",
    "jitter_vs_batch.png",
]
# Recipe defaults of the course's d8 run (A1 handout).
DEFAULTS = {
    "batch_size": 64,
    "weight_decay": 0.1,
    "warmup_percent": 0.01,
    "lr_schedule": "linear",
    "beta1": 0.9,
    "beta2": 0.95,
    "grad_norm": 1.0,
    "dropout": 0.0,
}
# P3/P4 seed and determinism experiments are not part of the P1 sweeps.
_NOT_SWEEP = re.compile(r"-(ds|ms)\d|deterministic|perturb|nondet")
SCHEDULE_LABELS = {
    "linear": "线性衰减",
    "cos": "余弦",
    "constant": "常数",
    "wsd0.2": "WSD（最后 20% 衰减）",
}


def load_runs(rundata: Path) -> pd.DataFrame:
    runs = pd.read_csv(rundata / "runs.csv")
    runs["diverged"] = runs["diverged"].astype(bool)
    # Aborted launch attempts never finished and never diverged; drop them.
    completed = runs["finished"].astype(bool) | runs["diverged"]
    sweep = (
        completed
        & (runs["depth"] == 8)
        & ~runs["run_name"].map(lambda n: bool(_NOT_SWEEP.search(n)))
    )
    sweep &= runs["extra"].isna() | (runs["extra"] == "")
    return runs[sweep].copy()


def vary(runs: pd.DataFrame, *free: str) -> pd.DataFrame:
    """Runs that keep every default except the ``free`` fields."""
    mask = pd.Series(True, index=runs.index)
    for key, value in DEFAULTS.items():
        if key in free:
            continue
        column = runs[key]
        if key == "grad_norm":
            mask &= column.fillna(-1) == value
        elif isinstance(value, str):
            mask &= column == value
        else:
            mask &= np.isclose(column.astype(float), value)
    return runs[mask]


def _loss_ceiling(points: pd.DataFrame) -> float:
    finite = points["final_val_loss"].dropna()
    return float(finite.max() + 0.15 * (finite.max() - finite.min() + 0.05))


def plot_lr_sweep(runs: pd.DataFrame, out: Path) -> Path:
    points = vary(runs, "learning_rate").sort_values("learning_rate")
    points[
        ["run_id", "run_name", "learning_rate", "final_val_loss", "diverged"]
    ].to_csv(out / "lr_sweep_points.csv", index=False)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ok = points[~points["diverged"]]
    ax.plot(ok["learning_rate"], ok["final_val_loss"], "o-", color=PALETTE[0])
    for _, row in ok.iterrows():
        ax.annotate(
            f"{row['final_val_loss']:.3f}",
            (row["learning_rate"], row["final_val_loss"]),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=7,
        )
    bad = points[points["diverged"]]
    if len(bad):
        ceiling = _loss_ceiling(points) if len(ok) else 1.0
        ax.scatter(
            bad["learning_rate"],
            [ceiling] * len(bad),
            marker="x",
            s=60,
            color=DIVERGED_COLOR,
            label="发散",
        )
        ax.legend()
    ax.set_xscale("log")
    ax.set_xlabel("峰值学习率（对数刻度）")
    ax.set_ylabel("最终验证损失")
    ax.set_title("d8 学习率扫描（其余超参数为默认值）")
    path = out / "lr_sweep.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_lr_bs_heatmap(runs: pd.DataFrame, out: Path) -> Path:
    points = vary(runs, "learning_rate", "batch_size")
    grid = points.pivot_table(
        index="batch_size", columns="learning_rate", values="final_val_loss"
    )
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    image = ax.imshow(grid.to_numpy(), cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(grid.shape[1]), [f"{v:g}" for v in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [str(int(v)) for v in grid.index])
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            value = grid.iat[i, j]
            text = "—" if math.isnan(value) else f"{value:.3f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=7, color="white")
    ax.grid(False)
    ax.set_xlabel("峰值学习率")
    ax.set_ylabel("batch size（序列数）")
    ax.set_title("学习率 × batch size 的最终验证损失")
    fig.colorbar(image, ax=ax, label="验证损失")
    path = out / "lr_bs_heatmap.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _lines_by_lr(
    runs: pd.DataFrame, field: str, out: Path, name: str, xlabel: str, title: str
) -> Path:
    points = vary(runs, "learning_rate", field)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for color, (lr, group) in zip(PALETTE, points.groupby("learning_rate")):
        group = group.sort_values(field)
        ok = group[~group["diverged"]]
        ax.plot(ok[field], ok["final_val_loss"], "o-", color=color, label=f"LR={lr:g}")
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("最终验证损失")
    ax.set_title(title)
    ax.legend()
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_betas_clip(runs: pd.DataFrame, out: Path) -> Path:
    base = vary(runs)
    base = base[np.isclose(base["learning_rate"], 0.003)]
    reference = float(base["final_val_loss"].iloc[0]) if len(base) else math.nan
    variants = [
        ("beta1", 0.8, "β₁=0.8"),
        ("beta1", 0.95, "β₁=0.95"),
        ("beta2", 0.99, "β₂=0.99"),
        ("beta2", 0.999, "β₂=0.999"),
        ("grad_norm", 0.5, "裁剪阈值 0.5"),
        ("grad_norm", None, "不裁剪"),
    ]
    labels, deltas = [], []
    for field, value, label in variants:
        group = vary(runs, field)
        group = group[np.isclose(group["learning_rate"], 0.003)]
        if value is None:
            group = group[group[field].isna()]
        else:
            group = group[np.isclose(group[field].astype(float), value)]
        if len(group):
            labels.append(label)
            deltas.append(float(group["final_val_loss"].iloc[0]) - reference)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    colors = [PALETTE[0] if d <= 0 else PALETTE[3] for d in deltas]
    ax.barh(labels, deltas, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    for y, delta in enumerate(deltas):
        ax.text(delta, y, f" {delta:+.4f}", va="center", fontsize=7)
    ax.set_xlabel("相对默认配置的最终验证损失变化（越小越好）")
    ax.set_title(f"Adam 动量与梯度裁剪（LR=0.003，默认 {reference:.3f}）")
    path = out / "betas_clip.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_curve_anatomy(runs: pd.DataFrame, rundata: Path, out: Path) -> Path:
    points = vary(runs, "lr_schedule")
    points = points[np.isclose(points["learning_rate"], 0.003)]
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(5.2, 4.6), sharex=True, height_ratios=[2.2, 1]
    )
    for color, schedule in zip(PALETTE, SCHEDULE_LABELS):
        rows = points[points["lr_schedule"] == schedule]
        if rows.empty:
            continue
        curve = pd.read_csv(rundata / "curves" / f"{rows['run_id'].iloc[0]}.csv")
        val = curve.dropna(subset=["val_loss"])
        label = SCHEDULE_LABELS[schedule]
        top.plot(val["step"], val["val_loss"], color=color, label=label)
        lr = curve.dropna(subset=["learning_rate"])
        bottom.plot(lr["step"], lr["learning_rate"], color=color)
    finite = points["final_val_loss"].dropna()
    if len(finite):
        top.set_ylim(finite.min() - 0.05, finite.min() + 0.8)
    top.set_ylabel("验证损失")
    top.set_title("同一峰值学习率下，不同学习率调度的损失曲线")
    top.legend()
    bottom.set_ylabel("学习率")
    bottom.set_xlabel("优化器步数")
    path = out / "curve_anatomy.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# Activations are logged per block; gradients per weight matrix, so the
# gradient panel uses each block's MLP output projection.
LAYER_MODULE = {
    "activation": re.compile(r"model\.layers\.(\d+)"),
    "gradient": re.compile(r"model\.layers\.(\d+)\.mlp\.down_proj"),
}


def _layer_index(module: str, kind: str) -> float:
    match = LAYER_MODULE[kind].fullmatch(module)
    return float(match[1]) if match else math.nan


def plot_rms_depth(runs: pd.DataFrame, rundata: Path, out: Path) -> Path:
    base = vary(runs)
    base = base[np.isclose(base["learning_rate"], 0.003)]
    rms = pd.read_csv(rundata / "rms" / f"{base['run_id'].iloc[0]}.csv")
    rms = rms[rms["kind"].isin(list(LAYER_MODULE))].copy()
    rms["layer"] = [_layer_index(m, k) for m, k in zip(rms["module"], rms["kind"])]
    rms = rms.dropna(subset=["layer"])
    kinds = [k for k in ("activation", "gradient") if k in set(rms["kind"])]
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.4 * len(kinds), 3.2))
    axes = np.atleast_1d(axes)
    steps = sorted(rms["step"].unique())
    chosen = [steps[0], steps[len(steps) // 2], steps[-1]]
    for ax, kind in zip(axes, kinds):
        for color, step in zip(PALETTE, chosen):
            rows = rms[(rms["kind"] == kind) & (rms["step"] == step)].sort_values(
                "layer"
            )
            ax.plot(
                rows["layer"], rows["rms"], "o-", color=color, label=f"第 {step} 步"
            )
        ax.set_yscale("log")
        ax.set_xlabel("层编号（Transformer block）")
        ax.set_ylabel("RMS（对数刻度）")
        ax.set_title(
            "各层输出的激活 RMS"
            if kind == "activation"
            else "各层 MLP 输出矩阵的梯度 RMS"
        )
        ax.legend()
    path = out / "rms_depth.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_lr_wd_product(runs: pd.DataFrame, out: Path) -> Path:
    """Loss against the effective decay rate lr * wd, one line per LR."""
    points = vary(runs, "learning_rate", "weight_decay")
    points = points[(points["weight_decay"] > 0) & ~points["diverged"]].copy()
    points["product"] = points["learning_rate"] * points["weight_decay"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for color, (lr, group) in zip(PALETTE, points.groupby("learning_rate")):
        group = group.sort_values("product")
        ax.plot(
            group["product"],
            group["final_val_loss"],
            "o-",
            color=color,
            label=f"LR={lr:g}",
        )
    ax.axvspan(5e-4, 1.5e-3, color="0.85", alpha=0.5, lw=0)
    ax.set_xscale("log")
    ax.set_xlabel("学习率 × weight decay（对数刻度）")
    ax.set_ylabel("最终验证损失")
    ax.set_title("把 weight decay 换算成“每步衰减量”")
    ax.legend()
    path = out / "lr_wd_product.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_jitter_vs_batch(runs: pd.DataFrame, out: Path) -> Path:
    """Late-training jitter against batch size, with a 1/sqrt(B) reference."""
    points = vary(runs, "batch_size")
    points = points[
        np.isclose(points["learning_rate"].astype(float), 0.003)
        & points["late_jitter"].notna()
    ]
    points = points.groupby("batch_size", as_index=False)["late_jitter"].mean()
    reference = float(points.loc[points["batch_size"] == 64, "late_jitter"].item())
    points["ratio_to_bs64"] = points["late_jitter"] / reference
    points.to_csv(out / "jitter_points.csv", index=False)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    sizes = np.array([points["batch_size"].min(), points["batch_size"].max()])
    ax.plot(
        sizes,
        reference * np.sqrt(64 / sizes),
        "--",
        color="0.5",
        label="1/√B 参考线",
    )
    ax.plot(
        points["batch_size"],
        points["late_jitter"],
        "o-",
        color=PALETTE[0],
        label="我们的运行",
    )
    for _, row in points.iterrows():
        ax.annotate(
            f"×{row['ratio_to_bs64']:.2f}",
            (row["batch_size"], row["late_jitter"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size（序列数，对数刻度）")
    ax.set_ylabel("后期抖动（最后 2000 步）")
    ax.set_title("训练损失的抖动随 batch size 变化（LR=0.003）")
    ax.legend()
    path = out / "jitter_vs_batch.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_figures(rundata: Path, out_dir: Path) -> list[Path]:
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(rundata)
    return [
        plot_lr_sweep(runs, out_dir),
        plot_lr_bs_heatmap(runs, out_dir),
        _lines_by_lr(
            runs,
            "weight_decay",
            out_dir,
            "wd_sweep.png",
            "weight decay 系数",
            "weight decay 扫描（按学习率分组）",
        ),
        _lines_by_lr(
            runs,
            "warmup_percent",
            out_dir,
            "warmup_sweep.png",
            "warmup 占总步数的比例",
            "warmup 长度扫描（按学习率分组）",
        ),
        plot_betas_clip(runs, out_dir),
        plot_curve_anatomy(runs, rundata, out_dir),
        plot_rms_depth(runs, rundata, out_dir),
        plot_lr_wd_product(runs, out_dir),
        plot_jitter_vs_batch(runs, out_dir),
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
