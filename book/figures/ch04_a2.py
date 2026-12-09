"""Chapter 4 figures for A2 P4 (muP, depth rules, Muon) and Quiz 2 Q1/Q5/Q6.

Reads ``book/rundata/a2/course`` (course-supplied measurements) and
``book/rundata/a2/p4`` (our Modal runs, summarized by
``experiments.a2_hparam_scaling.p4_analysis``); run with
``uv run python -m book.figures.ch04_a2``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from book.tools.plotstyle import (
    BLUE_RAMP,
    NEUTRAL,
    PALETTE,
    apply_style,
)
from experiments.a2_hparam_scaling.p4_analysis import power_law, vertex_fit

BOOK_ROOT = Path(__file__).resolve().parents[1]
RULE_COLORS = {
    "baseline": PALETTE[1],
    "kaiming": PALETTE[1],
    "mup": PALETTE[0],
    "almost_mup": PALETTE[2],
    "none": PALETTE[0],
    "depth_mup": PALETTE[6],
    "completep": PALETTE[1],
}
RULE_LABELS = {
    "baseline": "course baseline",
    "kaiming": "Kaiming",
    "mup": "muP",
    "almost_mup": "almost-muP",
    "none": "muP",
    "depth_mup": "Depth-muP",
    "completep": "CompleteP",
}


def _plain(value: float, _pos: object = None) -> str:
    return f"{value:g}"


def _log_x(axis: Axes, ticks: list[float] | None = None) -> None:
    axis.set_xscale("log")
    if ticks is not None:
        axis.set_xticks(ticks)
    axis.xaxis.set_major_formatter(FuncFormatter(_plain))
    axis.xaxis.set_minor_formatter(NullFormatter())


def _log_y(axis: Axes, ticks: list[float] | None = None) -> None:
    axis.set_yscale("log")
    if ticks is not None:
        axis.set_yticks(ticks)
    axis.yaxis.set_major_formatter(FuncFormatter(_plain))
    axis.yaxis.set_minor_formatter(NullFormatter())


def _save(fig: plt.Figure, out: Path, name: str) -> Path:
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    return path


def optima(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Fitted optimum (Quiz 2 convention) of every loss-LR curve in ``frame``."""
    rows = []
    for key, group in frame.groupby(keys):
        fit = vertex_fit(
            group["learning_rate"].tolist(), group["final_val_loss"].tolist()
        )
        values = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(keys, values, strict=True)), "best_lr": fit.lr,
                     "best_loss": fit.loss, "edge": fit.edge})  # fmt: skip
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Concepts and course data
# --------------------------------------------------------------------------


def plot_alignment_toy(out: Path) -> Path:
    """R(dW, x) for a random update vs a rank-one gradient, against width."""
    rng = np.random.default_rng(0)
    widths = np.array([64, 128, 256, 512, 1024, 2048, 4096])
    random_r, aligned_r = [], []
    for n in widths:
        x = rng.standard_normal(n)
        noise = rng.standard_normal((256, n))
        rank_one = np.outer(rng.standard_normal(256), x)

        def ratio(delta: np.ndarray, x: np.ndarray = x) -> float:
            rms = np.sqrt(np.mean((delta @ x) ** 2))
            return float(rms / (np.sqrt(np.mean(delta**2)) * np.sqrt(np.mean(x**2))))

        random_r.append(ratio(noise))
        aligned_r.append(ratio(rank_one))
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(widths, aligned_r, "o-", color=PALETTE[1],
            label="rank-one gradient  (R = n)")  # fmt: skip
    ax.plot(widths, random_r, "s-", color=PALETTE[0],
            label="independent random update  (R ≈ √n)")  # fmt: skip
    ax.plot(widths, widths, ":", color=NEUTRAL, lw=1)
    ax.plot(widths, np.sqrt(widths), ":", color=NEUTRAL, lw=1)
    _log_x(ax, [64, 256, 1024, 4096])
    _log_y(ax, [10, 100, 1000])
    ax.set_xlabel("width n (fan-in)")
    ax.set_ylabel("R = ‖ΔW x‖ / (‖ΔW‖ ‖x‖)  (RMS norms)")
    ax.legend(loc="upper left")
    return _save(fig, out, "alignment_toy.pdf")


def plot_copied_width(course: Path, out: Path) -> Path:
    """Handout example: which LRs keep a widened-by-copying model on track."""
    data = pd.read_csv(course / "example_measurements.csv")
    data = data[data["family"] == "copied_width"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    for ax, width, answer in zip(axes, (2560, 5120), (3, 2), strict=True):
        part = data[data["width"] == width]
        options = sorted(part["policy"].unique())
        for i, option in enumerate(options):
            values = part.loc[part["policy"] == option, "final_logit_difference_rms"]
            color = PALETTE[0] if i + 1 == answer else NEUTRAL
            ax.bar(i, values.mean(), color=color, width=0.6)
            ax.plot([i] * len(values), values, "o", color="black", ms=2.5,
                    markeredgecolor="black")  # fmt: skip
        lrs = part.drop_duplicates("policy").sort_values("policy")
        labels = [
            f"{i + 1}\nH {1e3 * float(str(r.hidden_lr)):g}\n"
            f"R {1e3 * float(str(r.readout_lr)):g}\nO {1e3 * float(str(r.other_lr)):g}"
            for i, r in enumerate(lrs.itertuples())
        ]
        ax.set_xticks(range(len(options)), labels, fontsize=7)
        ax.set_yscale("log")
        ax.set_title(f"width {width} (k = {width // 640})")
    axes[0].set_ylabel("RMS logit difference vs width 640\nafter 5 updates")
    fig.tight_layout()
    return _save(fig, out, "copied_width.pdf")


# --------------------------------------------------------------------------
# P4.1 five-step stress test
# --------------------------------------------------------------------------

STRESS_WIDTHS = (640, 2560, 5120)
STRESS_DEPTHS = (2, 100, 1000)
DEPTH_POLICIES = ("mup", "depth_mup", "completep")


def _shade(index: int, count: int) -> tuple[float, float, float, float]:
    """Light-to-dark blue for an ordered family (widths, depths)."""
    return BLUE_RAMP(0.35 + 0.65 * index / max(count - 1, 1))


def _loss_curve(ax: Axes, part: pd.DataFrame, color: object, label: str,
                ceiling: float) -> None:  # fmt: skip
    """Loss against LR; diverged or off-scale cells become x marks at the top."""
    part = part.sort_values("learning_rate")
    finite = part[
        np.isfinite(part["final_val_loss"]) & (part["final_val_loss"] < ceiling)
    ]
    ax.plot(finite["learning_rate"], finite["final_val_loss"], "o-", color=color,
            label=label, ms=3.5)  # fmt: skip
    lost = part[~part.index.isin(finite.index)]
    if len(lost):
        ax.plot(lost["learning_rate"], [ceiling] * len(lost), "x", color=color,
                markeredgecolor=color, ms=5, clip_on=False)  # fmt: skip


def _optimum_axes(ax: Axes, table: pd.DataFrame, x: str, groups: dict[str, str],
                  xticks: list[float]) -> None:  # fmt: skip
    for policy, label in groups.items():
        part = table[table["policy"] == policy].sort_values(x)
        color = RULE_COLORS[policy]
        ax.plot(part[x], part["best_lr"], "o-", color=color, label=label)
        edge = part[part["edge"]]
        ax.plot(edge[x], edge["best_lr"], "o", color="white", markeredgecolor=color,
                ms=5)  # fmt: skip
    _log_x(ax, xticks)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 3, 5, 7)))
    ax.yaxis.set_major_formatter(FuncFormatter(_plain))
    ax.yaxis.set_minor_formatter(NullFormatter())


def stress_optima(cells: pd.DataFrame) -> pd.DataFrame:
    """Fitted optimum of every five-step loss-LR curve."""
    independent = cells[~cells["tied"].astype(bool)]
    return optima(independent, ["policy", "width", "depth"])


def plot_stress_width(cells: pd.DataFrame, out: Path) -> Path:
    """Five-step loss against LR at three widths, and the fitted optima."""
    data = cells[cells["width"].isin(STRESS_WIDTHS) & (cells["depth"] == 2)]
    fits = stress_optima(data)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5),
                             gridspec_kw={"width_ratios": [1, 1, 0.9]})  # fmt: skip
    ceiling = 8.5
    for ax, policy in zip(axes[:2], ("kaiming", "mup"), strict=True):
        for i, width in enumerate(STRESS_WIDTHS):
            part = data[(data["policy"] == policy) & (data["width"] == width)]
            _loss_curve(ax, part, _shade(i, 3), f"width {width}", ceiling)
            fit = fits[(fits["policy"] == policy) & (fits["width"] == width)]
            if len(fit):
                ax.plot(fit["best_lr"], fit["best_loss"], "*", color=_shade(i, 3),
                        markeredgecolor=_shade(i, 3), ms=8)  # fmt: skip
        _log_x(
            ax, [0.0001, 0.001, 0.01] if policy == "kaiming" else [0.0003, 0.003, 0.03]
        )
        ax.set_title(RULE_LABELS[policy])
        ax.set_xlabel("base LR η")
        ax.set_ylim(6.3, ceiling)
    axes[0].set_ylabel("val loss after 5 updates")
    axes[1].legend(loc="upper left")
    _optimum_axes(axes[2], fits, "width", {"kaiming": "Kaiming", "mup": "muP"},
                  list(STRESS_WIDTHS))  # fmt: skip
    axes[2].yaxis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
    axes[2].set_xlabel("width n")
    axes[2].set_ylabel("fitted optimal base LR")
    axes[2].set_title("optimum")
    axes[2].legend(loc="lower left")
    fig.tight_layout()
    return _save(fig, out, "stress_width.pdf")


MATRIX_ORDER = ("q", "k", "v", "o", "gate", "up", "down", "head")


def plot_stress_probes(cells: pd.DataFrame, alpha: pd.DataFrame, out: Path) -> Path:
    """Alignment exponents and logit RMS at each width's best sampled LR."""
    width_cells = cells[cells["width"].isin(STRESS_WIDTHS) & (cells["depth"] == 2)]
    width_cells = width_cells[np.isfinite(width_cells["final_val_loss"])]
    best = width_cells.loc[
        width_cells.groupby(["policy", "width"])["final_val_loss"].idxmin()
    ]
    keep = alpha.merge(best[["name"]], on="name")
    keep = keep[keep["policy"].isin(["kaiming", "mup"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    per_type = keep.rename(columns={"matrix_type": "type"})
    final = per_type[per_type["step"] == per_type["step"].max()]
    for j, policy in enumerate(("kaiming", "mup")):
        for i, width in enumerate(STRESS_WIDTHS):
            part = final[(final["policy"] == policy) & (final["width"] == width)]
            part = part.set_index("type").reindex(list(MATRIX_ORDER))
            offset = (i - 1) * 0.12 + (j - 0.5) * 0.4
            marker = "o" if policy == "mup" else "s"
            axes[0].plot(np.arange(len(MATRIX_ORDER)) + offset, part["alpha_upd"],
                         marker, color=RULE_COLORS[policy], alpha=0.45 + 0.27 * i,
                         ms=3.5, markeredgecolor="white", markeredgewidth=0.4,
                         label=f"{RULE_LABELS[policy]}" if i == 2 else None)  # fmt: skip
    axes[0].set_xticks(range(len(MATRIX_ORDER)), list(MATRIX_ORDER), fontsize=7,
                       rotation=45)  # fmt: skip
    axes[0].axhline(0.5, color=NEUTRAL, ls=":", lw=1)
    axes[0].axhline(1.0, color=NEUTRAL, ls=":", lw=1)
    axes[0].set_ylim(0.4, 1.05)
    axes[0].set_ylabel("α_upd at update 5")
    axes[0].set_title("update alignment")
    axes[0].legend(loc="lower left", ncols=2)
    steps = keep.drop_duplicates(["name", "step"])
    for policy in ("kaiming", "mup"):
        for i, width in enumerate(STRESS_WIDTHS):
            part = steps[(steps["policy"] == policy) & (steps["width"] == width)]
            part = part.sort_values("step")
            style = "-" if policy == "mup" else "--"
            color = RULE_COLORS[policy]
            alpha_level = 0.45 + 0.27 * i
            axes[1].plot(part["step"], part["omega_move"], style, marker="o", ms=3,
                         color=color, alpha=alpha_level)  # fmt: skip
            axes[2].plot(part["step"], part["logit_rms"], style, marker="o", ms=3,
                         color=color, alpha=alpha_level,
                         label=f"{RULE_LABELS[policy]}, n={width}")  # fmt: skip
    for ax in axes[1:]:
        ax.set_xlabel("update")
        ax.set_xticks([1, 2, 3, 4, 5])
    axes[1].axhline(0.5, color=NEUTRAL, ls=":", lw=1)
    axes[1].axhline(1.0, color=NEUTRAL, ls=":", lw=1)
    axes[1].set_ylim(0.4, 1.05)
    axes[1].set_ylabel("ω_move")
    axes[1].set_title("readout vs feature change")
    axes[2].set_yscale("log")
    axes[2].yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
    axes[2].yaxis.set_major_formatter(FuncFormatter(_plain))
    axes[2].yaxis.set_minor_formatter(NullFormatter())
    axes[2].set_ylabel("logit RMS")
    axes[2].set_title("logits")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncols=6, fontsize=6.5)
    return _save(fig, out, "stress_probes.pdf")


def plot_stress_depth(cells: pd.DataFrame, out: Path) -> Path:
    """Five-step loss against LR at depths 100 and 1000, and fitted optima."""
    data = cells[(cells["width"] == 64) & ~cells["tied"].astype(bool)]
    fits = stress_optima(data)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    reference = data[data["depth"] == 2]
    for ax, depth in zip(axes[:2], (100, 1000), strict=True):
        ceiling = 9.5
        _loss_curve(ax, reference, NEUTRAL, "depth 2 (all rules)", ceiling)
        for policy in DEPTH_POLICIES:
            part = data[(data["policy"] == policy) & (data["depth"] == depth)]
            _loss_curve(ax, part, RULE_COLORS[policy], RULE_LABELS[policy], ceiling)
        _log_x(ax, [0.003, 0.01, 0.03, 0.1])
        ax.set_title(f"depth {depth}")
        ax.set_xlabel("base LR η")
        ax.set_ylim(top=ceiling)
    axes[0].set_ylabel("val loss after 5 updates")
    axes[0].legend(loc="upper left", fontsize=6.5)
    depth2 = fits[fits["depth"] == 2]
    for policy in DEPTH_POLICIES:
        if not (fits["policy"] == policy).any() or depth2.empty:
            continue
    rows = [fits[fits["policy"] == p] for p in DEPTH_POLICIES]
    table = pd.concat(
        [pd.concat([depth2.assign(policy=p), r]) for p, r in zip(DEPTH_POLICIES, rows,
                                                                    strict=True)]
    )  # fmt: skip
    table = table.drop_duplicates(["policy", "depth"])
    _optimum_axes(axes[2], table, "depth",
                  {p: RULE_LABELS[p] for p in DEPTH_POLICIES}, list(STRESS_DEPTHS))  # fmt: skip
    axes[2].set_xlabel("depth L")
    axes[2].set_ylabel("fitted optimal base LR")
    axes[2].set_title("optimum")
    axes[2].legend(loc="lower left", fontsize=6.5)
    fig.tight_layout()
    return _save(fig, out, "stress_depth.pdf")


def plot_stress_residual(
    residual: pd.DataFrame, cells: pd.DataFrame, out: Path
) -> Path:
    """Residual-stream RMS along depth at init and after five updates."""
    data = residual[(residual["width"] == 64) & ~residual["tied"].astype(bool)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, depth in zip(axes, (100, 1000), strict=True):
        part = data[data["depth"] == depth]
        for policy in DEPTH_POLICIES:
            rows = cells[(cells["depth"] == depth) & (cells["width"] == 64)
                         & (cells["policy"] == policy) & ~cells["tied"].astype(bool)]  # fmt: skip
            best = rows.loc[rows["final_val_loss"].idxmin(), "learning_rate"]
            cell = part[
                (part["policy"] == policy) & np.isclose(part["learning_rate"], best)
            ]
            color = RULE_COLORS[policy]
            for step, style, label in ((0, "--", "init"), (5, "-", "after 5 updates")):
                line = cell[cell["step"] == step].sort_values("relative_depth")
                ax.plot(line["relative_depth"], line["residual_rms"], style, marker="o",
                        ms=3.5, color=color,
                        label=f"{RULE_LABELS[policy]}, {label}")  # fmt: skip
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(_plain))
        ax.set_xlabel("block position (fraction of depth)")
        ax.set_title(f"depth {depth}")
    axes[0].set_ylabel("residual-stream RMS")
    axes[1].legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    return _save(fig, out, "stress_residual.pdf")


def plot_q1_shared(cells: pd.DataFrame, out: Path) -> Path:
    """Quiz Q1: residual RMS at init, independent vs shared block, and Q1(b)."""
    deep = cells[(cells["depth"] == 1000) & (cells["width"] == 64)]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    x = np.arange(len(DEPTH_POLICIES))
    for offset, tied, color, label in (
        (-0.2, False, PALETTE[0], "1,000 independent blocks"),
        (0.2, True, PALETTE[1], "one block reused 1,000×"),
    ):
        values = [
            deep[(deep["policy"] == p) & (deep["tied"].astype(bool) == tied)]["init_residual_rms"].mean()
            for p in DEPTH_POLICIES
        ]  # fmt: skip
        axes[0].bar(x + offset, values, width=0.38, color=color, label=label)
        for xi, v in zip(x + offset, values, strict=True):
            text = f"{v:,.0f}" if v >= 100 else f"{v:.3g}"
            axes[0].text(xi, v * 1.5, text, ha="center", fontsize=7)
    # Course values, Quiz 2 answer slide 7 (seed 42).
    course = {False: (33, 1.34, 1.00), True: (1062, 38.4, 1.56)}
    for offset, tied in ((-0.2, False), (0.2, True)):
        axes[0].plot(x + offset, course[tied], "D", color="black", ms=4,
                     markerfacecolor="white", markeredgecolor="black",
                     label="course" if tied else None)  # fmt: skip
    axes[0].set_xticks(x, [RULE_LABELS[p] for p in DEPTH_POLICIES])
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(FuncFormatter(_plain))
    axes[0].set_ylabel("final residual RMS at init")
    axes[0].set_title("(a) residual stream at initialization")
    axes[0].set_ylim(0.5, 2e4)
    axes[0].legend(loc="upper right", fontsize=6.5)
    shared = deep[deep["tied"].astype(bool)]
    for policy in DEPTH_POLICIES:
        part = shared[shared["policy"] == policy]
        _loss_curve(axes[1], part, RULE_COLORS[policy], RULE_LABELS[policy], 9.0)
    _log_x(axes[1], [0.003, 0.01, 0.03])
    axes[1].set_xlabel("base LR η")
    axes[1].set_ylabel("val loss after 5 updates")
    axes[1].set_title("(b) shared block, five updates")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    return _save(fig, out, "q1_shared.pdf")


# --------------------------------------------------------------------------
# P4.2 153.6M-token runs
# --------------------------------------------------------------------------

P42_WIDTHS = (128, 256, 512, 1024)
SOURCE_LR = 0.003


def adamw_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Depth-8 AdamW runs; width 512 belongs to both the baseline and muP."""
    data = runs[(runs["optimizer"] == "adamw") & (runs["depth"] == 8)]
    shared = data[(data["width"] == 512) & (data["width_rule"] == "baseline")]
    return pd.concat([data, shared.assign(width_rule="mup")], ignore_index=True)


def width_optima(runs: pd.DataFrame) -> pd.DataFrame:
    """Fitted optimum, minimum and transferred-LR loss per (rule, width)."""
    data = adamw_runs(runs)
    fits = optima(data, ["width_rule", "width"])
    rows = []
    for rule, width in zip(fits["width_rule"], fits["width"], strict=True):
        part = data[(data["width_rule"] == rule) & (data["width"] == width)]
        at_source = part.loc[
            np.isclose(part["learning_rate"], SOURCE_LR), "final_val_loss"
        ]
        rows.append(float(at_source.iloc[0]) if len(at_source) else np.nan)
    return fits.assign(loss_at_source=rows)


def plot_p42_width(runs: pd.DataFrame, course: pd.DataFrame, out: Path) -> Path:
    """Loss-LR curves per width under both rules, and the fitted optima."""
    data = adamw_runs(runs)
    fits = width_optima(runs)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6),
                             gridspec_kw={"width_ratios": [1, 1, 0.95]})  # fmt: skip
    for ax, rule in zip(axes[:2], ("baseline", "mup"), strict=True):
        for i, width in enumerate(P42_WIDTHS):
            part = data[(data["width_rule"] == rule) & (data["width"] == width)]
            if part.empty:
                continue
            color = _shade(i, len(P42_WIDTHS))
            _loss_curve(ax, part, color, f"width {width}", 4.2)
            fit = fits[(fits["width_rule"] == rule) & (fits["width"] == width)]
            ax.plot(fit["best_lr"], fit["best_loss"], "*", color=color,
                    markeredgecolor=color, ms=8)  # fmt: skip
        ax.axvline(SOURCE_LR, color=NEUTRAL, ls=":", lw=1)
        _log_x(ax, [0.001, 0.003, 0.01])
        ax.set_title(RULE_LABELS[rule])
        ax.set_xlabel("peak base LR η")
    axes[0].set_ylabel("final val loss (153.6M tokens)")
    axes[1].legend(loc="upper right")
    ax = axes[2]
    for rule in ("baseline", "mup"):
        color = RULE_COLORS[rule]
        ours = fits[fits["width_rule"] == rule].sort_values("width")
        short = "baseline" if rule == "baseline" else RULE_LABELS[rule]
        ax.plot(ours["width"], ours["best_lr"], "o-", color=color,
                label=f"{short}, ours")  # fmt: skip
        theirs = course[course["width_rule"] == rule].sort_values("width")
        ax.plot(theirs["width"], theirs["fitted_lr"], "D--", color=color, ms=4,
                markerfacecolor="white", markeredgecolor=color, lw=1,
                label=f"{short}, course")  # fmt: skip
    _log_x(ax, list(P42_WIDTHS))
    _log_y(ax, [0.001, 0.002, 0.004, 0.008])
    ax.set_xlabel("width n")
    ax.set_ylabel("fitted optimal peak LR")
    ax.set_title("optimum")
    ax.legend(loc="upper right", fontsize=6.5)
    for a in axes[:2]:
        a.sharey(axes[0])
    fig.tight_layout()
    return _save(fig, out, "p42_width.pdf")


def plot_p42_transfer(runs: pd.DataFrame, out: Path) -> Path:
    """Fitted minimum loss and loss at the transferred LR against width."""
    fits = width_optima(runs)
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    for rule in ("baseline", "mup"):
        part = fits[fits["width_rule"] == rule].sort_values("width")
        color = RULE_COLORS[rule]
        ax.plot(part["width"], part["best_loss"], "o-", color=color,
                label=f"{RULE_LABELS[rule]}: tuned (fitted minimum)")  # fmt: skip
        ax.plot(part["width"], part["loss_at_source"], "s--", color=color, lw=1,
                markerfacecolor="white", markeredgecolor=color, ms=4,
                label=f"{RULE_LABELS[rule]}: transferred LR .003")  # fmt: skip
    _log_x(ax, list(P42_WIDTHS))
    ax.set_xlabel("width n")
    ax.set_ylabel("final val loss")
    ax.legend(loc="upper right", fontsize=6.5)
    return _save(fig, out, "p42_transfer.pdf")


def _probe_alpha(probes: pd.DataFrame) -> pd.DataFrame:
    """Mean alpha over hidden matrices and the readout alpha per run and step."""
    data = probes.rename(columns={"alpha_hidden": "hidden", "alpha_readout": "readout"})
    data = data.melt(id_vars=["run_name", "width", "width_rule", "step"],
                     value_vars=["hidden", "readout"], var_name="group",
                     value_name="alpha_upd")  # fmt: skip
    return data.dropna(subset=["alpha_upd"])


def plot_p42_alignment(runs: pd.DataFrame, probes: pd.DataFrame, out: Path) -> Path:
    """Update alignment and omega_move through training at the source LR."""
    names = adamw_runs(runs)
    names = names[np.isclose(names["learning_rate"], SOURCE_LR)
                  & names["width_rule"].isin(["baseline", "mup"])]  # fmt: skip
    data = probes[probes["run_name"].isin(names["run_name"])]
    alpha = _probe_alpha(data)
    omega = data
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharex=True)
    for rule in ("baseline", "mup"):
        for i, width in enumerate(P42_WIDTHS):
            style = "-" if rule == "mup" else "--"
            color = RULE_COLORS[rule]
            level = 0.35 + 0.65 * i / (len(P42_WIDTHS) - 1)
            label = f"{RULE_LABELS[rule]}, n={width}"
            for ax, group in zip(axes[:2], ("hidden", "readout"), strict=True):
                part = alpha[(alpha["width_rule"] == rule) & (alpha["width"] == width)
                             & (alpha["group"] == group)].sort_values("step")  # fmt: skip
                if part.empty:
                    continue
                ax.plot(part["step"], part["alpha_upd"], style, color=color,
                        alpha=level, lw=1.2)  # fmt: skip
            part = omega[(omega["width_rule"] == rule) & (omega["width"] == width)]
            part = part.dropna(subset=["omega_move"]).sort_values("step")
            if len(part):
                axes[2].plot(part["step"], part["omega_move"], style, color=color,
                             alpha=level, lw=1.2, label=label)  # fmt: skip
    for ax, title in zip(axes, ("hidden matrices (mean α_upd)", "readout α_upd",
                                "ω_move"), strict=True):  # fmt: skip
        ax.set_xscale("log")
        ax.axhline(0.5, color=NEUTRAL, ls=":", lw=1)
        ax.axhline(1.0, color=NEUTRAL, ls=":", lw=1)
        ax.set_ylim(0.4, 1.05)
        ax.set_title(title)
        ax.set_xlabel("training step")
        ax.xaxis.set_major_formatter(FuncFormatter(_plain))
    axes[0].set_ylabel("alignment exponent")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncols=4, fontsize=6.5)
    return _save(fig, out, "p42_alignment.pdf")


def plot_q5_almost(runs: pd.DataFrame, out: Path) -> Path:
    """Quiz Q5: width-1024 curves for three readout choices, and optimum ratios."""
    data = adamw_runs(runs)
    fits = optima(data, ["width_rule", "width"])
    reference = fits[(fits["width"] == 512) & (fits["width_rule"] == "baseline")]
    base_lr = float(reference["best_lr"].iloc[0])
    rules = ("baseline", "mup", "almost_mup")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6),
                             gridspec_kw={"width_ratios": [1.3, 1]})  # fmt: skip
    ax = axes[0]
    w512 = data[(data["width"] == 512) & (data["width_rule"] == "baseline")]
    _loss_curve(ax, w512, "black", "width 512 (all rules)", 3.6)
    ratios = []
    for rule in rules:
        part = data[(data["width"] == 1024) & (data["width_rule"] == rule)]
        color = RULE_COLORS[rule]
        _loss_curve(ax, part, color, f"{RULE_LABELS[rule]}, width 1024", 3.6)
        fit = fits[(fits["width"] == 1024) & (fits["width_rule"] == rule)]
        ax.plot(fit["best_lr"], fit["best_loss"], "*", color=color,
                markeredgecolor=color, ms=8)  # fmt: skip
        ratios.append(float(fit["best_lr"].iloc[0]) / base_lr if len(fit) else np.nan)
    ax.axvline(SOURCE_LR, color=NEUTRAL, ls=":", lw=1)
    _log_x(ax, [0.001, 0.003, 0.01])
    ax.set_xlabel("peak base LR η")
    ax.set_ylabel("final val loss (153.6M tokens)")
    ax.set_ylim(top=3.45)
    ax.legend(loc="upper left", fontsize=6.5)
    ax = axes[1]
    course = (0.444, 0.955, 0.869)  # Quiz 2 answer slide 27, seed 42.
    x = np.arange(len(rules))
    ax.bar(x, ratios, width=0.6, color=[RULE_COLORS[r] for r in rules])
    ax.plot(x, course, "D", color="black", markerfacecolor="white",
            markeredgecolor="black", ms=5, label="course")  # fmt: skip
    for xi, value in zip(x, ratios, strict=True):
        ax.text(xi, value + 0.03, f"{value:.2f}", ha="center", fontsize=7.5)
    for edge in (0.5, 0.8, 1.25):
        ax.axhline(edge, color=NEUTRAL, ls=":", lw=1)
    ax.set_xticks(x, [RULE_LABELS[r] for r in rules])
    ax.set_ylabel("η*(1024) / η*(512)")
    ax.set_ylim(0, 1.5)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, out, "q5_almost.pdf")


def plot_q6_hyperball(runs: pd.DataFrame, out: Path) -> Path:
    """Quiz Q6: Hyperball in the course baseline across widths."""
    data = runs[runs["optimizer"] == "hyperball"]
    fits = optima(data, ["width"])
    adamw = width_optima(runs)
    adamw = adamw[adamw["width_rule"] == "baseline"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    ax = axes[0]
    for i, width in enumerate(P42_WIDTHS):
        part = data[data["width"] == width]
        color = _shade(i, len(P42_WIDTHS))
        _loss_curve(ax, part, color, f"width {width}", 4.0)
        fit = fits[fits["width"] == width]
        ax.plot(fit["best_lr"], fit["best_loss"], "*", color=color,
                markeredgecolor=color, ms=8)  # fmt: skip
    _log_x(ax, [0.006, 0.01, 0.02, 0.04])
    ax.set_xlabel("Hyperball peak LR")
    ax.set_ylabel("final val loss (153.6M tokens)")
    ax.legend(loc="upper right", fontsize=6.5)
    ax = axes[1]
    for frame, color, name in ((fits, PALETTE[0], "Hyperball"),
                               (adamw, RULE_COLORS["baseline"], "AdamW")):  # fmt: skip
        frame = frame.sort_values("width")
        c, p = power_law(frame["width"].tolist(), frame["best_lr"].tolist())
        grid = np.array([110, 1200])
        ax.plot(frame["width"], frame["best_lr"], "o", color=color,
                label=f"{name}: p = {p:.2f}")  # fmt: skip
        ax.plot(grid, c * grid**p, "-", color=color, lw=1)
    _log_x(ax, list(P42_WIDTHS))
    _log_y(ax, [0.001, 0.003, 0.01, 0.03])
    ax.set_xlabel("width n")
    ax.set_ylabel("fitted optimal peak LR")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return _save(fig, out, "q6_hyperball.pdf")


def depth_optima(runs: pd.DataFrame) -> pd.DataFrame:
    """Fitted optimum and loss at the source LR per depth rule and depth.

    Depth 8 is the reference, so its width-512 sweep stands for every rule.
    """
    data = runs[(runs["optimizer"] == "adamw") & (runs["width"] == 512)]
    depth8 = data[(data["depth"] == 8) & (data["width_rule"] == "baseline")]
    rules = ("none", "depth_mup", "completep")
    table = pd.concat([data[data["depth"] != 8]]
                      + [depth8.assign(depth_rule=r) for r in rules])  # fmt: skip
    fits = optima(table, ["depth_rule", "depth"])
    source = table[np.isclose(table["learning_rate"], SOURCE_LR)]
    source = source[["depth_rule", "depth", "final_val_loss"]]
    fits = fits.merge(source.rename(columns={"final_val_loss": "loss_at_source"}),
                      on=["depth_rule", "depth"], how="left")  # fmt: skip
    best = table.groupby(["depth_rule", "depth"], as_index=False)["final_val_loss"]
    return fits.merge(best.min().rename(columns={"final_val_loss": "best_sampled"}),
                      on=["depth_rule", "depth"])  # fmt: skip


def plot_p42_depth(runs: pd.DataFrame, out: Path) -> Path:
    """Depth 4/8/16 at width 512 under muP and two depth rules."""
    data = runs[(runs["optimizer"] == "adamw") & (runs["width"] == 512)]
    depth8 = data[(data["depth"] == 8) & (data["width_rule"] == "baseline")]
    rules = ("none", "depth_mup", "completep")
    fits = depth_optima(runs)
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.8))
    for ax, depth in zip(axes[0], (4, 16), strict=True):
        _loss_curve(ax, depth8, NEUTRAL, "depth 8 (reference)", 3.6)
        for rule in rules:
            part = data[(data["depth"] == depth) & (data["depth_rule"] == rule)]
            _loss_curve(ax, part, RULE_COLORS[rule], RULE_LABELS[rule], 3.6)
        ax.axvline(SOURCE_LR, color=NEUTRAL, ls=":", lw=1)
        _log_x(ax, [0.0015, 0.003, 0.006])
        ax.set_title(f"depth {depth}")
        ax.set_xlabel("peak base LR η")
    axes[0, 0].set_ylabel("final val loss (153.6M tokens)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    renamed = fits.rename(columns={"depth_rule": "policy"})
    _optimum_axes(axes[1, 0], renamed, "depth", {r: RULE_LABELS[r] for r in rules},
                  [4, 8, 16])  # fmt: skip
    axes[1, 0].set_xlabel("depth L")
    axes[1, 0].set_ylabel("fitted optimal peak LR")
    axes[1, 0].axhline(SOURCE_LR, color=NEUTRAL, ls=":", lw=1)
    axes[1, 0].set_ylim(0.0014, 0.0036)
    ax = axes[1, 1]
    for rule in rules:
        part = renamed[renamed["policy"] == rule].sort_values("depth")
        color = RULE_COLORS[rule]
        ax.plot(part["depth"], part["best_sampled"], "o-", color=color, ms=4)
        ax.plot(part["depth"], part["loss_at_source"], "x", color=color,
                markeredgecolor=color, ms=6, mew=1.2)  # fmt: skip
    ax.plot([], [], "o-", color=NEUTRAL, ms=4, label="best sampled LR")
    ax.plot([], [], "x", color=NEUTRAL, markeredgecolor=NEUTRAL, ms=6, mew=1.2,
            label="transferred LR .003")  # fmt: skip
    _log_x(ax, [4, 8, 16])
    ax.set_xlabel("depth L")
    ax.set_ylabel("final val loss")
    ax.legend(loc="upper right", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncols=4, fontsize=7)
    return _save(fig, out, "p42_depth.pdf")


def plot_p42_muon(runs: pd.DataFrame, out: Path) -> Path:
    """Muon on muP hidden matrices across widths, against AdamW muP."""
    data = runs[runs["optimizer"] == "muon"]
    fits = optima(data, ["width"])
    adamw = width_optima(runs)
    adamw = adamw[(adamw["width_rule"] == "mup") & (adamw["width"] <= 512)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    ax = axes[0]
    widths = sorted(data["width"].unique())
    for i, width in enumerate(widths):
        part = data[data["width"] == width]
        color = _shade(i, len(widths))
        _loss_curve(ax, part, color, f"width {width}", 4.0)
        fit = fits[fits["width"] == width]
        ax.plot(fit["best_lr"], fit["best_loss"], "*", color=color,
                markeredgecolor=color, ms=8)  # fmt: skip
    _log_x(ax, [0.005, 0.01, 0.02, 0.04])
    ax.set_xlabel("Muon LR (hidden matrices)")
    ax.set_ylabel("final val loss (153.6M tokens)")
    ax.legend(loc="upper right", fontsize=6.5)
    ax = axes[1]
    ax.plot(fits["width"], fits["best_loss"], "o-", color=PALETTE[6],
            label="Muon (tuned)")  # fmt: skip
    ax.plot(adamw["width"], adamw["best_loss"], "o-", color=RULE_COLORS["mup"],
            label="AdamW muP (tuned)")  # fmt: skip
    _log_x(ax, [128, 256, 512])
    ax.set_xlabel("width n")
    ax.set_ylabel("fitted minimum val loss")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return _save(fig, out, "p42_muon.pdf")


def make_figures(rundata: Path, out: Path) -> list[Path]:
    apply_style()
    out.mkdir(parents=True, exist_ok=True)
    course = rundata / "a2" / "course"
    p4 = rundata / "a2" / "p4"
    paths = [plot_alignment_toy(out), plot_copied_width(course, out)]
    if (p4 / "stress_cells.csv").exists():
        cells = pd.read_csv(p4 / "stress_cells.csv")
        alpha = pd.read_csv(p4 / "stress_alignment.csv")
        paths += [
            plot_stress_width(cells, out),
            plot_stress_probes(cells, alpha, out),
            plot_stress_depth(cells, out),
            plot_stress_residual(pd.read_csv(p4 / "stress_residual.csv"), cells, out),
            plot_q1_shared(cells, out),
        ]
    if (p4 / "runs.csv").exists():
        runs = pd.read_csv(p4 / "runs.csv")
        probes = pd.read_csv(p4 / "run_probes.csv")
        course_optima = pd.read_csv(p4 / "course_p42_optima.csv")
        paths += [
            plot_p42_width(runs, course_optima, out),
            plot_p42_transfer(runs, out),
            plot_p42_alignment(runs, probes, out),
        ]
        optimizers = set(runs["optimizer"])
        if (runs["width_rule"] == "almost_mup").any():
            paths.append(plot_q5_almost(runs, out))
        if "hyperball" in optimizers:
            paths.append(plot_q6_hyperball(runs, out))
        if (runs["depth"] != 8).any():
            paths.append(plot_p42_depth(runs, out))
        if "muon" in optimizers:
            paths.append(plot_p42_muon(runs, out))
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rundata", type=Path, default=BOOK_ROOT / "rundata")
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch04")
    args = parser.parse_args(argv)
    for path in make_figures(args.rundata, args.out):
        print(path)


if __name__ == "__main__":
    main()
