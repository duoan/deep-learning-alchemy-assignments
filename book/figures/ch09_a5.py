"""Chapter 9 figures for A5: depth/width, readout rank, MoE routing, looping.

Reads ``book/rundata/a5`` (our Modal runs, checkpoint measurements and the
numbers printed on the course's quiz answer slides) and the default-recipe
ladder in ``book/rundata/a1``; run with ``uv run python -m book.figures.ch09_a5``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from book.tools.plotstyle import (
    BETTER,
    NEUTRAL,
    PALETTE,
    TEXT_SECONDARY,
    WORSE,
    apply_style,
)
from experiments.a5_capacity.efficiency import effective_rank, fit_reference
from experiments.a5_capacity.p1_depth_width import architecture, training_flops

BOOK_ROOT = Path(__file__).resolve().parents[1]
RUNDATA = BOOK_ROOT / "rundata" / "a5"
A1 = BOOK_ROOT / "rundata" / "a1"
OUT = BOOK_ROOT / "figures" / "ch09"
SUFFIX = "-d8-w512-lr0.003"
C0 = training_flops(architecture(8, 512))
D8_PARAMS = 34_612_736


def load() -> dict[str, pd.DataFrame]:
    data = {"runs": pd.read_csv(RUNDATA / "runs.csv")}
    for name in ("course", "energy", "routers", "passes", "signals", "switch"):
        path = RUNDATA / f"{name}.csv"
        data[name] = pd.read_csv(path) if path.exists() else pd.DataFrame()
    runs = data["runs"]
    runs["short"] = [
        n.removeprefix("a5-").removesuffix(SUFFIX) for n in runs["run_name"]
    ]
    return data


def a1_ladder() -> pd.DataFrame:
    """Default-recipe d4-d9 runs at LR 0.003, same-seed reruns averaged."""
    runs = pd.read_csv(A1 / "runs.csv")
    names = [f"model-d{d}-lr0.003-tok614M" for d in range(4, 10)]
    ladder = runs[runs["run_name"].isin(names) & runs["finished"].astype(bool)]
    out = ladder.groupby("depth", as_index=False).agg(
        loss=("final_val_loss", "mean"), run_id=("run_id", "min")
    )
    out["depth"] = out["depth"].astype(int)  # stored as float in a1/runs.csv
    out["flops"] = [training_flops(architecture(d, 64 * d)) for d in out["depth"]]
    return out


def dense_loss() -> float:
    ladder = a1_ladder()
    return float(ladder.loc[ladder["depth"] == 8, "loss"].iloc[0])


def dense_curve() -> pd.DataFrame:
    run_id = a1_ladder().set_index("depth").loc[8, "run_id"]
    return pd.read_csv(A1 / "curves" / f"{run_id}.csv")


def curve(name: str) -> pd.DataFrame:
    return pd.read_csv(RUNDATA / "curves" / f"{name}.csv")


def final(runs: pd.DataFrame, short: str) -> float:
    row = runs[runs["short"] == short]
    return float(row["final_val_loss"].iloc[0]) if len(row) else math.nan


def _label_points(ax: Axes, xs, ys, labels, dx=4, dy=3, **kw) -> None:
    for x, y, text in zip(xs, ys, labels):
        ax.annotate(
            text,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7,
            color=TEXT_SECONDARY,
            **kw,
        )


# ---------- P1: depth versus width ----------


def fig_p1(data: dict[str, pd.DataFrame]) -> plt.Figure:
    runs, course = data["runs"], data["course"]
    ladder = a1_ladder()
    fit = fit_reference(ladder["flops"], ladder["loss"], c0=C0)
    shapes = runs[runs["short"].str.startswith("dense-")].copy()
    shapes["depth"] = shapes["depth"].astype(int)
    shapes = shapes.sort_values("depth")
    d8 = pd.DataFrame(
        dict(depth=[8], width=[512], final_val_loss=[dense_loss()], train_flops=[C0])
    )
    ours = pd.concat([shapes, d8]).sort_values("depth")
    matched = course[course["group"] == "q1_shapes"].sort_values("depth")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    grid = np.geomspace(ladder["flops"].min() / 1.3, 2.2 * C0, 100)
    ax1.plot(grid / C0, fit.predict(grid), "--", color=NEUTRAL, lw=1)
    ax1.plot(
        ladder["flops"] / C0,
        ladder["loss"],
        "o-",
        color=PALETTE[0],
        label="d4–d9, W = 64·D (A1)",
    )
    _label_points(
        ax1,
        ladder["flops"] / C0,
        ladder["loss"],
        [f"d{d}" for d in ladder["depth"]],
        dx=-4,
        dy=-11,
        ha="right",
    )
    ax1.plot(
        ours["train_flops"] / C0,
        ours["final_val_loss"],
        "s",
        color=PALETTE[1],
        label="≈34.6M params (ours)",
    )
    # Text positions in data coordinates; the d5-d13 cluster gets leader lines.
    spots = {
        1: (0.82, 3.42),
        2: (0.89, 3.08),
        5: (1.3, 3.06),
        8: (1.3, 2.99),
        13: (1.3, 3.025),
    }
    for d, w, x, y in zip(
        ours["depth"], ours["width"], ours["train_flops"] / C0, ours["final_val_loss"]
    ):
        tx, ty = spots[int(d)]
        arrow = dict(arrowstyle="-", color=NEUTRAL, lw=0.6) if d in (5, 8, 13) else None
        ax1.annotate(
            f"D{d}·W{w}",
            (x, y),
            xytext=(tx, ty),
            fontsize=7,
            color=TEXT_SECONDARY,
            va="center",
            arrowprops=arrow,
        )
    ax1.set(
        xscale="log",
        xlabel="Training FLOPs (× d8)",
        ylabel="Final validation loss",
        title="Loss versus training compute",
    )
    ax1.set_xticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
    ax1.legend(loc="lower left")

    ax2.plot(
        matched["depth"],
        matched["value"],
        "o--",
        color=NEUTRAL,
        markerfacecolor="white",
        markeredgecolor=NEUTRAL,
        label="course (qa05 p3)",
    )
    ax2.plot(
        ours["depth"],
        ours["final_val_loss"],
        "s-",
        color=PALETTE[1],
        label="ours",
    )
    _label_points(
        ax2,
        matched["depth"],
        matched["value"],
        [f"W{w}" for w in matched["width"]],
        dx=4,
        dy=5,
    )
    ax2.set(
        xscale="log",
        xlabel="Depth D (width shrinks as D grows)",
        ylabel="Final validation loss",
        title="Same 34.6M parameters, peak LR 0.003",
    )
    ax2.set_xticks([1, 2, 5, 8, 13, 34, 62], ["1", "2", "5", "8", "13", "34", "62"])
    ax2.legend(loc="upper right")
    fig.tight_layout()
    return fig


# ---------- P2: readout bottleneck ----------


def fig_p2_energy(data: dict[str, pd.DataFrame]) -> plt.Figure:
    energy = data["energy"].copy()
    energy = energy.sort_values("rank")
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ranks = np.array([32, 64, 128, 256, 512])
    ax.plot(
        ranks,
        1 - ranks / 4096,
        "--",
        color=NEUTRAL,
        label="random subspace: 1 − r/4096",
    )
    ax.plot(
        energy["rank"],
        energy["suppressed_fraction"],
        "o-",
        color=PALETTE[0],
        label="trained d8 heads",
    )
    for rank, value in zip(energy["rank"], energy["suppressed_fraction"]):
        # The last point sits where the line arrives from above; label it below.
        dy = -12 if rank == energy["rank"].max() else 6
        _label_points(ax, [rank], [value], [f"{value:.1%}"], dx=0, dy=dy, ha="center")
    ax.set(
        xscale="log",
        xlabel="Head rank r",
        ylabel="Gradient energy outside col(W)",
        title="How much of the output gradient the head discards",
    )
    ax.set_xticks(ranks, [str(r) for r in ranks])
    ax.set_ylim(0.86, 1.005)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def fig_p2_spam(data: dict[str, pd.DataFrame]) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    panels = [
        ("Width 64, vary vocabulary", [(256, 64), (1024, 64), (4096, 64)], "V"),
        ("Vocabulary 4096, vary width", [(4096, 64), (4096, 256), (4096, 1024)], "W"),
    ]
    for ax, (title, shapes, key) in zip(axes, panels):
        for color, (vocab, width) in zip(PALETTE, shapes):
            name = f"a5-spam-v{vocab}-w{width}-lr0.001"
            path = RUNDATA / "curves" / f"{name}.csv"
            if not path.exists():
                continue
            c = pd.read_csv(path).dropna(subset=["train_loss"])
            label = f"V = {vocab}" if key == "V" else f"W = {width}"
            ax.plot(c["step"], c["train_loss"], color=color, lw=1.2, label=label)
            if key == "V" or width == 64:
                ax.axhline(math.log(vocab), color=color, ls=":", lw=0.9)
        ax.set(xlabel="Update", title=title, yscale="log")
        ax.legend(loc="lower left")
    axes[0].set_ylabel("Train loss (nats, log scale)")
    fig.tight_layout()
    return fig


def fig_p2_readout(data: dict[str, pd.DataFrame]) -> plt.Figure:
    runs = data["runs"]
    ranks = [32, 64, 128, 256, 512]
    ladder = [final(runs, f"softmax-r{r}") for r in ranks[:-1]] + [dense_loss()]
    methods = [
        ("mos-r64", "MoS-4"),
        ("sigsoftmax-r64", "Sigsoftmax"),
        ("cplm-r64", "CPLM"),
    ]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.5, 1])
    )
    ax1.plot(
        ranks, ladder, "o-", color=PALETTE[0], label="Softmax (r = 512: full head)"
    )
    _label_points(ax1, ranks, ladder, [f"{v:.3f}" for v in ladder], dx=4, dy=4)
    markers = ["s", "^", "D"]
    for (short, label), color, marker in zip(methods, PALETTE[1:], markers):
        ax1.plot(64, final(runs, short), marker, color=color, label=f"{label}, r = 64")
    ax1.set(
        xscale="log",
        xlabel="Vocabulary-head rank r",
        ylabel="Final validation loss",
        title="Rank ladder on d8",
    )
    ax1.set_xticks(ranks, [str(r) for r in ranks])
    ax1.legend(loc="upper right")

    base = final(runs, "softmax-r64")
    names = [label for _, label in methods]
    gains = [base - final(runs, short) for short, _ in methods]
    eff = [effective_rank(final(runs, s), ranks, ladder) for s, _ in methods]
    colors = [BETTER if g > 0.02 else NEUTRAL for g in gains]
    ax2.barh(names, gains, color=colors, height=0.55)
    ax2.axvline(0.02, color=NEUTRAL, ls=":", lw=0.9)
    for y, (g, r) in enumerate(zip(gains, eff)):
        text = "r_eff > 512" if math.isinf(r) else f"r_eff ≈ {r:.0f}"
        ax2.annotate(
            f"{g:+.3f}  ({text})",
            (max(g, 0), y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color=TEXT_SECONDARY,
        )
    ax2.invert_yaxis()
    ax2.set(
        xlabel="Loss improvement over Softmax r = 64",
        title="Gain at rank 64",
    )
    ax2.set_xlim(min(0, min(gains)) - 0.005, max(gains) * 1.9 + 0.01)
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ---------- P3: mixture of experts ----------

MOE = [
    ("dense", "Dense d8"),
    ("moe-random", "Random top-1"),
    ("moe-frozen", "Frozen top-1"),
    ("moe-learned", "Learned top-1"),
    ("moe-balanced", "Learned + aux (λ=.01)"),
    ("moe-full", "All four experts"),
]


def fig_p3(data: dict[str, pd.DataFrame]) -> plt.Figure:
    runs, course = data["runs"], data["course"]
    dense = dense_loss()
    losses = [dense if s == "dense" else final(runs, s) for s, _ in MOE]
    routing = course[course["group"] == "q4_routing"].set_index("item")["value"]
    course_map = {
        "dense": routing.get("dense"),
        "moe-random": routing.get("random"),
        "moe-frozen": routing.get("frozen"),
        "moe-learned": routing.get("learned"),
    }
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.1, 1])
    )
    y = np.arange(len(MOE))
    ax1.axvline(dense, color=NEUTRAL, lw=0.9, ls=":")
    for i, (short, _) in enumerate(MOE):
        color = (
            BETTER
            if losses[i] < dense - 0.01
            else (WORSE if losses[i] > dense + 0.01 else NEUTRAL)
        )
        ax1.plot(losses[i], i, "o", color=color, markersize=6)
        ax1.annotate(
            f"{losses[i]:.4f}",
            (losses[i], i),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color=TEXT_SECONDARY,
        )
        if course_map.get(short) is not None:
            ax1.plot(
                course_map[short],
                i,
                "o",
                markerfacecolor="none",
                markeredgecolor=TEXT_SECONDARY,
                markersize=6,
            )
    ax1.set_yticks(y, [label for _, label in MOE])
    ax1.invert_yaxis()
    ax1.set(xlabel="Final validation loss", title="MoE variants (hollow: course)")
    ax1.grid(axis="y", visible=False)

    reference = dense_curve().dropna(subset=["val_loss"]).set_index("step")["val_loss"]
    for (short, label), color in zip(MOE[1:], PALETTE[1:]):
        path = RUNDATA / "curves" / f"a5-{short}{SUFFIX}.csv"
        if not path.exists():
            continue
        c = curve(f"a5-{short}{SUFFIX}").dropna(subset=["val_loss"])
        c = c[c["step"] >= 500]
        ref = np.interp(c["step"], reference.index, reference.to_numpy())
        ax2.plot(c["step"], c["val_loss"] - ref, color=color, lw=1.2, label=label)
    ax2.axhline(0, color=NEUTRAL, lw=0.9)
    ax2.set(
        xlabel="Update",
        ylabel="Validation loss − dense d8",
        title="Gap to dense during training",
    )
    ax2.legend(loc="upper right", fontsize=6.5)
    fig.tight_layout()
    return fig


def fig_p3_router(data: dict[str, pd.DataFrame]) -> plt.Figure:
    routers, course = data["routers"], data["course"]
    routers = routers[routers["protocol"] == "course"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    variants = [
        ("moe-learned", "Learned (LR .003)"),
        ("moe-frozen", "Frozen"),
        ("moe-balanced", "Learned + aux"),
        ("moe-full", "All four (top-4)"),
    ]
    for (short, label), color in zip(variants, PALETTE[1:]):
        r = routers[routers["run"] == short].sort_values("layer")
        if r.empty:
            continue
        ax1.plot(r["layer"], r["load_cv"], "o-", color=color, label=label)
        ax2.plot(r["layer"], r["entropy"], "o-", color=color, label=label)
    for ax, group in ((ax1, "q5_cv"), (ax2, "q5_entropy")):
        c = course[course["group"] == group]
        ax.plot(
            np.arange(1, len(c) + 1),
            c["value"],
            "o--",
            color=NEUTRAL,
            markerfacecolor="white",
            markeredgecolor=NEUTRAL,
            label="course learned (LR .006)",
        )
        ax.set_xticks(range(1, 9))
        ax.set_xlabel("Layer")
    ax1.set(ylabel="Expert-load CV", title="Load imbalance per layer")
    ax2.set(
        ylabel="Router entropy / log 4",
        title="Router entropy per layer",
        ylim=(0, 1.05),
    )
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


# ---------- P4: looping ----------

LOOPS = [
    ("dense", 1, "R = 1 (d8)"),
    ("loop-r2", 2, "R = 2"),
    ("loop-r3", 3, "R = 3"),
    ("loop-r6", 6, "R = 6"),
]


def fig_p4_loops(data: dict[str, pd.DataFrame]) -> plt.Figure:
    runs, passes = data["runs"], data["passes"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    params = [D8_PARAMS] + [
        float(runs.loc[runs["short"] == s, "parameters"].iloc[0])
        for s, _, _ in LOOPS[1:]
    ]
    losses = [dense_loss()] + [final(runs, s) for s, _, _ in LOOPS[1:]]
    ax1.plot(np.array(params) / 1e6, losses, "o-", color=PALETTE[0], label="plain loop")
    _label_points(
        ax1,
        np.array(params) / 1e6,
        losses,
        [label for _, _, label in LOOPS],
        dx=5,
        dy=2,
    )
    nr = runs[runs["short"] == "loop-norm-recall"]
    if len(nr):
        ax1.plot(
            float(nr["parameters"].iloc[0]) / 1e6,
            float(nr["final_val_loss"].iloc[0]),
            "D",
            color=PALETTE[1],
            label="R = 6 + RMSNorm + recall",
        )
    ax1.set(
        xlabel="Stored parameters (M); every model runs 8 blocks",
        ylabel="Final validation loss",
        title="Sharing blocks at fixed compute",
    )
    ax1.legend(loc="upper right")

    entries = LOOPS[1:] + [("loop-norm-recall", 6, "R = 6 + norm + recall")]
    for (short, r, label), color in zip(entries, PALETTE):
        p = passes[passes["run"] == short].sort_values("eval_passes")
        if p.empty:
            continue
        ax2.plot(p["eval_passes"] / r, p["nll"], "o-", color=color, label=label, ms=4)
    ax2.axvline(1, color=NEUTRAL, ls=":", lw=0.9)
    ax2.set(
        xlabel="Evaluation passes / training passes (m / R)",
        ylabel="Validation loss",
        title="Changing the loop count at inference",
        yscale="log",
    )
    ticks = [3.0, 3.2, 3.5, 4.0, 4.5]
    ax2.set_yticks(ticks, [f"{t:.1f}" for t in ticks])
    ax2.minorticks_off()
    ax2.legend(loc="upper right", fontsize=6.5)
    fig.tight_layout()
    return fig


def fig_p4_signals(data: dict[str, pd.DataFrame]) -> plt.Figure:
    signals = data["signals"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    entries = [
        ("dense", "d8 (unique)"),
        ("loop-r6", "R = 6"),
        ("loop-norm-recall", "R = 6 + norm + recall"),
    ]
    keys = [
        ("activation_rms", "Activation RMS"),
        ("gradient_rms", "Gradient RMS"),
        ("relative_update", "Relative update ‖Δh‖/‖h‖"),
    ]
    for (short, label), color in zip(entries, PALETTE):
        s = signals[signals["run"] == short].sort_values("application")
        for ax, (key, _) in zip(axes, keys):
            ax.plot(s["application"], s[key], "o-", color=color, ms=3.5, label=label)
    for ax, (key, title) in zip(axes, keys):
        ax.set(title=title, xlabel="Block application")
        ax.set_xticks(range(1, 9))
        if key in ("gradient_rms", "relative_update"):
            ax.set_yscale("log")
    axes[0].legend(loc="upper left", fontsize=6.5)
    fig.tight_layout()
    return fig


def fig_p4_switch(data: dict[str, pd.DataFrame]) -> plt.Figure:
    runs, course = data["runs"], data["course"]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    entries = [
        ("dense", "Dense d8 (A1, no reset)", PALETTE[0]),
        ("loop-to-unique", "Grow: loop → six unique blocks", PALETTE[2]),
        ("loop-reset", "Loop throughout (Adam reset)", PALETTE[1]),
    ]
    for short, label, color in entries:
        c = dense_curve() if short == "dense" else curve(f"a5-{short}{SUFFIX}")
        c = c.dropna(subset=["val_loss"])
        c = c[c["step"] >= 300]
        loss = dense_loss() if short == "dense" else final(runs, short)
        ax.plot(
            c["step"], c["val_loss"], color=color, lw=1.2, label=f"{label}: {loss:.4f}"
        )
    ax.axvline(4688, color=NEUTRAL, ls=":", lw=0.9)
    grow = course[course["group"] == "q2_grow"].set_index("item")["value"]
    ax.annotate(
        f"course: dense {grow['dense']:.4f}, grow {grow['grow']:.4f}, "
        f"loop {grow['loop']:.4f}",
        (0.98, 0.95),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=7,
        color=TEXT_SECONDARY,
    )
    ax.set(
        xlabel="Update (switch after update 4,688)",
        ylabel="Validation loss",
        title="Growing a looped model halfway",
        ylim=(2.9, 3.4),
    )
    ax.legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    return fig


FIGURES = {
    "p1_shapes": fig_p1,
    "p2_energy": fig_p2_energy,
    "p2_spam": fig_p2_spam,
    "p2_readout": fig_p2_readout,
    "p3_moe": fig_p3,
    "p3_router": fig_p3_router,
    "p4_loops": fig_p4_loops,
    "p4_signals": fig_p4_signals,
    "p4_switch": fig_p4_switch,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", choices=sorted(FIGURES))
    parser.add_argument("--png", help="Also write PNG previews to this directory.")
    args = parser.parse_args()
    apply_style()
    data = load()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.only or FIGURES:
        fig = FIGURES[name](data)
        fig.savefig(OUT / f"{name}.pdf")
        if args.png:
            fig.savefig(Path(args.png) / f"{name}.png", format="png", dpi=150)
        plt.close(fig)
        print(OUT / f"{name}.pdf")


if __name__ == "__main__":
    main()
