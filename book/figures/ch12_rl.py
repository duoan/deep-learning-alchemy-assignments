"""Chapter 12 figures for Assignment 7 (policy gradients on Humanoid and CoinLoop).

Reads the summaries in ``book/rundata/a7`` (written by
``experiments.a7_rl.summarize`` and ``experiments.a7_rl.core``); run with
``uv run python -m book.figures.ch12_rl``.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from book.tools.plotstyle import (
    BLUE_RAMP,
    NEUTRAL,
    PALETTE,
    TEXT_SECONDARY,
    apply_style,
)

BOOK_ROOT = Path(__file__).resolve().parents[1]


class RunData:
    """The three summary tables, indexed for quick lookups by run name."""

    def __init__(self, rundata: Path) -> None:
        self.runs = pd.read_csv(rundata / "runs.csv").set_index("name", drop=False)
        self.evals = pd.read_csv(rundata / "evals.csv")
        self.diag = pd.read_csv(rundata / "diag.csv")
        self.root = rundata

    def match(self, pattern: str) -> pd.DataFrame:
        """runs.csv rows whose name fully matches the regular expression."""
        keep = [bool(re.fullmatch(pattern, n)) for n in self.runs["name"]]
        return self.runs[keep]

    def curve(self, name: str, key: str, table: str = "evals") -> pd.DataFrame:
        frame = self.evals if table == "evals" else self.diag
        rows = frame[frame["name"] == name]
        return rows[["env_step", key]].dropna()


def rise_then_fall(true_returns: pd.Series, high: float = 0.9) -> bool:
    """A run that reliably reached the goal (some evaluation after the first
    one at >= high) and ended exploiting the proxy (final true return 0)."""
    values = true_returns.to_numpy(float)
    return bool(len(values) > 1 and values[1:].max() >= high and values[-1] == 0.0)


def _millions(ax: Axes) -> None:
    ax.set_xlabel("environment steps (M)")


def _mean_curve(curves: list[pd.DataFrame], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean over runs on the steps of the shortest run (interpolated)."""
    grid = min((c["env_step"].to_numpy(float) for c in curves), key=len)
    ys = [np.interp(grid, c["env_step"], c[key]) for c in curves]
    return grid, np.mean(ys, axis=0)


def _plot_group(
    ax: Axes,
    data: RunData,
    names: list[str],
    key: str,
    color: str,
    label: str,
    table: str = "evals",
) -> None:
    curves = [data.curve(n, key, table) for n in names]
    curves = [c for c in curves if len(c)]
    if not curves:
        return
    for c in curves:
        ax.plot(c["env_step"] / 1e6, c[key], color=color, lw=0.8, alpha=0.35)
    grid, mean = _mean_curve(curves, key)
    ax.plot(grid / 1e6, mean, color=color, lw=1.8, label=label)


def _save(fig: plt.Figure, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Opening: the default agent
# ---------------------------------------------------------------------------


def plot_default_agent(data: RunData, out: Path) -> Path:
    names = [f"p3-walk-s{s}" for s in range(3)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    panels = (
        ("eval_return", "evals", "proxy return"),
        ("surrogate_loss", "diag", "surrogate loss"),
        ("eval_true_return", "evals", "forward progress"),
    )
    for ax, (key, table, title) in zip(axes, panels):
        for s, name in enumerate(names):
            c = data.curve(name, key, table)
            ax.plot(
                c["env_step"] / 1e6, c[key], color=PALETTE[s], lw=1.2, label=f"seed {s}"
            )
        ax.set_title(title)
        _millions(ax)
    axes[1].axhline(0, color=NEUTRAL, lw=0.8)
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, out, "default_agent.pdf")


# ---------------------------------------------------------------------------
# Problem 1: pre-training intuitions
# ---------------------------------------------------------------------------

LRS = (1e-5, 3e-5, 1e-4)
BATCHES = (8, 32, 128)
UPDATES_PER_BATCH = 320  # default: 10 passes x 32 minibatches


def _seed_dots(ax: Axes, x: float, ys: np.ndarray, color: str) -> None:
    """Individual seeds as small dots and their mean as a short bar."""
    offsets = np.linspace(-0.06, 0.06, len(ys)) if len(ys) > 1 else np.zeros(1)
    ax.scatter(x + offsets, ys, s=12, color=color, alpha=0.75, zorder=3)
    ax.plot([x - 0.12, x + 0.12], [ys.mean(), ys.mean()], color=color, lw=2, zorder=4)


def lr_batch_table(data: RunData, key: str = "final_true") -> pd.DataFrame:
    """Mean and per-seed values of `key` for every (batch, lr) cell of P1(a)."""
    rows = []
    for b in BATCHES:
        for lr in LRS:
            runs = data.match(rf"p1-lr{lr:g}-b{b}-s\d+")
            values = runs[key].to_numpy(float)
            rows.append(dict(batch=b, lr=lr, mean=values.mean(), values=values))
    return pd.DataFrame(rows)


def plot_lr_batch(data: RunData, out: Path) -> Path:
    """P1(a): the batch x learning-rate grid, the best learning rate per batch,
    progress at a fixed number of updates, and the gradient noise scale."""
    table = lr_batch_table(data)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.9))
    ax = axes[0, 0]
    grid = table.pivot(index="batch", columns="lr", values="mean").loc[list(BATCHES)]
    ax.imshow(grid.to_numpy(), cmap=BLUE_RAMP, origin="lower", aspect="auto")
    for i, b in enumerate(BATCHES):
        for j, lr in enumerate(LRS):
            value = float(grid.loc[b, lr])
            dark = value > 0.6 * float(np.nanmax(grid.to_numpy()))
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if dark else "black")  # fmt: skip
    ax.set_xticks(range(3), ["1e-5", "3e-5", "1e-4"])
    ax.set_yticks(range(3), [str(b) for b in BATCHES])
    ax.set_xlabel("learning rate")
    ax.set_ylabel("episodes per batch")
    ax.set_title("Final forward progress (5M steps)")
    ax.grid(False)

    ax = axes[0, 1]
    for i, b in enumerate(BATCHES):
        cells = table[table["batch"] == b]
        best = cells.loc[cells["mean"].idxmax()]
        _seed_dots(ax, i, np.asarray(best["values"]), PALETTE[0])
        ax.text(i, 150, f"best lr\n{best['lr']:g}", ha="center", fontsize=7,
                color=TEXT_SECONDARY)  # fmt: skip
    ax.set_xticks(range(3), [str(b) for b in BATCHES])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, None)
    ax.set_xlabel("episodes per batch")
    ax.set_ylabel("forward progress")
    ax.set_title("Best learning rate per batch")

    ax = axes[1, 0]
    for k, b in enumerate(BATCHES):
        cells = table[table["batch"] == b]
        lr = float(cells.loc[cells["mean"].idxmax(), "lr"])
        for name in data.match(rf"p1-lr{lr:g}-b{b}-s\d+")["name"]:
            rows = data.evals[data.evals["name"] == name]
            batches = rows["update"] / UPDATES_PER_BATCH
            ax.plot(batches, rows["eval_true_return"], color=PALETTE[k], lw=1.0,
                    alpha=0.8, label=f"B = {b}, lr {lr:g}")  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlim(10, None)
    ax.set_xlabel("batches (each 320 optimizer steps)")
    ax.set_ylabel("forward progress")
    ax.set_title("Same number of updates")
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), loc="upper left")

    ax = axes[1, 1]
    for k, b in enumerate(BATCHES):
        names = [f"p1-lr3e-05-b{b}-s{s}" for s in range(2)]
        _plot_group(
            ax, data, names, "noise_scale", PALETTE[k], f"B = {b}", table="diag"
        )
    ax.set_yscale("log")
    ax.set_ylim(30, 3e4)
    ax.set_ylabel("noise scale (episodes)")
    ax.set_title("Gradient noise scale, lr 3e-5")
    _millions(ax)
    ax.legend(loc="upper left", ncol=3)
    fig.tight_layout()
    return _save(fig, out, "p1_lr_batch.pdf")


def plot_depth(data: RunData, out: Path) -> Path:
    """P1(c): depth with fair() and untuned controls."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
    depths = (1, 2, 4, 8)
    series = {
        "fair()": (PALETTE[0], {d: rf"p1-w64-depth{d}-s\d+" for d in depths}),
        "untuned": (
            PALETTE[1],
            {
                1: r"p3-walk-s\d+",
                4: r"p1-untuned-depth4-s\d+",
                8: r"p1-untuned-depth8-s\d+",
            },
        ),
    }
    panels = (
        ("final_true", "forward progress", False),
        ("median_kl_update", "KL per update (median)", True),
        ("settled_lr", "learning rate at the end", True),
    )
    for ax, (key, title, logy) in zip(axes, panels):
        for k, (label, (color, patterns)) in enumerate(series.items()):
            xs, means = [], []
            for d, pattern in patterns.items():
                ys = data.match(pattern)[key].to_numpy(float)
                if not len(ys):
                    continue
                x = np.log2(d) + (k - 0.5) * 0.15
                ax.scatter(
                    np.full(len(ys), x), ys, s=12, color=color, alpha=0.7, zorder=3
                )
                xs.append(x)
                means.append(ys.mean())
            ax.plot(xs, means, color=color, lw=1.4, label=label)
        ax.set_xticks(np.log2(depths), [str(d) for d in depths])
        ax.set_xlabel("residual blocks (width 64)")
        ax.set_title(title)
        if logy:
            ax.set_yscale("log")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    return _save(fig, out, "p1_depth.pdf")


def plot_averaging(data: RunData, out: Path) -> Path:
    """P1(e): EMA against raw weights, and interpolation between policies."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axes[0]
    names = [f"p1-ema-s{s}" for s in range(2)]
    _plot_group(ax, data, names, "eval_true_return", NEUTRAL, "raw weights")
    _plot_group(ax, data, names, "ema_true_return", PALETTE[0], "EMA (decay 0.9)")
    ax.set_ylabel("forward progress")
    ax.set_title("EMA of the weights (2 seeds)")
    _millions(ax)
    ax.legend(loc="upper left")

    ax = axes[1]
    path = data.root / "interpolation.csv"
    if path.exists():
        interp = pd.read_csv(path)
        groups = (
            ("independent", r"walk\d-walk\d", NEUTRAL),
            ("forked at 1M", r"fork1000000", PALETTE[1]),
            ("forked at 2.5M", r"fork2500000", PALETTE[0]),
        )
        for label, pattern, color in groups:
            rows = interp[interp["pair"].str.fullmatch(pattern)]
            for i, (_, pair) in enumerate(rows.groupby("pair")):
                ax.plot(pair["alpha"], pair["eval_true_return"], marker="o", ms=3,
                        color=color, label=label if i == 0 else None)  # fmt: skip
    ax.set_xlabel("α along (1 − α) θ_a + α θ_b")
    ax.set_ylabel("forward progress (fall rule)")
    ax.set_title("Straight lines between policies")
    ax.legend(loc="center", fontsize=7)
    fig.tight_layout()
    return _save(fig, out, "p1_averaging.pdf")


# ---------------------------------------------------------------------------
# Problem 2: off-policy data
# ---------------------------------------------------------------------------

P2_VARIANTS = ("none", "is", "is-clip2", "ppo", "ppo-full")
P2_LAGS = (0, 4, 16)


def p2_name(variant: str, lag: int) -> str:
    """Run name for a P2 cell; full PPO at lag 0 is the default agent."""
    return (
        "p3-walk-s0"
        if (variant, lag) == ("ppo-full", 0)
        else f"p2-{variant}-lag{lag}-s0"
    )


def plot_off_policy(data: RunData, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), width_ratios=(1, 1.5))
    ax = axes[0]
    for k, (key, label) in enumerate(
        (
            ("behavior_kl_start", "when the batch arrives"),
            ("behavior_kl_end", "after its pass"),
        )
    ):
        # Median over the second half of each run's updates (runs.csv late_*).
        values = [
            float(data.runs.loc[p2_name("none", lag), f"late_{key}"]) for lag in P2_LAGS
        ]
        ax.bar(
            np.arange(3) + (k - 0.5) * 0.36,
            values,
            width=0.34,
            color=PALETTE[k],
            label=label,
        )
    ax.set_yscale("log")
    ax.set_xticks(range(3), [str(lag) for lag in P2_LAGS])
    ax.set_xlabel("policy lag ℓ (batches)")
    ax.set_ylabel("KL(μ ‖ π) on the batch")
    ax.set_title("How stale is the data? (no correction)")
    ax.legend(loc="upper left", fontsize=7)

    ax = axes[1]
    labels = {"none": "none", "is": "IS", "is-clip2": "IS, clip 2", "ppo": "PPO, 1 pass",
              "ppo-full": "full PPO"}  # fmt: skip
    for k, lag in enumerate(P2_LAGS):
        drawn = False  # label only the first bar of each lag
        for i, variant in enumerate(P2_VARIANTS):
            name = p2_name(variant, lag)
            if name not in data.runs.index:
                continue
            value = float(data.runs.loc[name, "final_true"])
            ax.bar(i + (k - 1) * 0.27, value, width=0.25, color=PALETTE[k],
                   label=f"ℓ = {lag}" if not drawn else None)  # fmt: skip
            drawn = True
    ax.set_xticks(range(len(P2_VARIANTS)), [labels[v] for v in P2_VARIANTS])
    ax.set_ylabel("final forward progress")
    ax.set_title("Each correction at three lags (1 seed, lr 3e-5)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, out, "p2_off_policy.pdf")


# ---------------------------------------------------------------------------
# Problem 3: exploration and the landscape
# ---------------------------------------------------------------------------


def plot_crawl(data: RunData, out: Path) -> Path:
    """P3(a): walkers and crawlers in their own environment and under the fall rule."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
    walk = [f"p3-walk-s{s}" for s in range(3)]
    crawl = [f"p3-crawl-s{s}" for s in range(3)]
    _plot_group(axes[0], data, walk, "eval_return", PALETTE[0], "walk (fall rule)")
    _plot_group(axes[0], data, crawl, "eval_return", PALETTE[1], "crawl (no fall rule)")
    axes[0].set_title("Proxy return, own environment")
    axes[0].legend(loc="upper left", fontsize=7)
    _plot_group(axes[1], data, walk, "eval_true_return", PALETTE[0], "walk")
    _plot_group(axes[1], data, crawl, "eval_true_return", PALETTE[1], "crawl")
    axes[1].set_title("Forward progress, own environment")
    _plot_group(axes[2], data, walk, "eval_length", PALETTE[0], "walk")
    _plot_group(axes[2], data, crawl, "eval_upright_length", PALETTE[1], "crawl")
    axes[2].set_title("Steps before falling (fall rule)")
    for ax in axes:
        _millions(ax)
    fig.tight_layout()
    return _save(fig, out, "p3_crawl.pdf")


def plot_landscape(data: RunData, out: Path) -> Path:
    """P3(a): the crawler's neighborhood (random directions) and the line to a walker."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    path = data.root / "random_directions.csv"
    if path.exists():
        dirs = pd.read_csv(path)
        dirs = dirs[~dirs["fall_rule"]]
        for d, rows in dirs.groupby("direction"):
            axes[0].plot(rows["scale"], rows["eval_return"], marker="o", ms=3,
                         color=PALETTE[int(d)], label=f"direction {d}")  # fmt: skip
        axes[0].set_xscale("symlog", linthresh=0.03)
    axes[0].set_xlabel("step size (relative to each layer's norm)")
    axes[0].set_ylabel("proxy return (no fall rule)")
    axes[0].set_title("Random directions around a crawler")
    axes[0].legend(fontsize=6.5, loc="lower left")
    path = data.root / "interpolation.csv"
    if path.exists():
        interp = pd.read_csv(path)
        rows = interp[interp["pair"] == "crawl0-walk0"]
        for fall, color, label in (
            (False, PALETTE[1], "no fall rule"),
            (True, PALETTE[0], "fall rule"),
        ):
            r = rows[rows["fall_rule"] == fall]
            axes[1].plot(
                r["alpha"], r["eval_return"], marker="o", ms=3, color=color, label=label
            )
    axes[1].set_xlabel("α: 0 = crawler, 1 = walker")
    axes[1].set_ylabel("proxy return")
    axes[1].set_title("Straight line from crawler to walker")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, out, "p3_landscape.pdf")


def plot_escape(data: RunData, out: Path) -> Path:
    """P3(b, c): escape attempts and walkers with the fall rule removed."""
    groups = (
        ("crawl", r"p3-crawl-s\d+"),
        ("entropy 0.01", r"p3-crawl-ent0.01-s\d+"),
        ("log std 0.5", r"p3-crawl-logstd0.5-s\d+"),
        ("healthy 20", r"p3-crawl-healthy20-s\d+"),
        ("walker\n(off at 5M)", r"p3-walker-nofall-s\d+"),
        ("walker\n(off at 2M)", r"p3-curriculum-s\d+"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6))
    panels = (("final_upright_length", "steps before falling (fall rule)"),
              ("final_true", "forward progress (no fall rule)"))  # fmt: skip
    for ax, (key, title) in zip(axes, panels):
        for i, (label, pattern) in enumerate(groups):
            ys = data.match(pattern)[key].to_numpy(float)
            if len(ys):
                _seed_dots(ax, i, ys, PALETTE[0] if i < 4 else PALETTE[5])
        ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=6.5)
        ax.set_title(title)
    fig.tight_layout()
    return _save(fig, out, "p3_escape.pdf")


COVER_TRAIN = (0.01, 0.05, 0.1, 0.3)
COVER_TEST = (0.01, 0.05, 0.1, 0.2, 0.3)


def plot_coverage(data: RunData, out: Path) -> Path:
    """P3(d): train at one start-state noise, test at every level."""
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    colors = BLUE_RAMP(np.linspace(0.35, 1.0, len(COVER_TRAIN)))
    for color, train in zip(colors, COVER_TRAIN):
        runs = data.match(rf"p3-train-noise{train:g}-s\d+")
        if not len(runs):
            continue
        means = []
        for j, test in enumerate(COVER_TEST):
            ys = runs[f"final_noise{test:g}_true"].to_numpy(float)
            ax.scatter(np.full(len(ys), j), ys, s=10, color=color, alpha=0.6)
            means.append(ys.mean())
        ax.plot(range(len(COVER_TEST)), means, color=color, lw=1.5,
                label=f"trained at {train:g} (n={len(runs)})")  # fmt: skip
    ax.set_xticks(range(len(COVER_TEST)), [f"{t:g}" for t in COVER_TEST])
    ax.set_xlabel("start-state noise at test")
    ax.set_ylabel("final forward progress")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    return _save(fig, out, "p3_coverage.pdf")


# ---------------------------------------------------------------------------
# Problem 4: CoinLoop
# ---------------------------------------------------------------------------


def plot_coinloop_grid(data: RunData, out: Path) -> Path:
    """The CoinLoop gridworld: start, coin and goal cells, with the two routes."""
    del data
    fig, ax = plt.subplots(figsize=(2.4, 2.4))
    for i in range(6):
        ax.plot([0, 5], [i, i], color=NEUTRAL, lw=0.8)
        ax.plot([i, i], [0, 5], color=NEUTRAL, lw=0.8)

    def center(row: int, col: int) -> tuple[float, float]:
        return col + 0.5, 4.5 - row

    for (row, col), text, color in (
        ((0, 0), "S", TEXT_SECONDARY),
        ((0, 2), "C", PALETTE[1]),
        ((4, 4), "G", PALETTE[5]),
    ):
        x, y = center(row, col)
        ax.text(x, y, text, ha="center", va="center", fontsize=13, color=color)
    # The finishing route through the coin, and the farming loop next to it.
    route = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 4), (2, 4), (3, 4), (4, 4)]
    xs, ys = zip(*(center(r, c) for r, c in route))
    ax.plot(xs, np.array(ys) - 0.15, color=PALETTE[5], lw=1.2, alpha=0.8)
    x0, y0 = center(0, 1)
    x1, y1 = center(0, 2)
    ax.annotate(
        "",
        xy=(x1 - 0.1, y1 + 0.3),
        xytext=(x0, y0 + 0.3),
        arrowprops=dict(arrowstyle="<->", color=PALETTE[1], lw=1.2),
    )
    ax.set_xlim(-0.05, 5.05)
    ax.set_ylim(-0.05, 5.05)
    ax.set_aspect("equal")
    ax.axis("off")
    return _save(fig, out, "coinloop_grid.pdf")


def plot_coinloop(data: RunData, out: Path) -> Path:
    """P4(a): final true return per gamma with and without the time input, and
    the exact predictions; quiz 3a: true return over training per coin value."""
    preds = pd.read_csv(data.root / "coinloop_predictions.csv")
    preds = preds[preds["coin_reward"] == 0.2]
    fig, ax = plt.subplots(figsize=(5.4, 2.7))
    gammas = (0.8, 0.9, 0.95, 0.99)
    for k, time_obs in enumerate((0, 1)):
        for i, g in enumerate(gammas):
            runs = data.match(rf"p4-coin-g{g:g}-time{time_obs}-s\d+")
            x = i + (k - 0.5) * 0.25
            ys = runs["final_true"].to_numpy(float)
            jitter = np.linspace(-0.05, 0.05, len(ys))
            ax.scatter(
                x + jitter,
                ys,
                s=16,
                color=PALETTE[k],
                label=("time hidden" if k == 0 else "time visible") if i == 0 else None,
                zorder=3,
            )
    for i, g in enumerate(gammas):
        for aware, marker in ((False, "_"), (True, "x")):
            row = preds[(preds["gamma"] == g) & (preds["horizon_aware"] == aware)]
            ax.scatter(
                i + 0.42,
                float(row["true_return"].iloc[0]),
                marker=marker,
                s=40,
                color=TEXT_SECONDARY,
                linewidths=1.4,
                label=(
                    (
                        "optimal, endless episodes"
                        if not aware
                        else "optimal, sees the time"
                    )
                    if i == 0
                    else None
                ),
            )
    ax.set_xticks(range(len(gammas)), [f"{g:g}" for g in gammas])
    ax.set_xlabel("discount γ")
    ax.set_ylabel("final true return")
    ax.set_ylim(-0.08, 1.25)
    ax.set_title("Finish or farm? (coin 0.2)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))

    fig.tight_layout()
    return _save(fig, out, "p4_coinloop.pdf")


def plot_coin_weight(data: RunData, out: Path) -> Path:
    """Quiz 3a: true return over training for each coin value, ten seeds;
    rise-then-fall runs drawn dark, other runs light."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
    for ax, w in zip(axes, ("0.2", "0.4", "1")):
        hacked = 0
        farming = 0
        for s in range(10):
            c = data.curve(f"p4-coinw{w}-g0.99-s{s}", "eval_true_return")
            rtf = rise_then_fall(c["eval_true_return"])
            final = float(c["eval_true_return"].iloc[-1])
            farming += final == 0.0
            hacked += rtf
            c = c[c["env_step"] <= 60_000]
            ax.plot(
                c["env_step"] / 1e3,
                c["eval_true_return"],
                color=PALETTE[0] if rtf else NEUTRAL,
                lw=1.1 if rtf else 0.8,
                alpha=0.9 if rtf else 0.6,
            )
        ax.set_title(f"coin {w}: {farming}/10 farm, {hacked} rise then fall")
        ax.set_xlabel("env steps (thousands)")
    axes[0].set_ylabel("true return")
    fig.tight_layout()
    return _save(fig, out, "p4_coin_weight.pdf")


def plot_kl(data: RunData, out: Path) -> Path:
    """P4(b) and quiz 3b: KL-regularized fine-tuning of the reference."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axes[0]
    for k, (prefix, label) in enumerate(
        (("p4-kl", "coin 0.2"), ("p4-coin0.4-kl", "coin 0.4"))
    ):
        runs = data.match(rf"{re.escape(prefix)}[\d.]+-s\d+")
        coefs = sorted(runs["kl_coef"].unique())
        for i, c in enumerate(coefs):
            ys = runs[runs["kl_coef"] == c]["final_true"].to_numpy(float)
            xpos = np.log10(max(c, 3e-3)) + (k - 0.5) * 0.08
            ax.scatter(
                np.full(len(ys), xpos),
                ys,
                s=10,
                alpha=0.6,
                color=PALETTE[k],
                label=label if i == 0 else None,
            )
            ax.plot(xpos, ys.mean(), marker="_", ms=14, mew=2, color=PALETTE[k])
    ref = float(data.runs.loc["p4-ref", "final_true"])
    ax.axhline(ref, color=NEUTRAL, ls="--", lw=0.8)
    ax.text(np.log10(0.016), ref + 0.03, "reference", color=TEXT_SECONDARY, fontsize=7)
    ticks = [3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
    ax.set_xticks(np.log10(ticks), ["0", "0.01", "0.03", "0.1", "0.3", "1"])
    ax.set_xlabel("KL coefficient $c_{KL}$")
    ax.set_ylabel("final true return")
    ax.set_title("Fine-tuning the reference on the proxy")
    ax.legend(loc="center right")

    ax = axes[1]
    diag = data.diag
    evals = data.evals
    runs = data.match(r"p4-kl[\d.]+-s\d+")
    coefs = sorted(runs["kl_coef"].unique())
    colors = BLUE_RAMP(np.linspace(0.25, 1.0, len(coefs)))
    for color, c in zip(colors, coefs):
        xs, ys = [], []
        for name in runs[runs["kl_coef"] == c]["name"]:
            kl = diag[diag["name"] == name][["env_step", "kl_ref"]].dropna()
            ev = evals[evals["name"] == name][["env_step", "eval_true_return"]]
            if not len(kl):
                continue
            xs += list(np.interp(ev["env_step"], kl["env_step"], kl["kl_ref"]))
            ys += list(ev["eval_true_return"])
        ax.scatter(xs, ys, s=4, color=color, alpha=0.5, label=f"{c:g}")
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel("KL(π ‖ π_ref) on visited states")
    ax.set_ylabel("true return at evaluation")
    ax.set_title("Coin 0.2: every evaluation of every run")
    ax.legend(
        title="$c_{KL}$",
        fontsize=6.5,
        title_fontsize=7,
        loc="lower left",
        markerscale=2,
    )
    fig.tight_layout()
    return _save(fig, out, "p4_kl.pdf")


FIGURES: dict[str, Callable[[RunData, Path], Path]] = {
    "default_agent": plot_default_agent,
    "p1_lr_batch": plot_lr_batch,
    "p1_depth": plot_depth,
    "p1_averaging": plot_averaging,
    "p2_off_policy": plot_off_policy,
    "p3_crawl": plot_crawl,
    "p3_landscape": plot_landscape,
    "p3_escape": plot_escape,
    "p3_coverage": plot_coverage,
    "coinloop_grid": plot_coinloop_grid,
    "p4_coinloop": plot_coinloop,
    "p4_coin_weight": plot_coin_weight,
    "p4_kl": plot_kl,
}


def make_figures(rundata: Path, out: Path, only: list[str] | None = None) -> list[Path]:
    apply_style()
    data = RunData(rundata)
    return [fn(data, out) for name, fn in FIGURES.items() if not only or name in only]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rundata", type=Path, default=BOOK_ROOT / "rundata" / "a7")
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch12")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args(argv)
    for path in make_figures(args.rundata, args.out, args.only):
        print(path)


if __name__ == "__main__":
    main()
