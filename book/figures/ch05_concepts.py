"""Chapter 5 concept figure: SGD in a toy river valley.

The loss is L(x, y) = 0.5 * h * (y - r(x))^2 + v(x): a steep valley of
curvature h across the river (y) and a gentle downhill slope v(x) along it.
Gradient noise only enters across the valley, as in the noisy quadratic model.
A constant learning rate keeps the iterate bouncing on the valley walls; a
final decay or an average of the iterates reveals the progress made along the
river. Run with ``uv run python -m book.figures.ch05_concepts``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from book.tools.plotstyle import NEUTRAL, PALETTE, TEXT_SECONDARY, apply_style

BOOK_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Valley:
    """A curved valley y = r(x) with a slow descent v(x) along it."""

    h: float = 40.0  # curvature across the valley
    slope: float = 0.6  # scale of the descent along the river
    bend: float = 0.25  # amplitude of the river's meander
    noise: float = 1.5  # gradient noise across the valley

    def river(self, x: np.ndarray) -> np.ndarray:
        return self.bend * np.sin(1.5 * x)

    def river_slope(self, x: np.ndarray) -> np.ndarray:
        return 1.5 * self.bend * np.cos(1.5 * x)

    def along(self, x: np.ndarray) -> np.ndarray:
        """Loss at the river bottom: decreases slowly with x and flattens out."""
        return self.slope * np.exp(-0.5 * x)

    def loss(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 0.5 * self.h * (y - self.river(x)) ** 2 + self.along(x)

    def grad(self, x: float, y: float) -> tuple[float, float]:
        gap = y - float(self.river(np.asarray(x)))
        gx = -self.h * gap * float(self.river_slope(np.asarray(x)))
        gx += -0.5 * float(self.along(np.asarray(x)))
        return gx, self.h * gap


def simulate(
    valley: Valley, lrs: np.ndarray, seed: int = 0, ema: float = 0.98
) -> dict[str, np.ndarray]:
    """SGD from (0, 0.3) with one learning rate per step; also tracks an EMA."""
    rng = np.random.default_rng(seed)
    x, y = 0.0, 0.3
    ex, ey = x, y
    xs, ys, exs, eys = [], [], [], []
    for lr in lrs:
        gx, gy = valley.grad(x, y)
        gy += valley.noise * rng.standard_normal()
        x, y = x - lr * gx, y - lr * gy
        ex, ey = ema * ex + (1 - ema) * x, ema * ey + (1 - ema) * y
        xs.append(x)
        ys.append(y)
        exs.append(ex)
        eys.append(ey)
    out = {k: np.asarray(v) for k, v in dict(x=xs, y=ys, ex=exs, ey=eys).items()}
    out["loss"] = valley.loss(out["x"], out["y"])
    out["ema_loss"] = valley.loss(out["ex"], out["ey"])
    return out


def running_mean(values: np.ndarray, window: int = 50) -> np.ndarray:
    """Trailing mean, so the curve shows the expected loss rather than single steps."""
    csum = np.cumsum(np.insert(values, 0, 0.0))
    out = np.empty_like(values)
    for i in range(len(values)):
        lo = max(0, i + 1 - window)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def schedules(steps: int, peak: float, decay_from: float) -> dict[str, np.ndarray]:
    """Constant LR and WSD (linear decay to zero over the final fraction)."""
    constant = np.full(steps, peak)
    start = int(steps * (1 - decay_from))
    wsd = constant.copy()
    wsd[start:] = peak * np.linspace(1, 0, steps - start)
    return {"constant": constant, "wsd": wsd}


def plot_river_toy(out: Path) -> Path:
    valley = Valley()
    steps, peak = 1500, 0.04
    lrs = schedules(steps, peak, decay_from=0.2)
    const = simulate(valley, lrs["constant"])
    wsd = simulate(valley, lrs["wsd"])
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 2.9), width_ratios=[1.15, 1])

    gx, gy = np.meshgrid(np.linspace(-0.3, 4.8, 300), np.linspace(-0.9, 0.9, 200))
    levels = np.quantile(valley.loss(gx, gy), np.linspace(0.02, 0.9, 12))
    ax0.contour(
        gx, gy, valley.loss(gx, gy), levels=levels, colors=NEUTRAL, linewidths=0.5
    )
    river_x = np.linspace(-0.3, 4.8, 200)
    ax0.plot(river_x, valley.river(river_x), color=TEXT_SECONDARY, lw=1, ls="--")
    first = slice(0, 600)
    ax0.plot(const["x"][first], const["y"][first], color=PALETTE[0], lw=0.6, alpha=0.8)
    ax0.plot(wsd["x"][1200:], wsd["y"][1200:], color=PALETTE[1], lw=1.0)
    ax0.plot(const["ex"][first], const["ey"][first], color=PALETTE[2], lw=1.4)
    ax0.annotate(
        "river",
        (3.5, float(valley.river(np.asarray(3.5)))),
        (3.6, -0.7),
        color=TEXT_SECONDARY,
        arrowprops={"arrowstyle": "-", "color": NEUTRAL},
    )
    ax0.set_xlabel("x (along the river)")
    ax0.set_ylabel("y (across the valley)")
    ax0.set_title("Iterates on the loss contours")
    ax0.grid(False)
    ax0.legend(
        handles=[
            plt.Line2D(
                [],
                [],
                color=PALETTE[0],
                lw=1.5,
                label="SGD, constant LR (first 600 steps)",
            ),
            plt.Line2D([], [], color=PALETTE[2], lw=1.4, label="EMA of those iterates"),
            plt.Line2D([], [], color=PALETTE[1], lw=1.5, label="WSD, decay phase"),
        ],
        loc="lower left",
        fontsize=6.5,
    )

    t = np.arange(1, steps + 1)
    decay = t > steps * 0.78
    ax1.plot(
        t, running_mean(const["loss"]), color=PALETTE[0], lw=1, label="SGD, constant LR"
    )
    ax1.plot(
        t[decay],
        running_mean(wsd["loss"])[decay],
        color=PALETTE[1],
        lw=1.2,
        label="same run with a decay over the last 20%",
    )
    ax1.plot(
        t,
        const["ema_loss"],
        color=PALETTE[2],
        lw=1.4,
        label="EMA of the constant-LR iterates",
    )
    ax1.plot(
        t,
        valley.along(const["x"]),
        color=TEXT_SECONDARY,
        lw=1,
        ls="--",
        label="loss at the river bottom below the iterate",
    )
    ax1.axvspan(steps * 0.8, steps, color="#f0f0f0", zorder=0)
    ax1.set_yscale("log")
    ax1.set_ylim(0.03, 0.8)
    ax1.set_xlabel("step")
    ax1.set_ylabel("loss")
    ax1.set_title("Loss over training")
    ax1.legend(loc="lower left", fontsize=6.5)
    fig.tight_layout()
    path = out / "river_toy.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_figures(out_dir: Path) -> list[Path]:
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    return [plot_river_toy(out_dir)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BOOK_ROOT / "figures" / "ch05")
    args = parser.parse_args(argv)
    for path in make_figures(args.out):
        print(path)


if __name__ == "__main__":
    main()
