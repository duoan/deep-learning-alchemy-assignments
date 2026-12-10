"""A2 P3.1: batch size, LR and momentum in the noisy quadratic model (CPU only).

The model is f(w) = 1/2 sum_i h_i w_i^2 with minibatch gradients
g = H w + eps, eps ~ N(0, sigma^2 I / B), trained on a fixed budget of
N = 8192 examples (N / B updates). Every LR in a sweep shares the same
initializations and noise draws, so differences between LRs are not sampling
noise. Results go to book/rundata/a2/nqm/ for the book's figures.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ADAM_EPSILON = 1e-8
EXAMPLES = 8192
SAMPLES = 512
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
SOURCE_BATCHES = (1, 2, 4, 8, 16, 32, 64)
SIGMAS = (1.0, 10.0, 100.0, 300.0)
LR_GRID = np.geomspace(1e-7, 4.0, 4 * 25 + 1)
OPTIMIZERS = ("sgd", "rmsprop", "adam")
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "book" / "rundata" / "a2" / "nqm"


@dataclass(frozen=True)
class Problem:
    """Curvatures h_i, initial variances of w_i, and gradient-noise scale."""

    curvatures: tuple[float, ...]
    init_variances: tuple[float, ...]
    sigma: float = 1.0

    def with_sigma(self, sigma: float) -> Problem:
        return Problem(self.curvatures, self.init_variances, sigma)


# The handout's 2D model: H = diag(1, 10), w_1 ~ N(0, 1), w_2 ~ N(0, 0.1).
NQM_2D = Problem(curvatures=(1.0, 10.0), init_variances=(1.0, 0.1))
# The scalar comparison: f(w) = w^2 / 2 with w_0 ~ N(0, 2).
NQM_SCALAR = Problem(curvatures=(1.0,), init_variances=(2.0,))
PROBLEMS = {"2d": NQM_2D, "scalar": NQM_SCALAR}


def _simulate(
    problem: Problem,
    optimizer: str,
    lrs: np.ndarray,
    batch_size: int,
    examples: int,
    samples: int,
    seed: int,
    beta1: float,
    beta2: float,
    momentum: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return final mean losses per LR and the mean loss curve per LR."""
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {optimizer!r}")
    if optimizer == "rmsprop":
        beta1 = 0.0
    rng = np.random.default_rng(seed)
    h = np.asarray(problem.curvatures)
    std0 = np.sqrt(np.asarray(problem.init_variances))
    lr = np.asarray(lrs, dtype=float)[:, None, None]
    w = np.broadcast_to(
        rng.standard_normal((samples, h.size)) * std0, (lr.shape[0], samples, h.size)
    ).copy()
    first = np.zeros_like(w)
    second = np.zeros_like(w)
    noise_std = problem.sigma / math.sqrt(batch_size)
    steps = examples // batch_size
    curve = np.empty((steps + 1, lr.shape[0]))
    with np.errstate(over="ignore", invalid="ignore"):
        curve[0] = (0.5 * h * w**2).sum(-1).mean(-1)
        for t in range(1, steps + 1):
            g = h * w + rng.standard_normal((samples, h.size)) * noise_std
            if optimizer == "sgd":
                first = momentum * first + g
                w = w - lr * first
            else:
                first = beta1 * first + (1 - beta1) * g
                second = beta2 * second + (1 - beta2) * g * g
                mean = first / (1 - beta1**t)
                scale = np.sqrt(second / (1 - beta2**t)) + ADAM_EPSILON
                w = w - lr * mean / scale
            curve[t] = (0.5 * h * w**2).sum(-1).mean(-1)
    curve[~np.isfinite(curve)] = math.inf
    return curve[-1], curve


def final_losses(
    problem: Problem,
    optimizer: str,
    lrs: np.ndarray,
    batch_size: int,
    examples: int = EXAMPLES,
    samples: int = SAMPLES,
    seed: int = 0,
    *,
    beta1: float = 0.9,
    beta2: float = 0.95,
    momentum: float = 0.0,
) -> np.ndarray:
    """Expected final loss E[f(w_{N/B})] for each LR; diverged runs give inf."""
    final, _ = _simulate(
        problem,
        optimizer,
        lrs,
        batch_size,
        examples,
        samples,
        seed,
        beta1,
        beta2,
        momentum,
    )
    return final


def loss_curve(
    problem: Problem,
    optimizer: str,
    lr: float,
    batch_size: int,
    *,
    beta1: float = 0.9,
    momentum: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Mean loss after each update for one LR."""
    _, curve = _simulate(
        problem,
        optimizer,
        np.array([lr]),
        batch_size,
        EXAMPLES,
        SAMPLES,
        seed,
        beta1,
        0.95,
        momentum,
    )
    return curve[:, 0]


def best_lr(lrs: np.ndarray, losses: np.ndarray) -> float:
    """Vertex of a parabola in log LR through the grid minimum and its neighbors."""
    i = int(np.argmin(losses))
    if i == 0 or i == len(lrs) - 1 or not np.all(np.isfinite(losses[i - 1 : i + 2])):
        return float(lrs[i])
    x = np.log(lrs[i - 1 : i + 2])
    a, b, _ = np.polyfit(x, losses[i - 1 : i + 2], 2)
    return float(np.exp(-b / (2 * a))) if a > 0 else float(lrs[i])


def fit_power_law(batches: np.ndarray, lrs: np.ndarray) -> tuple[float, float]:
    """Fit lr = c * B^p by least squares in log-log space; return (c, p)."""
    p, log_c = np.polyfit(np.log(batches), np.log(lrs), 1)
    return float(np.exp(log_c)), float(p)


def batch_sweep(problem: Problem, optimizer: str, *, seed: int = 0) -> pd.DataFrame:
    rows = []
    for batch in BATCHES:
        losses = final_losses(problem, optimizer, LR_GRID, batch, seed=seed)
        lr = best_lr(LR_GRID, losses)
        loss = final_losses(problem, optimizer, np.array([lr]), batch, seed=seed)[0]
        rows.append({"batch": batch, "best_lr": lr, "best_loss": loss})
    return pd.DataFrame(rows)


def transfer_test(
    sweep: pd.DataFrame, problem: Problem, optimizer: str, *, seed: int = 0
) -> dict[str, float]:
    """Fit lr*(B) on the source batches and test the prediction at B = 256."""
    source = sweep[sweep["batch"].isin(SOURCE_BATCHES)]
    c, p = fit_power_law(source["batch"].to_numpy(), source["best_lr"].to_numpy())
    predicted = c * 256**p
    loss = final_losses(problem, optimizer, np.array([predicted]), 256, seed=seed)[0]
    tuned = float(sweep.loc[sweep["batch"] == 256, "best_loss"].item())
    return {
        "c": c,
        "p": p,
        "pred_lr_256": predicted,
        "loss_at_pred_256": loss,
        "best_loss_256": tuned,
    }


def _momentum_args(optimizer: str, beta: float) -> tuple[float, float]:
    """Map one momentum value to (SGD momentum, Adam beta1) for ``optimizer``."""
    return (beta, 0.9) if optimizer == "sgd" else (0.0, beta)


def momentum_sweep(*, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Best loss per momentum value at B = 16 and 256, plus the best curves."""
    rows, curves = [], []
    settings = [("sgd", mu) for mu in (0.0, 0.9)] + [
        ("adam", beta) for beta in (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99)
    ]
    for batch in (16, 256):
        for optimizer, beta in settings:
            mu, beta1 = _momentum_args(optimizer, beta)
            losses = final_losses(
                NQM_2D, optimizer, LR_GRID, batch, seed=seed, beta1=beta1, momentum=mu
            )
            lr = best_lr(LR_GRID, losses)
            loss = final_losses(
                NQM_2D,
                optimizer,
                np.array([lr]),
                batch,
                seed=seed,
                beta1=beta1,
                momentum=mu,
            )[0]
            rows.append(
                {
                    "batch": batch,
                    "optimizer": optimizer,
                    "beta": beta,
                    "best_lr": lr,
                    "best_loss": loss,
                }
            )
    table = pd.DataFrame(rows)
    for batch, optimizer in (
        table[["batch", "optimizer"]].drop_duplicates().itertuples(index=False)
    ):
        group = table[(table["batch"] == batch) & (table["optimizer"] == optimizer)]
        for _, row in group.loc[
            [group["best_loss"].idxmin(), group["beta"].idxmin()]
        ].iterrows():
            mu, beta1 = _momentum_args(str(optimizer), float(row["beta"]))
            curve = loss_curve(
                NQM_2D,
                str(optimizer),
                float(row["best_lr"]),
                int(batch),
                beta1=beta1,
                momentum=mu,
                seed=seed,
            )
            steps = np.unique(np.geomspace(1, len(curve) - 1, 120).astype(int))
            curves += [
                {
                    "batch": batch,
                    "optimizer": optimizer,
                    "beta": row["beta"],
                    "step": s,
                    "loss": curve[s],
                }
                for s in steps
            ]
    return table, pd.DataFrame(curves).drop_duplicates()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    sweeps, fits = [], []
    for name, base in PROBLEMS.items():
        for sigma in SIGMAS:
            problem = base.with_sigma(sigma)
            for optimizer in OPTIMIZERS:
                sweep = batch_sweep(problem, optimizer)
                sweeps.append(
                    sweep.assign(problem=name, sigma=sigma, optimizer=optimizer)
                )
                fits.append(
                    {
                        "problem": name,
                        "sigma": sigma,
                        "optimizer": optimizer,
                        **transfer_test(sweep, problem, optimizer),
                    }
                )
                print(f"{name} sigma={sigma:g} {optimizer}: p={fits[-1]['p']:.3f}")
    pd.concat(sweeps).to_csv(args.out / "batch_sweeps.csv", index=False)
    pd.DataFrame(fits).to_csv(args.out / "power_law_fits.csv", index=False)
    table, curves = momentum_sweep()
    table.to_csv(args.out / "momentum.csv", index=False)
    curves.to_csv(args.out / "momentum_curves.csv", index=False)


if __name__ == "__main__":
    main()
