"""Calibrate the fast d4 preset: the best learning rate and the seed noise floor."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .recipe import RESULTS, fast_config, run_local

LEARNING_RATES = (1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2)
SEEDS = (1, 2, 3)
BASE_SEED = 42


def best_learning_rate(table: pd.DataFrame) -> float:
    """The learning rate with the lowest finite loss at the base seed."""
    losses = pd.to_numeric(table["final_val_loss"], errors="coerce")
    rows = table[(table["model_seed"] == BASE_SEED) & np.isfinite(losses)]
    if rows.empty:
        raise ValueError("Every learning rate diverged.")
    return float(rows.loc[rows["final_val_loss"].idxmin(), "learning_rate"])


def noise(table: pd.DataFrame, learning_rate: float) -> float:
    """Sample standard deviation of the final loss over every seed at one LR."""
    losses = table.loc[table["learning_rate"] == learning_rate, "final_val_loss"]
    losses = pd.to_numeric(losses, errors="coerce")
    if not np.isfinite(losses).all():
        raise ValueError(f"A seed diverged at learning rate {learning_rate:g}.")
    return float(losses.std(ddof=1))


def summary(sweep: pd.DataFrame, seeds: pd.DataFrame) -> dict[str, float]:
    """Best LR, seed noise, and run time over the distinct runs of a round."""
    best = best_learning_rate(sweep)
    sigma = noise(seeds, best)
    # The best LR's base-seed run appears in both tables; the median keeps the
    # first run's cold compile from inflating the time.
    runs = pd.concat([sweep, seeds]).drop_duplicates("run_name")
    return dict(
        best_learning_rate=best,
        seed_std=sigma,
        two_sigma=2 * sigma,
        runs=len(runs),
        median_seconds=float(runs["seconds"].median()),
    )


def calibrate() -> dict[str, float]:
    sweep = run_local([fast_config(lr, BASE_SEED) for lr in LEARNING_RATES])
    best = best_learning_rate(sweep)
    seeds = run_local([fast_config(best, seed) for seed in (BASE_SEED, *SEEDS)])
    result = summary(sweep, seeds)
    (RESULTS / "calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    print("calibration:", result)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m experiments.fast")
    parser.add_argument("command", choices=["calibrate"])
    parser.parse_args(argv)
    calibrate()
