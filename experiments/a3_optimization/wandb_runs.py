"""Fetch logged curves from local Trackio or W&B for plotting.

    from experiments.a3_optimization.wandb_runs import load_runs
    runs = load_runs("a3-river-valley", keys=("val_loss", "val_ema0.99_loss", "learning_rate"))
    for run in runs:
        steps, losses = run["history"]["val_loss"]
"""

from collections.abc import Iterable
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from metrics.runs import find_runs

DEFAULT_KEYS = ("train_loss", "val_loss", "learning_rate")


class PlotRun(TypedDict):
    name: str
    state: str
    url: str
    config: dict[str, object]
    history: dict[str, tuple[NDArray[np.intp | np.float64], NDArray[np.float64]]]


def load_runs(
    tag: str, keys: Iterable[str] = DEFAULT_KEYS, *, finished_only: bool = False
) -> list[PlotRun]:
    """Latest run per name with this tag; history maps key -> (steps, values)."""
    runs = find_runs(tag=tag)
    latest = {}
    for run in runs:
        if finished_only and run.state != "finished":
            continue
        if run.name not in latest or run.created_at > latest[run.name].created_at:
            latest[run.name] = run
    loaded: list[PlotRun] = []
    for name, run in sorted(latest.items()):
        history = {}
        for key in keys:
            points = run.series(key)
            steps = np.array([step + 1 for step, _ in points])
            values = np.array([value for _, value in points], dtype=float)
            history[key] = (steps, values)
        loaded.append(
            dict(
                name=name,
                state=run.state,
                url=run.url,
                config=dict(run.config),
                history=history,
            )
        )
    return loaded
