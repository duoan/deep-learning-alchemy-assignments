"""The fast d4 preset and a runner that trains configs one after another locally."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from train import TrainConfig
from utils import REPO_ROOT

RESULTS = REPO_ROOT / "results" / "fast"
COLUMNS = pd.Index(
    ["run_name", "learning_rate", "model_seed", "final_val_loss", "seconds"]
)


def fast_config(
    learning_rate: float = 4e-3, model_seed: int = 42, **overrides: Any
) -> TrainConfig:
    """The course recipe at d4 on 100,000 sequences (1,563 updates of 64)."""
    config = TrainConfig(
        model_name="d4",
        learning_rate=learning_rate,
        model_seed=model_seed,
        num_train_sequences=100_000,
        batch_size=64,
        num_evals=20,
        save_model=False,
        latest_checkpoint_frequency=None,
        # repr keeps every digit, so close learning rates get distinct names.
        run_name=f"fast-d4-lr{learning_rate!r}-s{model_seed}",
        wandb_tags=("fast",),
        model_dir=str(RESULTS / "ckpts"),
    )
    return replace(config, **overrides)


def _final_loss(metrics: Path) -> float | None:
    """The last validation loss of a run the trainer marked finished, else None."""
    loss, finished = None, False
    lines = metrics.read_text().splitlines() if metrics.exists() else []
    for line in lines:
        record = json.loads(line) if line.strip() else {}
        values = record.get("metrics") or {}
        if "val_loss" in values:
            # The tracker writes nonfinite floats as the strings "NaN"/"Infinity".
            loss = float(values["val_loss"])
        if values.get("timing/finished") == 1:
            finished = True
    return loss if finished else None


def _train_one(config: TrainConfig, key: str, out: Path) -> dict[str, Any]:
    import train as native

    metrics = out / f"{key}.jsonl"
    # The tracker appends, so a partial file from an interrupted run goes first.
    metrics.unlink(missing_ok=True)
    started = time.perf_counter()
    native.train(config, metrics_output=metrics)
    seconds = time.perf_counter() - started
    loss = _final_loss(metrics)
    if loss is None:
        raise RuntimeError(f"{config.run_name} stopped before it finished")
    return dict(
        run_name=config.run_name,
        learning_rate=config.learning_rate,
        model_seed=config.model_seed,
        final_val_loss=loss,
        seconds=round(seconds, 1),
    )


def run_local(configs: Sequence[TrainConfig], out: Path = RESULTS) -> pd.DataFrame:
    """Train each config unless already finished; return and save the table."""
    from train import training_checkpoint_name

    for config in configs:
        if config.resolved_metrics_backend != "trackio":
            raise ValueError(
                f"{config.run_name}: run_local reads the trackio metrics file; "
                f"metrics backend {config.resolved_metrics_backend!r} writes none."
            )
    out = Path(out)
    rows = []
    for config in configs:
        # Keyed by the full config, so overrides that keep the run name still
        # train instead of returning another run's result.
        key = training_checkpoint_name(config)
        summary = out / "runs" / f"{key}.json"
        if not summary.is_file():
            row = _train_one(config, key, out)
            # Write then rename, so a kill mid-write never leaves a summary
            # that marks an unreadable run as finished.
            summary.parent.mkdir(parents=True, exist_ok=True)
            partial = summary.with_name(f"{summary.name}.{os.getpid()}.tmp")
            partial.write_text(json.dumps(row) + "\n")
            partial.replace(summary)
        rows.append(json.loads(summary.read_text()))
        print("fast:", rows[-1], flush=True)
    table = pd.DataFrame(rows, columns=COLUMNS)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "table.csv", index=False)
    print(table.to_string(index=False))
    return table
