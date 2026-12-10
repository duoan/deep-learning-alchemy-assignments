"""The fast d4 preset and a runner that trains configs one after another locally."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from train import TrainConfig

RESULTS = Path("results/fast")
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
        run_name=f"fast-d4-lr{learning_rate:g}-s{model_seed}",
        wandb_tags=("fast",),
        model_dir=str(RESULTS / "ckpts"),
    )
    return replace(config, **overrides)


def _train_one(config: TrainConfig, out: Path) -> dict[str, Any]:
    import train as native
    from experiments.a2_hparam_scaling.p4_mup import read_metric_file

    name = config.run_name
    metrics = out / f"{name}.jsonl"
    # The tracker appends, so a partial file from an interrupted run goes first.
    metrics.unlink(missing_ok=True)
    started = time.perf_counter()
    native.train(config, metrics_output=metrics)
    seconds = time.perf_counter() - started
    curve = read_metric_file(metrics) if metrics.exists() else []
    last = math.ceil(config.num_train_sequences / config.batch_size) - 1
    if not curve or curve[-1]["step"] != last:
        raise RuntimeError(f"{name} stopped before update {last}")
    return dict(
        run_name=name,
        learning_rate=config.learning_rate,
        model_seed=config.model_seed,
        final_val_loss=curve[-1]["val_loss"],
        seconds=round(seconds, 1),
    )


def run_local(configs: Sequence[TrainConfig], out: Path = RESULTS) -> pd.DataFrame:
    """Train each config unless already finished; return and save the table."""
    out = Path(out)
    rows = []
    for config in configs:
        summary = out / "runs" / f"{config.run_name}.json"
        if not summary.is_file():
            row = _train_one(config, out)
            summary.parent.mkdir(parents=True, exist_ok=True)
            summary.write_text(json.dumps(row) + "\n")
        rows.append(json.loads(summary.read_text()))
        print("fast:", rows[-1], flush=True)
    table = pd.DataFrame(rows, columns=COLUMNS)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "table.csv", index=False)
    print(table.to_string(index=False))
    return table
