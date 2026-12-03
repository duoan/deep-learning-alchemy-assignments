import argparse
from collections.abc import Iterable

from modal_train import launch_training_jobs
from train import TrainConfig, training_checkpoint_name


def _dedupe_runs(configs: Iterable[TrainConfig]) -> list[TrainConfig]:
    """Deduplicate configs by checkpoint hash while preserving definition order."""
    seen: set[str] = set()
    unique_runs: list[TrainConfig] = []
    for config in configs:
        key = training_checkpoint_name(config)
        if key in seen:
            continue
        seen.add(key)
        unique_runs.append(config)
    return unique_runs


# ---------------------------------------------------------------------------
# Baseline: standard d8 training recipe (compute-matched:
# num_train_sequences=600_000, num_epochs=1.0).
# Defaults: lr=0.003, batch_size=64, weight_decay=0.1, warmup_percent=0.01,
#           lr_schedule="linear", beta1=0.9, beta2=0.95, grad_norm=1.0
# ---------------------------------------------------------------------------
BASELINE_RUNS = [
    TrainConfig(),
]


# ---------------------------------------------------------------------------
# Problem 1(a): 1D log-scale sweeps (~15 runs; 17 unique runs including baseline)
# Goal: Vary each core hyperparameter individually along a log axis while
#       holding the rest at their d8 defaults to map valid ranges and loss shapes.
# ---------------------------------------------------------------------------
PART_A_RUNS = _dedupe_runs(
    [
        # 1. Learning rate (3x log grid centered at default 0.003)
        *[TrainConfig(learning_rate=lr) for lr in (0.0003, 0.001, 0.003, 0.009, 0.027)],
        # 2. Batch size (2x log grid centered at 64; keep <= 256 for num_micro_batches=1)
        *[TrainConfig(batch_size=bs) for bs in (16, 32, 64, 128, 256)],
        # 3. Weight decay (~3x log grid centered at 0.1, plus 0.0)
        *[TrainConfig(weight_decay=wd) for wd in (0.0, 0.03, 0.1, 0.3, 1.0)],
        # 4. Warmup fraction (~3x log grid centered at 0.01, plus 0.0)
        *[
            TrainConfig(warmup_percent=warmup)
            for warmup in (0.0, 0.003, 0.01, 0.03, 0.1)
        ],
    ]
)


# ---------------------------------------------------------------------------
# Problem 1(b): Paired hyperparameter co-variation sweeps (20 new unique runs)
# Goal: Identify coupled pairs among (warmup, batch_size, learning_rate,
#       weight_decay) and understand how changing one shifts the optimum of another.
# ---------------------------------------------------------------------------
PART_B_RUNS = _dedupe_runs(
    [
        # 1. batch_size x learning_rate: test LR scaling across batch sizes (covers p.6 grid)
        *[
            TrainConfig(batch_size=bs, learning_rate=lr)
            for bs in (16, 64, 128, 256)
            for lr in (0.001, 0.003, 0.009)
        ],
        # 2. learning_rate x weight_decay: test coupling between step size and decay
        *[
            TrainConfig(learning_rate=lr, weight_decay=wd)
            for lr in (0.001, 0.003, 0.009)
            for wd in (0.03, 0.1, 0.3, 1.0)
        ],
        # 3. learning_rate x warmup_percent: test whether higher LR needs longer warmup
        *[
            TrainConfig(learning_rate=lr, warmup_percent=warmup)
            for lr in (0.003, 0.009, 0.027)
            for warmup in (0.0, 0.01, 0.1)
        ],
        # 4. batch_size x weight_decay: test decay sensitivity under different batch noise
        *[
            TrainConfig(batch_size=bs, weight_decay=wd)
            for bs in (16, 256)
            for wd in (0.03, 0.3)
        ],
    ]
)


# ---------------------------------------------------------------------------
# Problem 1(c): LR scheduler and optimizer interactions (18 new unique runs; target 15-20)
# Goal: Explore how lr_schedule interacts with learning_rate, warmup, and
#       weight_decay, plus additional optimizer hyperparameters (beta1, beta2, grad_norm).
# ---------------------------------------------------------------------------
PART_C_RUNS = _dedupe_runs(
    [
        # 1. lr_schedule x learning_rate: compare cos, constant, and wsd0.2 against linear
        *[
            TrainConfig(lr_schedule=schedule, learning_rate=lr)
            for schedule in ("cos", "constant", "wsd0.2")
            for lr in (0.001, 0.003, 0.009)
        ],
        # 2. WSD schedule interactions with warmup and weight decay
        TrainConfig(lr_schedule="wsd0.2", warmup_percent=0.0),
        TrainConfig(lr_schedule="wsd0.2", warmup_percent=0.1),
        TrainConfig(lr_schedule="wsd0.2", weight_decay=0.3),
        # 3. Additional optimizer hyperparameters: AdamW beta1/beta2 and gradient clipping
        TrainConfig(beta1=0.8),
        TrainConfig(beta1=0.95),
        TrainConfig(beta2=0.99),
        TrainConfig(beta2=0.999),
        TrainConfig(grad_norm=0.5),
        TrainConfig(grad_norm=None),
    ]
)


# Combined deduplicated sweep across all Problem 1 parts (55 unique runs total)
RUNS = _dedupe_runs([*BASELINE_RUNS, *PART_A_RUNS, *PART_B_RUNS, *PART_C_RUNS])

RUN_GROUPS: dict[str, list[TrainConfig]] = {
    "all": RUNS,
    "baseline": BASELINE_RUNS,
    "a": PART_A_RUNS,
    "b": PART_B_RUNS,
    "c": PART_C_RUNS,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the hyperparameter experiments.")
    parser.add_argument(
        "--local", action="store_true", help="Train sequentially on local CUDA."
    )
    parser.add_argument(
        "--part",
        choices=("all", "baseline", "a", "b", "c"),
        default="all",
        help="Select a subset of Problem 1 runs to launch.",
    )
    args = parser.parse_args()
    launch_training_jobs(RUN_GROUPS[args.part], local=args.local)


if __name__ == "__main__":
    main()
