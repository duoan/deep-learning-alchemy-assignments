import argparse
from collections.abc import Iterable, Mapping
from dataclasses import replace

from modal_train import launch_training_jobs
from train import TrainConfig, training_checkpoint_name


def _tag_and_dedupe(groups: Mapping[str, Iterable[TrainConfig]]) -> list[TrainConfig]:
    """Tag configs with metrics_group and deduplicate by checkpoint hash."""
    seen: set[str] = set()
    unique_runs: list[TrainConfig] = []
    for group_name, configs in groups.items():
        for config in configs:
            key = training_checkpoint_name(config)
            if key in seen:
                continue
            seen.add(key)
            unique_runs.append(
                replace(config, metrics_group=group_name)
                if config.metrics_group is None
                else config
            )
    return unique_runs


# ---------------------------------------------------------------------------
# Problem 1 ablation groups (55 unique runs total across all parts)
# Defaults: lr=0.003, batch_size=64, weight_decay=0.1, warmup_percent=0.01,
#           lr_schedule="linear", beta1=0.9, beta2=0.95, grad_norm=1.0
# ---------------------------------------------------------------------------
ABLATION_GROUPS: dict[str, list[TrainConfig]] = {
    "00_baseline": [TrainConfig()],
    # Problem 1(a): 1D log-scale sweeps (16 non-default runs; 17 with baseline)
    "1a_lr": [TrainConfig(learning_rate=lr) for lr in (0.0003, 0.001, 0.009, 0.027)],
    "1a_batch_size": [TrainConfig(batch_size=bs) for bs in (16, 32, 128, 256)],
    "1a_weight_decay": [TrainConfig(weight_decay=wd) for wd in (0.0, 0.03, 0.3, 1.0)],
    "1a_warmup": [
        TrainConfig(warmup_percent=warmup) for warmup in (0.0, 0.003, 0.03, 0.1)
    ],
    # Problem 1(b): Paired hyperparameter co-variation sweeps (20 new unique runs)
    "1b_bs_x_lr": [
        TrainConfig(batch_size=bs, learning_rate=lr)
        for bs in (16, 64, 128, 256)
        for lr in (0.001, 0.003, 0.009)
    ],
    "1b_lr_x_wd": [
        TrainConfig(learning_rate=lr, weight_decay=wd)
        for lr in (0.001, 0.003, 0.009)
        for wd in (0.03, 0.1, 0.3, 1.0)
    ],
    "1b_lr_x_warmup": [
        TrainConfig(learning_rate=lr, warmup_percent=warmup)
        for lr in (0.003, 0.009, 0.027)
        for warmup in (0.0, 0.01, 0.1)
    ],
    "1b_bs_x_wd": [
        TrainConfig(
            batch_size=bs,
            weight_decay=wd,
            num_micro_batches=2 if bs == 256 else 1,
            torch_compile_mode="default" if bs == 256 else "reduce-overhead",
        )
        for bs in (16, 256)
        for wd in (0.03, 0.3)
    ],
    # Problem 1(c): LR scheduler and optimizer interactions (18 new unique runs)
    "1c_schedule_x_lr": [
        TrainConfig(lr_schedule=schedule, learning_rate=lr)
        for schedule in ("cos", "constant", "wsd0.2")
        for lr in (0.001, 0.003, 0.009)
    ],
    "1c_wsd_interactions": [
        TrainConfig(lr_schedule="wsd0.2", warmup_percent=0.0),
        TrainConfig(lr_schedule="wsd0.2", warmup_percent=0.1),
        TrainConfig(lr_schedule="wsd0.2", weight_decay=0.3),
    ],
    "1c_optimizer": [
        TrainConfig(beta1=0.8),
        TrainConfig(beta1=0.95),
        TrainConfig(beta2=0.99),
        TrainConfig(beta2=0.999),
        TrainConfig(grad_norm=0.5),
        TrainConfig(grad_norm=None),
    ],
}

BASELINE_RUNS = _tag_and_dedupe({"00_baseline": ABLATION_GROUPS["00_baseline"]})
PART_A_RUNS = _tag_and_dedupe(
    {
        name: ABLATION_GROUPS[name]
        for name in (
            "00_baseline",
            "1a_lr",
            "1a_batch_size",
            "1a_weight_decay",
            "1a_warmup",
        )
    }
)
PART_B_RUNS = _tag_and_dedupe(
    {
        name: ABLATION_GROUPS[name]
        for name in ("1b_bs_x_lr", "1b_lr_x_wd", "1b_lr_x_warmup", "1b_bs_x_wd")
    }
)
PART_C_RUNS = _tag_and_dedupe(
    {
        name: ABLATION_GROUPS[name]
        for name in ("1c_schedule_x_lr", "1c_wsd_interactions", "1c_optimizer")
    }
)

# Combined deduplicated sweep across all Problem 1 parts (55 unique runs total)
RUNS = _tag_and_dedupe(ABLATION_GROUPS)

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
