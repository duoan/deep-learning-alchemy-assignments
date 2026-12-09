"""A2 P3.2: how the best LR and WD move with batch size at 614.4M tokens.

Our A1 runs already cover WD 0.1 LR ladders at B = 16-256 and WD sweeps at
LR 0.003 for B = 16, 64 and 256. These runs fill in the small-batch end. The
WD hypothesis is tested at LR 0.003 (the handout uses 0.0015) so the A1 WD
sweeps can be reused.
"""

from modal_train import launch_training_jobs
from train import TrainConfig

# (a) LR sweep at WD 0.1.
LR_SWEEP = [
    TrainConfig(batch_size=8, learning_rate=lr) for lr in (0.0003, 0.001, 0.003)
] + [TrainConfig(batch_size=32, learning_rate=lr) for lr in (0.001, 0.009)]

# (b-ii) WD sweep at a fixed LR of 0.003.
WD_SWEEP = [TrainConfig(batch_size=8, weight_decay=wd) for wd in (0.01, 0.03)] + [
    TrainConfig(batch_size=32, weight_decay=wd) for wd in (0.03, 0.3)
]

RUNS = LR_SWEEP + WD_SWEEP


def main() -> None:
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
