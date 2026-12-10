"""A2 P1(d): does Hyperball's best LR extrapolate more regularly than AdamW's?

A power law fitted to the course's supplied Hyperball sweeps at 153.6M-614.4M
tokens predicts an optimal LR of 0.0114 at 1.2288B tokens. We train at the
prediction and at one point on each side.
"""

from modal_train import launch_training_jobs
from train import TrainConfig

NUM_TRAIN_SEQUENCES = 1_200_000  # 1.2288B tokens at 1024 tokens per sequence.

RUNS = [
    TrainConfig(
        optimizer_name="hyperball",
        weight_decay=0.0,
        num_train_sequences=NUM_TRAIN_SEQUENCES,
        learning_rate=learning_rate,
    )
    for learning_rate in (0.008, 0.0114, 0.016)
]


def main() -> None:
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
