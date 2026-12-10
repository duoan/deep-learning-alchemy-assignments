"""A2 P2(c): test the LR x WD product law at 2.4576B tokens.

The product eta* * lambda* fitted on the course's supplied 153.6M-1.2288B grids
falls as roughly D^-0.59 and predicts 2.78e-4 at 2.4576B tokens, i.e. a weight
decay of 0.0927 at LR 0.003. Two baselines bracket the prediction: the best
153.6M pair reused without retuning, and LR 0.003 with WD 0.2.
"""

from modal_train import launch_training_jobs
from train import TrainConfig

NUM_TRAIN_SEQUENCES = 2_400_000  # 2.4576B tokens at 1024 tokens per sequence.

RUNS = [
    TrainConfig(
        num_train_sequences=NUM_TRAIN_SEQUENCES,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
    )
    for learning_rate, weight_decay in [
        (0.003, 0.0927),  # Product-law prediction.
        (0.0015, 1.6),  # Best 153.6M pair, not retuned.
        (0.003, 0.2),  # Best 614.4M and 1.2288B pair.
    ]
]


def main() -> None:
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
