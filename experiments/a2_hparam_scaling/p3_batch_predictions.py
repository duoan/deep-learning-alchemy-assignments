"""A2 P3.2 (c), (d): test the batch-size rules fitted on B = 8-64.

Power laws fitted to the best LR (WD 0.1) and best WD (LR 0.003) at
B = 8, 16, 32 and 64 give LR* ~ B^0.55 and WD* ~ B^0.86. We train at the
predicted values for the large batches, and remove momentum (beta1 = 0) at
the best measured pair of a small and a large batch.
"""

from modal_train import launch_training_jobs
from train import TrainConfig

# (c) Predicted LR at B = 256 (WD 0.1) and predicted WD at LR 0.003.
PREDICTIONS = [
    TrainConfig(batch_size=256, learning_rate=0.0076),
    TrainConfig(batch_size=128, weight_decay=0.36),
    TrainConfig(batch_size=256, weight_decay=0.65),
]

# (d) Momentum ablation at each batch's best measured (LR, WD) pair.
NO_MOMENTUM = [
    TrainConfig(batch_size=8, learning_rate=0.001, beta1=0.0),
    TrainConfig(batch_size=256, weight_decay=0.3, beta1=0.0),
]

RUNS = PREDICTIONS + NO_MOMENTUM


def main() -> None:
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
