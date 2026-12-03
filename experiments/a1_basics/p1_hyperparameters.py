import argparse

from modal_train import launch_training_jobs
from train import TrainConfig

RUNS = [
    TrainConfig(),
]


# TODO: Design individual sweeps, paired sweeps, and scheduler comparisons.


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the hyperparameter experiments.")
    parser.add_argument(
        "--local", action="store_true", help="Train sequentially on local CUDA."
    )
    args = parser.parse_args()
    launch_training_jobs(RUNS, local=args.local)


if __name__ == "__main__":
    main()
