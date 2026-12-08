from modal_train import launch_training_jobs
from train import TrainConfig

RUNS = [
    TrainConfig(deterministic=True),
    TrainConfig(deterministic=True, perturb_one_token=True),
    # Bitwise rerun of the baseline: any loss gap here is the noise floor
    # against which the one-token perturbation is measured.
    TrainConfig(deterministic=True, run_name_suffix="rerun"),
]


def main() -> None:
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
