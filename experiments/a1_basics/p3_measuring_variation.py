from modal_train import launch_training_jobs
from train import TrainConfig

RUNS = [
    TrainConfig(
        deterministic=True,
        run_name_suffix="deterministic-reference-1",
    ),
    TrainConfig(
        deterministic=True,
        run_name_suffix="deterministic-reference-2",
    ),
]

SEEDS = (1, 2, 3)

# Each group isolates one source of run-to-run variation on the default d8 recipe.
# Deterministic kernels pin hardware noise whenever we vary only a seed.
RUNS += [TrainConfig(deterministic=True, model_seed=seed) for seed in SEEDS]
RUNS += [TrainConfig(deterministic=True, data_seed=seed) for seed in SEEDS]
# Same seeds, nondeterministic kernels: only GPU reduction order differs.
RUNS += [TrainConfig(run_name_suffix=f"nondet-rep{seed}") for seed in SEEDS]
# All three sources vary together.
RUNS += [TrainConfig(model_seed=seed, data_seed=seed) for seed in SEEDS]


def main() -> None:
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
