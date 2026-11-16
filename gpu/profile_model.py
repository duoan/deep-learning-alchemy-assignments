"""Capture torch.profiler traces from real local model training and token data.

Run: uv run python -m gpu.profile_model
Edit CONFIG for a different model, batch size, data, or profiling window.
"""

from dataclasses import replace

import torch

from data import dclm_val_dataset
from train import TrainConfig, train
from utils import REPO_ROOT

CONFIG = TrainConfig(
    model_name="d8",
    batch_size=2,
    num_train_sequences=16,
    data_seed=None,
    val_dataset=replace(dclm_val_dataset(), sequence_limit=8),
    num_evals=1,
    stop_at_step=5,
    profile=True,
    profile_wait_steps=1,
    profile_warmup_steps=1,
    profile_active_steps=3,
    wandb_online=False,
    save_model=False,
    resume_from_checkpoint=False,
    model_dir=REPO_ROOT / "results" / "profiling" / "training",
    run_name_suffix="profile",
)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Real model GPU profiling requires a CUDA GPU.")
    train(CONFIG)


if __name__ == "__main__":
    main()
