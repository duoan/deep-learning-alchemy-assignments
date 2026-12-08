"""Child-process training entrypoint for external CUPTI capture."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

from train import TrainConfig, train


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m profiling.cupti_train <config.pkl>")
    config_path = Path(sys.argv[1])
    config = pickle.loads(config_path.read_bytes())
    if not isinstance(config, TrainConfig):
        raise TypeError(
            f"Expected TrainConfig in {config_path}, got {type(config).__name__}."
        )
    try:
        train(config, raise_on_interrupt=True)
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
