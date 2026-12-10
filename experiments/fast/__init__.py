"""Fast local d4 testbed: the course recipe at d4 on 102.4M tokens.

``fast_config`` trains d4 on 100,000 sequences (1,563 updates of 64) with
20 evaluations; ``run_local`` trains configs one after another and writes
``results/fast/table.csv``.

Calibration on an RTX 5070 Ti (``uv run python -m experiments.fast
calibrate``, 2026-12-09), final validation loss at model seed 42:

    LR       1e-3   2e-3   4e-3   8e-3   1.6e-2  3.2e-2
    loss    3.845  3.654  3.574  3.635  3.756   3.814

At LR 4e-3, seeds 42, 1, 2 and 3 give 3.574, 3.582, 3.598 and 3.592: the seed
standard deviation is 0.011, so treat differences below about 0.02 (2 sigma)
as noise. A run takes about 96 s once its compile is cached (140 s cold).
Results go to results/fast/ under the repository root.
"""
