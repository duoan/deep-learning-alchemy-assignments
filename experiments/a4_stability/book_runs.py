"""Core-subset A4 runs for chapters 7 and 8 of the companion book.

    uv run python -m experiments.a4_stability.book_runs

The course's reference sweeps live in a W&B project we cannot read, so we train
one run per variant at the course's LR center, plus the extra rates and new
variants that the chapter conclusions and quiz checks rely on. Every run keeps
the step-100 checkpoint for the depth/time diagnostics.
"""

import sys

from modal_train import launch_training_jobs

from .sweeps import config

P1 = [
    "d8",
    "d8-no-residual",
    "d8-no-prenorm",
    "d8-no-qknorm",
    "d8-no-rope",
    "d8-no-final-norm",
    "d8-postnorm",
    "d8-gated-residual",
    "d8-gated-attention",
    "d8-gated-norm",
]
P2 = [
    "rnn1",
    "rnn4",
    "rnn",
    "rnn-no-residual",
    "rnn-no-prenorm",
    "rnn-rope",
    "rnn-final-norm",
    "rnn-postnorm",
    "rnn-gated-residual",
    "rnn-gated-output",
    "rnn-gated-norm",
]
P3 = [
    f"{family}-{variant}"
    for family in ("d8", "rnn")
    for variant in (
        "half",
        "ema01",
        "ema09",
        "uniform",
        "attention",
        "block2",
        "block4",
    )
]

# Batch 1: every variant at its LR center (None), plus the attention-residual
# transformer at the quiz Q5(b) rate and the GRU at the middle of the Q6 grid.
BATCH1 = [(name, None) for name in P1 + P2 + P3] + [
    ("d8-attention", 0.006),
    ("gru", 0.002),
]

# Batch 2: P3(d) proposal, quiz Q5(a) whole-block skip, P4 updates on the quiz
# Q6 grid {.001, .002, .004}, and our GRU ablations and proposal.
BATCH2 = [
    ("d8-learned", None),
    ("rnn-learned", None),
    ("d8-blockskip", None),
    ("rnn", 0.002),
    ("gru", 0.004),
    ("rnn-time-residual", 0.001),
    ("rnn-norm-time-residual", 0.002),
    ("gru-fixed025", 0.004),
    ("gru-noreset", 0.004),
    ("gru-keep", 0.004),
]

BATCHES = {"1": BATCH1, "2": BATCH2}
RUNS = BATCH1 + BATCH2


# The full attention-residual transformer keeps every sublayer output alive for
# backward and runs out of memory on an 80 GB GPU at batch 64; split the batch.
MICRO_BATCHES = {"d8-attention": 2}


def configs(runs):
    return [
        config(name, lr, num_micro_batches=MICRO_BATCHES.get(name, 1))
        for name, lr in runs
    ]


def main(batch: str) -> None:
    launch_training_jobs(configs(BATCHES[batch]), wait_for_metrics=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2")
