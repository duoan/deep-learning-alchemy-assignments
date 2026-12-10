"""The core subset of Assignment 3 that the companion book (chapters 5 and 6) runs.

Each stage launches detached Modal jobs and returns. Run the stages from the
repository root; P1 and P4 stages depend on earlier ones finishing first:

    uv run python -m experiments.a3_optimization.book_core p1-prefix
    uv run python -m experiments.a3_optimization.book_core p1-branches   # after p1-prefix
    uv run python -m experiments.a3_optimization.book_core p1-measure    # after p1-branches
    uv run python -m experiments.a3_optimization.book_core p2
    uv run python -m experiments.a3_optimization.book_core p3
    uv run python -m experiments.a3_optimization.book_core p4-train
    uv run python -m experiments.a3_optimization.book_core p4-measure    # after p4-train
    uv run python -m experiments.a3_optimization.book_core p4-fetch

The course's Problem 4 checkpoints live on a course-only volume, so p4-train
trains our own AdamW and SGDM runs with model and optimizer state kept at the
same 13 steps. Several runs mirror the quiz diffs (Quiz 3, Appendix A) so the
book can check the answer key against its own data.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from experiments.a3_optimization import p1_mode_connectivity as p1
from experiments.a3_optimization import p2_river_valley as p2
from experiments.a3_optimization import p3_edge_of_stability as p3
from experiments.a3_optimization.hessian_checkpoints import FINAL_STEP, STEPS
from model_config import depth_model_config
from train import TrainConfig, training_checkpoint_name

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# ---------- Problem 1: mode connectivity ----------
# The full (x, y) grid at LR .003, plus the quiz's LR .01 sweep (Q1(a)) at x = 100, 250.
LR01 = replace(p1.BASE, learning_rate=0.01)
LR01_PREFIX_STEPS = (100, 250)
LR01_BRANCHES = {
    x: [p1.branch(x, seed, base=LR01) for seed in p1.BRANCH_ORDER_SEEDS]
    for x in LR01_PREFIX_STEPS
}


def lr01_pairs():
    """((run_a, step), (run_b, step)) for every LR .01 cell."""
    return [
        (
            (training_checkpoint_name(a), x + y),
            (training_checkpoint_name(b), x + y),
        )
        for x, (a, b) in LR01_BRANCHES.items()
        for y in p1.BRANCH_STEPS
    ]


P1_PREFIXES = [p1.PREFIX, p1.prefix_for(LR01)]
P1_BRANCHES = [run for runs in p1.BRANCHES.values() for run in runs] + [
    run for runs in LR01_BRANCHES.values() for run in runs
]

# ---------- Problem 2: river valley ----------
TAG2 = p2.EXPERIMENT_KEY
EMA = p2.EMA_DECAYS
P2_RUNS = [
    # (a), (b): four schedules with evaluation-only EMAs; wsd0.2 is also the (c) control.
    *p2.SCHEDULE_RUNS,
    # (c): the starter dip and the quiz's shallow, long dip with the same LR area (Q4(a)).
    *p2.REWARM_RUNS,
    TrainConfig(
        lr_schedule="wsd0.2", lr_dip=(0.35, 0.45, 0.55, 0.55), wandb_tags=(TAG2,)
    ),
    # (d): horizon-free schedules, and linear schedules tuned to 25% and 50% budgets.
    *p2.HORIZON_FREE_RUNS,
    *(
        TrainConfig(num_train_sequences=n, wandb_tags=(TAG2,))
        for n in (150_000, 300_000)
    ),
]
# Q3: constant LR at half and twice the peak with EMAs, and wsd0.5 with EMAs. Launched
# only when GPUs are free (stage p2-quiz); the book falls back to the answer slides.
P2_QUIZ_RUNS = [
    *(
        TrainConfig(
            lr_schedule="wsd0.0", learning_rate=lr, ema_decays=EMA, wandb_tags=(TAG2,)
        )
        for lr in (1.5e-3, 6e-3)
    ),
    TrainConfig(lr_schedule="wsd0.5", ema_decays=EMA, wandb_tags=(TAG2,)),
]

# ---------- Problem 3: edge of stability ----------
P3_RUNS = [
    # (a) i and ii: the clean case, then halving and doubling eta at update 750.
    p3.full_batch(32, 1500, learning_rate=0.01),
    p3.full_batch(32, 1500, learning_rate=0.01, lr_schedule="step750x0.5"),
    p3.full_batch(32, 1500, learning_rate=0.01, lr_schedule="step750x2"),
    # (c) and Q5(a): more sequences at a large step size.
    p3.full_batch(256, 1500, learning_rate=0.2),
    # (c) and Q5(b): the clean case at depth 4 and 16, width 512 at every depth.
    *(
        p3.full_batch(
            32,
            1500,
            learning_rate=0.01,
            model_config=replace(
                depth_model_config(8), name=f"d{depth}w512", num_hidden_layers=depth
            ),
        )
        for depth in (4, 16)
    ),
    # (b): the minibatch recipe; (c): a 4x larger batch and a 3x smaller peak LR.
    p3.minibatch(),
    p3.minibatch(batch_size=256),
    p3.minibatch(learning_rate=1e-3),
]

# ---------- Problem 4: inside the Hessian ----------
TAG4 = "a3-inside-the-hessian"
KEPT = tuple(step for step in STEPS if step > 0)
ADAMW = TrainConfig(keep_checkpoint_steps=KEPT, wandb_tags=(TAG4,))
SGDM = TrainConfig(
    optimizer_name="sgd",
    learning_rate=1.0,
    weight_decay=0.0,
    keep_checkpoint_steps=KEPT,
    wandb_tags=(TAG4,),
)
P4_RUNS = [ADAMW, SGDM]

# Existing runs on our volume (A1 weight decay sweeps) for (b) and Q6: the default
# recipe at weight decay 0 and 0.3, and Q6(b)'s runs S (peak LR .001, weight decay .3)
# and, approximately, T.
WD_RUNS = {
    "wd0": "model-d8-lr0.003-tok614M-wd0.0-d21d15ee21bfe016",
    "wd0.3": "model-d8-lr0.003-tok614M-wd0.3-51817934bde9bb4e",
    "lr0.001-wd0.3": "model-d8-lr0.001-tok614M-wd0.3-4bc82e7c95913172",
    # Stands in for Q6(b)'s run T (LR .01, weight decay .03), which we do not have.
    "lr0.009-wd0.03": "model-d8-lr0.009-tok614M-wd0.03-7d0a475a534aa063",
}

# (a): a subset of the 13 checkpoints; densities at init, 10M, 100M and 614M tokens.
LOOK_STEPS = (0, 15, 153, 1526, 4578, 9375)
DENSITY_AT = (0, 153, 1526, 9375)
FINAL = {"extremes": True, "families": True}
# (b): the final RMSNorm gain scales the head's input, so scaling the gain by c and
# the head by 1/c leaves every prediction unchanged while the head block's
# curvature scales by c^2.
RESCALE = {
    "down": {"model.norm.weight": 0.25, "lm_head.weight": 4.0},
    "up": {"model.norm.weight": 4.0, "lm_head.weight": 0.25},
}
RESCALED_TENSORS = ["model.norm.weight", "lm_head.weight"]
# 150 continuation steps instead of the handout's 300, to fit the GPU budget.
START = {"step": 1526, "k": 10, "steps": 150, "refresh": 25, "reset_momentum": True}


def p4_jobs():
    adamw, sgdm = training_checkpoint_name(ADAMW), training_checkpoint_name(SGDM)
    look = [
        {
            "name": f"a-adamw-{step}",
            "measure": {
                "run": adamw,
                "step": step,
                **FINAL,
                "energy": ("family", "layer"),
                "density_runs": 2 if step in DENSITY_AT else 0,
            },
        }
        for step in LOOK_STEPS
    ]
    rescale = [
        {
            "name": "b-rescale-reference",
            "measure": {
                "run": adamw,
                "step": FINAL_STEP,
                **FINAL,
                "tensors": RESCALED_TENSORS,
            },
        }
    ] + [
        {
            "name": f"b-rescale-{label}",
            "measure": {
                "run": adamw,
                "step": FINAL_STEP,
                **FINAL,
                "scale": scale,
                "tensors": RESCALED_TENSORS,
            },
        }
        for label, scale in RESCALE.items()
    ]
    weight_decay = [
        {
            "name": f"b-final-{label}",
            "measure": {"run": run, "step": FINAL_STEP, **FINAL},
        }
        for label, run in WD_RUNS.items()
    ]
    subspace = [
        {"name": f"c-{arm}", "continue": {**START, "run": sgdm, "transform": arm}}
        for arm in ("full", "top", "removed")
    ]
    # Q7: the top arm on the AdamW checkpoint, moments carried over.
    subspace.append(
        {
            "name": "c-adamw-top",
            "continue": {
                **START,
                "run": adamw,
                "transform": "top",
                "reset_momentum": False,
            },
        }
    )
    return look + rescale + weight_decay + subspace


def _launch(runs):
    from modal_train import launch_training_jobs

    launch_training_jobs(runs, wait_for_metrics=False)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "stage",
        choices=(
            "p1-prefix",
            "p1-branches",
            "p1-measure",
            "p2",
            "p2-quiz",
            "p3",
            "p4-train",
            "p4-measure",
            "p4-fetch",
        ),
    )
    args = parser.parse_args()
    if args.stage == "p1-prefix":
        _launch(P1_PREFIXES)
    elif args.stage == "p1-branches":
        for prefix in P1_PREFIXES:
            p1.check_prefix_checkpoints(prefix)
        _launch(P1_BRANCHES)
    elif args.stage == "p1-measure":
        from experiments.a3_optimization.connectivity import measure_pairs_on_modal

        rows = measure_pairs_on_modal(p1.pairs() + lr01_pairs())
        path = RESULTS_DIR / "book-mode-connectivity.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2) + "\n")
        print(f"Wrote {len(rows)} cells to {path}")
    elif args.stage == "p2":
        _launch(P2_RUNS)
    elif args.stage == "p2-quiz":
        _launch(P2_QUIZ_RUNS)
    elif args.stage == "p3":
        _launch(P3_RUNS)
    elif args.stage == "p4-train":
        _launch(P4_RUNS)
    elif args.stage == "p4-measure":
        from experiments.a3_optimization.hessian_jobs import launch

        print(launch(p4_jobs()))
    else:
        from experiments.a3_optimization.hessian_jobs import fetch

        print(fetch([job["name"] for job in p4_jobs()]))


if __name__ == "__main__":
    main()
