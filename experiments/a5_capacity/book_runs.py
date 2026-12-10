"""Core-subset A5 runs for the companion book (chapter 9).

The course's supplied depth/width runs live in a workspace we cannot read, so
this module trains a small subset of every problem ourselves. Each group keeps
only the runs that support that problem's key comparison; every run uses the
A5 recipe at peak LR 0.003 and seed 42, the setting the quiz also uses.

To stay within the chapter's compute budget we cancelled seven runs shortly
after launch, because they cost the most and the course's answer slides already
report their outcome: the 34- and 62-block shapes (P1), the full-rank MoS and
CPLM heads (P2), quantile balancing (P3), and the unique-to-loop direction of
the switching experiment with its reset control (P4(e)). They are not listed
below.

Usage::

    uv run python -m experiments.a5_capacity.book_runs --group p3 --dry-run
    uv run python -m experiments.a5_capacity.book_runs --group p3

Launch records (run name and Modal call ID) are appended to ``--log`` so the
metrics can be fetched from the volume afterwards.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from train import TrainConfig

from .sweeps import config, launch

LR = 0.003

# P1 / quiz Q1: shapes at roughly the d8 parameter budget (34.6M).
SHAPES = {
    "wide": (1, 1280),
    "eight": (2, 960),
    "twice": (5, 640),
    "half": (13, 416),
}


def _p1() -> list[TrainConfig]:
    return [config("dense", LR, depth=d, width=w) for d, w in SHAPES.values()]


def _p2_ranks() -> list[TrainConfig]:
    return [config(f"softmax-r{r}", LR) for r in (32, 64, 128, 256)]


def _p2_methods() -> list[TrainConfig]:
    names = ("mos-r64", "sigsoftmax-r64", "cplm-r64")
    return [config(name, LR) for name in names]


def _p2_spam() -> list[TrainConfig]:
    from .p2_readout import training_config

    shapes = [(256, 64), (1024, 64), (4096, 64), (4096, 256), (4096, 1024)]
    return [
        training_config(vocab, width, 0.001, root="cache/a5_capacity/spam")
        for vocab, width in shapes
    ]


def _p3_routing() -> list[TrainConfig]:
    names = ("moe-random", "moe-frozen", "moe-learned", "moe-full", "moe-balanced")
    return [config(name, LR) for name in names]


def _p4_passes() -> list[TrainConfig]:
    names = ("loop-r2", "loop-r3", "loop-r6", "loop-norm-recall")
    return [config(name, LR) for name in names]


def _p4_switch() -> list[TrainConfig]:
    names = ("loop-to-unique", "loop-reset")
    return [config(name, LR) for name in names]


GROUPS: dict[str, Callable[[], list[TrainConfig]]] = {
    "p1": _p1,
    "p2-ranks": _p2_ranks,
    "p2-methods": _p2_methods,
    "p2-spam": _p2_spam,
    "p3": _p3_routing,
    "p4": _p4_passes,
    "p4-switch": _p4_switch,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=sorted(GROUPS), action="append")
    parser.add_argument("--only", nargs="*", help="Run names to keep.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log", default="cache/a5_capacity/launches.jsonl")
    args = parser.parse_args()
    configs = [cfg for group in args.group or [] for cfg in GROUPS[group]()]
    if args.only:
        configs = [cfg for cfg in configs if cfg.run_name in args.only]
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        if args.dry_run:
            print(cfg.run_name, cfg.model_builder, cfg.model_builder_kwargs)
            continue
        call_id = launch(cfg, wait_for_metrics=False)
        with log.open("a") as f:
            f.write(json.dumps(dict(run_name=cfg.run_name, call_id=call_id)) + "\n")


if __name__ == "__main__":
    main()
