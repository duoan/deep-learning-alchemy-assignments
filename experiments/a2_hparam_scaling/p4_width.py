"""A2 P4.2(a-c) and Quiz 2 Q5: LR transfer across width over 153.6M tokens.

- ``sweep``: widths 128 and 256 under the course baseline and muP, plus the
  width-512 model (identical under both rules), each with a small LR sweep
  around the course's optima.
- ``heldout``: width 1024 under both rules at LRs chosen after fitting the
  source widths (pass them with ``--baseline-lrs`` and ``--mup-lrs``).
- ``almost``: Quiz 2 Q5's almost-muP at width 1024.

Usage: ``uv run python -m experiments.a2_hparam_scaling.p4_width --part sweep``.
"""

import argparse

from experiments.a2_hparam_scaling.p4_mup import WidthRule, launch, p4_config
from train import TrainConfig

SOURCE_LRS: dict[tuple[int, WidthRule], tuple[float, ...]] = {
    (128, "baseline"): (0.0015, 0.003, 0.006, 0.012, 0.024),
    (256, "baseline"): (0.0015, 0.003, 0.006, 0.012),
    (128, "mup"): (0.00075, 0.0015, 0.003, 0.006),
    (256, "mup"): (0.00075, 0.0015, 0.003, 0.006),
    (512, "baseline"): (0.00075, 0.0015, 0.003, 0.006),
}
ALMOST_MUP_LRS = (0.0015, 0.003, 0.006)


def source_runs() -> list[TrainConfig]:
    return [
        p4_config(width, lr, width_rule=rule)
        for (width, rule), lrs in SOURCE_LRS.items()
        for lr in lrs
    ]


def heldout_runs(baseline: list[float], mup: list[float]) -> list[TrainConfig]:
    runs = [p4_config(1024, lr, width_rule="baseline") for lr in baseline]
    return runs + [p4_config(1024, lr, width_rule="mup") for lr in mup]


def almost_runs() -> list[TrainConfig]:
    return [p4_config(1024, lr, width_rule="almost_mup") for lr in ALMOST_MUP_LRS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part", choices=("sweep", "heldout", "almost", "smoke"), required=True
    )
    parser.add_argument("--baseline-lrs", type=float, nargs="*", default=[])
    parser.add_argument("--mup-lrs", type=float, nargs="*", default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.part == "sweep":
        runs = source_runs()
    elif args.part == "heldout":
        runs = heldout_runs(args.baseline_lrs, args.mup_lrs)
    elif args.part == "almost":
        runs = almost_runs()
    else:
        runs = [p4_config(128, 0.003, width_rule="mup")]
    launch(runs, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
