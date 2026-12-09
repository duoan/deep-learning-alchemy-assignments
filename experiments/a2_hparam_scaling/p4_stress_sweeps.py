"""A2 P4.1 and Quiz 2 Q1: five-step stress-test sweeps on Modal.

- ``width``: widths 640, 2560 and 5120 at depth 2, Kaiming vs muP (n0 = 512),
  FP32, eight base LRs a factor of two apart.
- ``depth``: depths 2, 100 and 1000 at width 64 (n0 = 64, L0 = 2), muP,
  Depth-muP and CompleteP, mixed precision, six base LRs. Depth 2 is the same
  model under all three prescriptions, so it is run once.
- ``shared``: Quiz 2 Q1, one shared block applied 1000 times, base LRs
  .003/.01/.03 for each prescription.

Usage: ``uv run python -m experiments.a2_hparam_scaling.p4_stress_sweeps
--part width [--dry-run]``. ``--export-tokens`` saves the five training
batches and the validation sequences to the volume (on a CPU container), and
``--local TOKENS OUT`` then runs a part on the local GPU instead of Modal.
"""

import argparse
from dataclasses import replace
from pathlib import Path

from experiments.a2_hparam_scaling.p4_stress import (
    Policy,
    StressConfig,
    launch,
    launch_export,
    run_local,
)

WIDTH_LRS = tuple(1e-3 * 2.0**k for k in range(-2, 6))
# Kaiming's optimum moves below the shared grid at large widths.
WIDE_KAIMING_LRS = tuple(1e-3 * 2.0**k for k in range(-6, -2))
DEPTH_LRS = (2.5e-3, 5e-3, 1e-2, 2e-2, 4e-2, 8e-2)
DEPTH_POLICIES: tuple[Policy, ...] = ("mup", "depth_mup", "completep")


def width_batches() -> list[list[StressConfig]]:
    batches = []
    for width in (640, 2560, 5120):
        for policy in ("kaiming", "mup"):
            lrs = WIDTH_LRS
            if policy == "kaiming" and width > 640:
                lrs = WIDE_KAIMING_LRS + WIDTH_LRS
            cells = [
                StressConfig(width=width, policy=policy, learning_rate=lr) for lr in lrs
            ]
            batches.append(cells)
    return batches


def depth_cell(depth: int, policy: Policy, lr: float, *, tied: bool = False):
    return StressConfig(
        width=64,
        depth=depth,
        policy=policy,
        learning_rate=lr,
        base_width=64,
        base_depth=2,
        tied=tied,
        precision="mp",
    )


def depth_batches() -> list[list[StressConfig]]:
    shallow = [depth_cell(2, "mup", lr) for lr in DEPTH_LRS]
    shallow += [depth_cell(100, p, lr) for p in DEPTH_POLICIES for lr in DEPTH_LRS]
    deep = [[depth_cell(1000, p, lr) for lr in DEPTH_LRS] for p in DEPTH_POLICIES]
    return [shallow, *deep]


def shared_batches() -> list[list[StressConfig]]:
    return [
        [depth_cell(1000, p, lr, tied=True) for lr in (0.003, 0.01, 0.03)]
        for p in DEPTH_POLICIES
    ]


def smoke_batches() -> list[list[StressConfig]]:
    return [
        [StressConfig(width=640, policy="kaiming", learning_rate=1e-3)],
        [depth_cell(1000, "completep", 1e-2)],
    ]


PARTS = {
    "width": width_batches,
    "depth": depth_batches,
    "shared": shared_batches,
    "smoke": smoke_batches,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=sorted(PARTS), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--local",
        type=Path,
        nargs=2,
        metavar=("TOKENS", "OUT"),
        help="run on the local GPU from exported tokens, writing JSON to OUT",
    )
    parser.add_argument(
        "--export-tokens", action="store_true", help="save the batches on Modal"
    )
    parser.add_argument(
        "--widths", type=int, nargs="*", help="keep only cells with these widths"
    )
    parser.add_argument(
        "--microbatch", type=int, help="smaller microbatches for a small local GPU"
    )
    args = parser.parse_args()
    batches = PARTS[args.part]()
    if args.microbatch:
        batches = [[replace(c, microbatch=args.microbatch) for c in b] for b in batches]
    if args.widths:
        batches = [[c for c in b if c.width in args.widths] for b in batches]
        batches = [b for b in batches if b]
    if args.export_tokens:
        launch_export()
    elif args.local:
        for cells in batches:
            run_local(cells, *args.local)
    else:
        launch(batches, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
