"""A2 P4.2(d): LR transfer across depth at width 512 over 153.6M tokens.

Depths 4 and 16 against the reference depth 8 (r = L/8) under standard muP,
Depth-muP and CompleteP, each at the transferred source LR .003 and one LR on
either side. The depth-8 curve is the width-512 sweep from ``p4_width``.

Usage: ``uv run python -m experiments.a2_hparam_scaling.p4_depth``.
"""

from experiments.a2_hparam_scaling.p4_mup import (
    DEPTH_RULES,
    launch_from_cli,
    p4_config,
)

RUNS = [
    p4_config(512, lr, width_rule="mup", depth=depth, depth_rule=rule)
    for depth in (4, 16)
    for rule in DEPTH_RULES
    for lr in (0.0015, 0.003, 0.006)
]

if __name__ == "__main__":
    launch_from_cli(RUNS)
