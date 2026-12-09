"""A2 P4.2(d): LR transfer across depth at width 512 over 153.6M tokens.

Depths 4 and 16 against the reference depth 8 (r = L/8) under standard muP,
Depth-muP and CompleteP, each at the transferred source LR .003 and one LR on
either side (plus one lower LR where the best point sat at the edge). The
depth-8 curve is the width-512 sweep from ``p4_width``.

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
# The two curves whose best sampled LR was .0015 get one LR below the edge.
RUNS += [
    p4_config(512, 0.00075, width_rule="mup", depth=4, depth_rule="depth_mup"),
    p4_config(512, 0.00075, width_rule="mup", depth=16, depth_rule="completep"),
]

if __name__ == "__main__":
    launch_from_cli(RUNS)
