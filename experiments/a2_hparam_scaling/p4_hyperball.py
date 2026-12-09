"""Quiz 2 Q6: Hyperball across widths in the course baseline parametrization.

Hyperball with weight decay 0 at widths 128-1024 (default initialization,
readout multiplier 1), four LRs per width bracketing the course's optima.

Usage: ``uv run python -m experiments.a2_hparam_scaling.p4_hyperball``.
"""

from experiments.a2_hparam_scaling.p4_mup import launch_from_cli, p4_config

LRS = {
    128: (0.015, 0.022, 0.03, 0.045),
    256: (0.01, 0.015, 0.022, 0.03),
    512: (0.006, 0.01, 0.015, 0.022),
    1024: (0.006, 0.01, 0.015),
}
RUNS = [
    p4_config(width, lr, optimizer="hyperball", weight_decay=0.0)
    for width, lrs in LRS.items()
    for lr in lrs
]

if __name__ == "__main__":
    launch_from_cli(RUNS)
