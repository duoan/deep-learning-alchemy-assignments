"""A2 P4.2(f), optional: does Muon's LR transfer across width?

Muon updates the hidden matrices with an orthogonalized step whose spectral
norm does not grow with width, so its LR gets no 1/m factor. Embedding,
readout and norms use AdamW at a fixed .003 with the muP readout
initialization and multiplier. Widths 128, 256 and 512, four Muon LRs each.

Usage: ``uv run python -m experiments.a2_hparam_scaling.p4_muon``.
"""

from experiments.a2_hparam_scaling.p4_mup import launch_from_cli, p4_config

RUNS = [
    p4_config(width, lr, width_rule="mup", optimizer="muon")
    for width in (128, 256, 512)
    for lr in (0.005, 0.01, 0.02, 0.04)
]

if __name__ == "__main__":
    launch_from_cli(RUNS)
