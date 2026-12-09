# A2 Problem 4 runs (chapter 4)

Written by `uv run python -m experiments.a2_hparam_scaling.p4_analysis fetch`
from the per-run JSON on the Modal volume (`/a2p4/runs`, `/a2p4/stress`) and
the local stress cells in `cache/a2p4/local_stress`.

- `stress_cells.csv`: one row per five-step stress-test cell (P4.1 and Quiz 2
  Q1). `source` is `h100` (Modal) or `local` (RTX 5070 Ti; width 640 and every
  width-64 depth cell). Losses above the initial loss mean the cell failed to
  train; `inf` marks a non-finite loss.
- `stress_alignment.csv`: per cell, update and matrix type (q, k, v, o, gate,
  up, down, head), the update alignment exponent `alpha_upd` averaged over
  layers, with `omega_move`, logit RMS and feature movement.
- `stress_residual.csv`: residual-stream RMS after the first, middle and last
  block, per cell and update.
- `runs.csv`: final validation loss of every 153.6M-token run (P4.2, the Muon
  runs, Quiz 2 Q5 almost-muP and Q6 Hyperball), seed 42.
- `run_probes.csv`: fixed-probe diagnostics during training (steps 0-5, 10,
  20, 50, 100, 200, 500, 1000, 2000 and the last step): logit RMS,
  `omega_move`, `alpha_hidden` (mean over hidden matrices) and
  `alpha_readout`.
- `course_p42_optima.csv`: the course's own P4.2 fits, copied from Quiz 2
  answer slide 30 for comparison.
