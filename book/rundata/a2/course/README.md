# Course-supplied A2 runs

Copied unchanged from `worksheets/hparam_invariants/data/` in
https://github.com/deep-learning-alchemy/assignments (branch `a2_release`,
commit 069e18c52c93a0c6626b00f1c79de070ba30275f).

- `provided_sweeps.csv`: the 78 runs the A2 handout supplies for P1 and P2
  (AdamW and Hyperball LR sweeps, cosine sweeps, LR x WD grids).
- `example_measurements.csv`: the runs behind the handout's worked examples
  (delayed weight decay, mid-run batch switch, width transfer).

These losses come from the course's code, which reads about 0.005 lower than
ours on the same 614.4M-token default run (2.9256 vs 2.931). Never fit course
and our losses together.
