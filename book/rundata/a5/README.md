# A5 run data (chapter 9)

| File | Contents |
|:--|:--|
| `runs.csv` | One row per Modal run launched by `experiments/a5_capacity/book_runs.py`: final and best validation loss, steps, stored parameters, analytic training FLOPs (counting every active expert of a top-k MoE) |
| `curves/<run_name>.csv` | Validation loss and train loss (every 50th update; every update for SpamLang) |
| `energy.csv` | P2 gradient energy outside the head's column space, first 8 validation sequences at full context |
| `routers.csv` | P3 per-layer router statistics; `course` = first 8 sequences × 128 positions (the course protocol), `large` = first 32 sequences at full context |
| `passes.csv` | P4 full-validation loss of each looped checkpoint evaluated with 1 to 2R core passes |
| `signals.csv` | P4 activation RMS, gradient RMS and relative update per block application (2 sequences × 128 positions) |
| `switch.csv` | P4(e) validation loss saved right before and after the mid-run switch |
| `course.csv` | Numbers printed on the Quiz 5 answer slides (`lectures/a5_capacity/quizzes/capacity_answer_slides.pdf`), with page |

Regenerate with:

```sh
uv run python -m experiments.a5_capacity.book_fetch
uv run python -m experiments.a5_capacity.book_measure --out cache/a5_capacity/measure.json
uv run python -m experiments.a5_capacity.book_fetch --measure cache/a5_capacity/measure.json
```

The dense d8 reference is the A1 default run (`book/rundata/a1`, `model-d8-lr0.003-tok614M`, mean of four reruns of the same configuration and seed); its checkpoint is also the dense model in the measurements.
